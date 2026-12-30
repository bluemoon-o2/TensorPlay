#include "Tensor.h"
#include "Context.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "OperationUtils.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/kernels/common.h"

#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"
#include "../composite/AttentionComposite.h"

namespace tensorplay {
namespace mps {

namespace ops = tpx::ops;

namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

// Host-side counterparts of Attention.metal parameter structs.
struct PagedAttnParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t D;
  uint32_t Dv;
  uint32_t block_size;
  uint32_t max_blocks;
  uint32_t total_q;
  int32_t win_left;
  int32_t win_right;
  float scale;
  float softcap;
  uint32_t num_splits;
  uint32_t uniform_q_len;
};

struct VarlenAttnParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t D;
  uint32_t Dv;
  uint32_t total_q;
  uint32_t total_k;
  uint32_t has_seqused_k;
  int32_t win_left;
  int32_t win_right;
  float scale;
  float softcap;
  uint32_t causal_top_left;
  uint32_t pad0;
};

struct FlashDenseAttnParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t Lq;
  uint32_t Lk;
  uint32_t D;
  int32_t win_left;
  int32_t win_right;
  float scale;
  float softcap;
  uint32_t mask_mode;
  uint32_t causal_top_left;
  uint32_t is_packed;
  uint32_t pad0;
  uint64_t q_strides[3];
  uint64_t k_strides[3];
  uint64_t v_strides[3];
  uint64_t o_strides[3];
  uint64_t lse_strides[3];
  uint64_t mask_strides[4];
};

// Host-side counterpart of DecodeAttention.h parameter struct.
struct SdpaDecodeParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t L;
  uint32_t N;
  uint32_t gqa_factor;
  uint32_t num_groups;
  uint32_t num_splits;
  float scale;
  float softcap;
  uint32_t kv_aligned;
  uint32_t pad0;
  uint64_t q_strides[3];
  uint64_t k_strides[3];
  uint64_t v_strides[3];
  uint64_t mask_strides[4];
};

// Host-side counterparts of PrefillAttention.h parameter structs.
struct PrefillAttnParamsHost {
  int B;
  int H;
  int D;
  int qL;
  int kL;
  int gqa_factor;
  float scale;
  float softcapping;
  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t O_strides[3];
};

struct PrefillAttnMaskParamsHost {
  int64_t M_strides[4];
};

struct PrefillF32FastParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t Lq;
  uint32_t Lk;
  uint32_t D;
  float scale;
  float softcap;
  uint64_t q_strides[3];
  uint64_t k_strides[3];
  uint64_t v_strides[3];
  uint64_t o_strides[3];
};

struct PackBHSDParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t L;
  uint32_t D;
  uint32_t pad0;
  uint64_t s0;
  uint64_t s1;
  uint64_t s2;
};

struct GqaReduceDkvParamsHost {
  uint32_t B;
  uint32_t H_kv;
  uint32_t gqa;
  uint32_t Lk;
  uint32_t D;
  uint32_t pad0;
};

struct StridedPreprocessParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t Lq;
  uint32_t D;
  uint64_t o_strides[3];
  uint64_t do_strides[3];
  uint64_t lse_strides[3];
};

struct FlashNaxParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t Lq;
  uint32_t Lk;
  uint32_t D;
  int32_t win_left;
  int32_t win_right;
  float scale;
  float softcap;
  uint32_t causal_top_left;
  uint32_t pad0;
  uint64_t q_strides[3];
  uint64_t k_strides[3];
  uint64_t v_strides[3];
  uint64_t o_strides[3];
  uint64_t do_strides[3];
  uint64_t dq_strides[3];
  uint64_t dk_strides[3];
  uint64_t dv_strides[3];
  uint64_t lse_strides[3];
};

struct PrefillBlockShape {
  int BQ;
  int BK;
  int WM;
  int WN;
};

bool is_supported_attn_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

bool supports_nax_head_dim(int64_t head_dim) {
  return head_dim == 32 || head_dim == 64 || head_dim == 96 || head_dim == 128;
}

uint32_t nax_dim_tag(int64_t head_dim) {
  switch (head_dim) {
    case 32:
      return 0u;
    case 64:
      return 1u;
    case 96:
      return 2u;
    default:
      return 3u;
  }
}

bool has_nax_sdpa_prefill() {
  static const bool ok =
      is_apple_family_or_newer(AppleGPUFamily::APPLE_10_PLUS) && has_mpp() &&
      MetalShaderLibrary::getBundledLibrary().hasFunction(
          "prefill_attention_nax_bfloat16_bd128_hm0_dc0_maskbfloat16");
  return ok;
}

bool has_nax_sdpa_v2() {
  static const bool ok =
      is_apple_family_or_newer(AppleGPUFamily::APPLE_10_PLUS) && has_mpp() &&
      MetalShaderLibrary::getBundledLibrary().hasFunction(
          "prefill_nax_v2_bfloat16_bd64_dc0");
  return ok;
}

bool has_nax_sdpa_v2_f32() {
  static const bool ok =
      is_apple_family_or_newer(AppleGPUFamily::APPLE_10_PLUS) && has_mpp() &&
      MetalShaderLibrary::getBundledLibrary().hasFunction(
          "prefill_nax_v2_float32_bd64_dc0");
  return ok;
}

bool has_nax_sdpa_bwd() {
  static const bool ok =
      is_apple_family_or_newer(AppleGPUFamily::APPLE_10_PLUS) && has_mpp() &&
      MetalShaderLibrary::getBundledLibrary().hasFunction(
          "flash_bwd_dq_nax_bfloat_d64");
  return ok;
}

bool has_nax_sdpa_bwd_f32() {
  static const bool ok =
      is_apple_family_or_newer(AppleGPUFamily::APPLE_10_PLUS) && has_mpp() &&
      MetalShaderLibrary::getBundledLibrary().hasFunction(
          "flash_bwd_dq_nax_float_d64");
  return ok;
}

inline bool allow_tf32_sdpa() {
  return globalContext().float32MatmulPrecision() !=
         Float32MatmulPrecision::HIGHEST;
}

uint32_t attn_dtype_code(DType dt) {
  switch (dt) {
    case DType::Float32:
      return 0u;
    case DType::Float16:
      return 1u;
    case DType::BFloat16:
      return 2u;
    default:
      return 3u;
  }
}

inline Tensor alloc_tensor_4d(int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                              DType dt, const Device& dev) {
  thread_local std::vector<int64_t> shape(4);
  shape[0] = d0;
  shape[1] = d1;
  shape[2] = d2;
  shape[3] = d3;
  return Tensor(shape, dt, dev);
}

inline Tensor alloc_tensor_3d(int64_t d0, int64_t d1, int64_t d2,
                              DType dt, const Device& dev) {
  thread_local std::vector<int64_t> shape(3);
  shape[0] = d0;
  shape[1] = d1;
  shape[2] = d2;
  return Tensor(shape, dt, dev);
}

template <typename NameBuilder>
id<MTLComputePipelineState> getCachedAttnPSO(uint32_t key,
                                             NameBuilder&& build_name,
                                             uint32_t read_mask = 0u,
                                             uint32_t write_mask = 0u) {
  thread_local std::unordered_map<uint32_t, id<MTLComputePipelineState>> cache;
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  const std::string kname = build_name();
  id<MTLComputePipelineState> pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kname);
  if (pso && (read_mask != 0u || write_mask != 0u)) {
    mpsRegisterPsoAccessMask((__bridge void*)pso, read_mask, write_mask);
  }
  cache.emplace(key, pso);
  return pso;
}

struct WideDecodePsoEntry {
  id<MTLComputePipelineState> pso = nil;
  NSUInteger tgp_w = 0;
};

WideDecodePsoEntry getCachedWideDecodePSO(DType dt, int64_t E, bool want_bn32) {
  const uint32_t dt_code = attn_dtype_code(dt);
  const uint32_t dim_code =
      (E == 64) ? 0u : ((E == 96) ? 1u : ((E == 128) ? 2u : 3u));
  const uint32_t key = (dt_code << 4) | (dim_code << 1) | (want_bn32 ? 1u : 0u);
  thread_local std::unordered_map<uint32_t, WideDecodePsoEntry> cache;
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  uint32_t bn = want_bn32 ? 32u : 16u;
  const uint32_t wide_key =
      (22u << 24) | (dt_code << 8) | (dim_code << 4) | (want_bn32 ? 1u : 0u);
  id<MTLComputePipelineState> pso = getCachedAttnPSO(
      wide_key,
      [&]() {
        return "sdpa_decode_1pass_wide_" + scalarToMetalTypeString(dt) + "_d" +
               std::to_string(E) + "_bn" + std::to_string(bn);
      },
      0x7u, 0x8u);
  if (bn == 32u && [pso maxTotalThreadsPerThreadgroup] < 1024) {
    bn = 16u;
    const uint32_t wide16_key = (22u << 24) | (dt_code << 8) | (dim_code << 4);
    pso = getCachedAttnPSO(
        wide16_key,
        [&]() {
          return "sdpa_decode_1pass_wide_" + scalarToMetalTypeString(dt) +
                 "_d" + std::to_string(E) + "_bn16";
        },
        0x7u, 0x8u);
  }
  WideDecodePsoEntry entry{pso, static_cast<NSUInteger>(bn * 32u)};
  cache.emplace(key, entry);
  return entry;
}

struct UnitStrideView {
  Tensor backing;
  id<MTLBuffer> buf = nil;
  NSUInteger byte_offset = 0;
};

// Zero-copy view for unit-innermost-stride tensors with non-negative strides
// and 16-byte-aligned storage offset (e.g. qkv.chunk(3, -1) + transpose(1, 2)).
UnitStrideView prepareUnitStrideView(const Tensor& t) {
  if (t.dim() > 0 && t.stride(-1) == 1 && t.storage_offset() >= 0) {
    bool non_neg = true;
    for (int64_t i = 0; i < t.dim(); ++i) {
      if (t.stride(i) < 0) {
        non_neg = false;
        break;
      }
    }
    if (non_neg) {
      void* raw_buf = getMTLBufferFromPointer(t.impl()->storage().data());
      const NSUInteger off =
          static_cast<NSUInteger>(t.storage_offset()) *
          static_cast<NSUInteger>(t.itemsize());
      if (raw_buf != nullptr && (off & 15u) == 0u) {
        return UnitStrideView{t, (__bridge id<MTLBuffer>)raw_buf, off};
      }
    }
  }
  Tensor c = materializeForGraph(t);
  return UnitStrideView{c, mtlBufferOf(c), 0};
}

PrefillBlockShape prefill_block_shape_for_head_dim(int64_t head_dim, DType dt) {
  const bool is_f16 = (dt == DType::Float16 || dt == DType::BFloat16);
  switch (head_dim) {
    case 256:
      return {16, 8, 2, 1};
    case 128:
      return is_f16 ? PrefillBlockShape{64, 32, 8, 1}
                    : PrefillBlockShape{32, 16, 4, 1};
    case 64:
      return is_f16 ? PrefillBlockShape{64, 32, 8, 1}
                    : PrefillBlockShape{32, 32, 4, 1};
    case 96:
    case 80:
    case 72:
    case 32:
      return {32, 32, 4, 1};
    default:
      TP_THROW(RuntimeError,
               "scaled_dot_product_attention: unsupported head_dim for "
               "prefill attention: ",
               head_dim);
  }
}

bool prefill_attention_supports_head_dim(int64_t head_dim) {
  switch (head_dim) {
    case 32:
    case 64:
    case 72:
    case 80:
    case 96:
    case 128:
    case 256:
      return true;
    default:
      return false;
  }
}

std::string prefill_dtype_str(DType dt) {
  switch (dt) {
    case DType::Float32:
      return "float32";
    case DType::Float16:
      return "float16";
    case DType::BFloat16:
      return "bfloat16";
    default:
      TP_THROW(RuntimeError, "unsupported dtype for prefill attention");
  }
}

// Repeats each K/V head for its group of query heads (for math fallback).
Tensor expand_kv_heads(const Tensor& kv, int64_t q_heads) {
  const int64_t kv_heads = kv.size(1);
  if (kv_heads == q_heads) {
    return kv;
  }
  if (q_heads % kv_heads != 0) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention: GQA requires q_heads % kv_heads "
             "== 0");
  }
  return ops::repeat_interleave(kv, q_heads / kv_heads, 1, std::nullopt);
}

// Prepares an optional attention mask (2D/3D/4D bool or floating) into a
// contiguous 4D buffer with broadcast-aware strides for flash_sdpa_fwd_lse /
// flash_bwd_{dq,dkv}.
void prepare_attn_mask_4d(const std::optional<Tensor>& attn_mask,
                          int64_t B, int64_t H, int64_t Lq, int64_t Lk,
                          Tensor& out_mask,
                          uint32_t& out_mode,
                          uint64_t (&out_strides)[4]) {
  out_mode = 0;
  for (int i = 0; i < 4; ++i) out_strides[i] = 0;
  if (!attn_mask.has_value() || !attn_mask->defined()) {
    return;
  }
  Tensor m = *attn_mask;
  if (m.dim() == 2) {
    m = ops::view(m, {1, 1, m.size(0), m.size(1)});
  } else if (m.dim() == 3) {
    m = ops::view(m, {m.size(0), 1, m.size(1), m.size(2)});
  } else if (m.dim() != 4) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention: attn_mask must be 2D, 3D, or 4D");
  }
  if (m.dtype() == DType::Bool) {
    out_mode = 1;
    out_mask = materializeForGraph(m);
  } else {
    out_mode = 2;
    Tensor mf = (m.dtype() == DType::Float32) ? m : m.to(DType::Float32);
    out_mask = materializeForGraph(mf);
  }
  (void)B;
  (void)H;
  (void)Lq;
  (void)Lk;
  out_strides[0] =
      out_mask.size(0) > 1 ? static_cast<uint64_t>(out_mask.stride(0)) : 0;
  out_strides[1] =
      out_mask.size(1) > 1 ? static_cast<uint64_t>(out_mask.stride(1)) : 0;
  out_strides[2] =
      out_mask.size(2) > 1 ? static_cast<uint64_t>(out_mask.stride(2)) : 0;
  out_strides[3] =
      out_mask.size(3) > 1 ? static_cast<uint64_t>(out_mask.stride(3)) : 0;
}

// ---------------------------------------------------------------------------
// Unified GQA-fused Decode Attention (1-pass & dynamic Split-KV 2-pass)
// (`sdpa_decode_1pass_*` / `sdpa_decode_split1_*` + `sdpa_decode_split2_*`).
// ---------------------------------------------------------------------------
std::optional<Tensor> sdpa_decode_fast_shader(
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    const std::optional<Tensor>& attn_mask,
    bool is_causal,
    double scale_factor,
    double softcap_val,
    int64_t gqa_factor,
    bool unsqueezed) {
  const int64_t B = q_in.size(0);
  const int64_t H = q_in.size(1);
  const int64_t L = q_in.size(2);
  const int64_t E = q_in.size(3);
  const int64_t S = k_in.size(2);
  if (L > 8 || (E != 64 && E != 96 && E != 128 && E != 256)) {
    return std::nullopt;
  }
  const DType dt = q_in.dtype();
  if (!is_supported_attn_dtype(dt) || v_in.size(1) != k_in.size(1)) {
    return std::nullopt;
  }

  // Zero-copy contiguous offset-0 wide 1-pass decode fast path: avoids 3
  // UnitStrideView Tensor refcount copies & stride scans on the hot decode path.
  const bool no_mask_fast = !attn_mask.has_value() || !attn_mask->defined();
  if (no_mask_fast && !is_causal && softcap_val == 0.0 &&
      (E == 64 || E == 96 || E == 128) &&
      (B * H * L >= 8) && (S >= 128 && S <= 4096) &&
      (gqa_factor <= 2 || S <= 1024) &&
      q_in.is_contiguous() && k_in.is_contiguous() && v_in.is_contiguous() &&
      q_in.storage_offset() == 0 && k_in.storage_offset() == 0 &&
      v_in.storage_offset() == 0) {
    Tensor output = alloc_tensor_4d(B, H, L, E, dt, q_in.device());
    if (output.numel() == 0) {
      return unsqueezed ? ops::squeeze(output, 1) : output;
    }
    SdpaDecodeParamsHost p{};
    p.B = static_cast<uint32_t>(B);
    p.H = static_cast<uint32_t>(H);
    p.H_kv = static_cast<uint32_t>(k_in.size(1));
    p.L = static_cast<uint32_t>(L);
    p.N = static_cast<uint32_t>(S);
    p.gqa_factor = static_cast<uint32_t>(gqa_factor);
    p.num_groups = static_cast<uint32_t>(H);
    p.num_splits = 1u;
    p.scale = static_cast<float>(scale_factor);
    p.softcap = 0.0f;
    p.kv_aligned = (E == 96) ? 0u : 1u;
    p.q_strides[0] = static_cast<uint64_t>(q_in.stride(0));
    p.q_strides[1] = static_cast<uint64_t>(q_in.stride(1));
    p.q_strides[2] = static_cast<uint64_t>(q_in.stride(2));
    p.k_strides[0] = static_cast<uint64_t>(k_in.stride(0));
    p.k_strides[1] = static_cast<uint64_t>(k_in.stride(1));
    p.k_strides[2] = static_cast<uint64_t>(k_in.stride(2));
    p.v_strides[0] = static_cast<uint64_t>(v_in.stride(0));
    p.v_strides[1] = static_cast<uint64_t>(v_in.stride(1));
    p.v_strides[2] = static_cast<uint64_t>(v_in.stride(2));

    id<MTLBuffer> q_buf = mtlBufferOf(q_in);
    id<MTLBuffer> k_buf = mtlBufferOf(k_in);
    id<MTLBuffer> v_buf = mtlBufferOf(v_in);
    id<MTLBuffer> out_buf = mtlBufferOf(output);
    MPSStream* mpsStream = getCurrentMPSStream();
    const bool want_bn32 = (S >= 256) && (B * H * L <= 48);
    const WideDecodePsoEntry wide = getCachedWideDecodePSO(dt, E, want_bn32);
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:wide.pso];
        [computeEncoder setBuffer:q_buf offset:0 atIndex:0];
        [computeEncoder setBuffer:k_buf offset:0 atIndex:1];
        [computeEncoder setBuffer:v_buf offset:0 atIndex:2];
        [computeEncoder setBuffer:out_buf offset:0 atIndex:3];
        [computeEncoder setBytes:&p length:sizeof(p) atIndex:4];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(
                            static_cast<NSUInteger>(B * H),
                            static_cast<NSUInteger>(L), 1)
                       threadsPerThreadgroup:MTLSizeMake(wide.tgp_w, 1, 1)];
      }
    });
    return unsqueezed ? ops::squeeze(output, 1) : output;
  }

  UnitStrideView qv = prepareUnitStrideView(q_in);
  UnitStrideView kv = prepareUnitStrideView(k_in);
  UnitStrideView vv = prepareUnitStrideView(v_in);
  const Tensor& q = qv.backing;
  const Tensor& k = kv.backing;
  const Tensor& v = vv.backing;

  bool has_mask = false;
  bool mask_is_bool = false;
  Tensor mask;
  if (attn_mask.has_value() && attn_mask->defined()) {
    Tensor m = *attn_mask;
    if (m.dtype() == DType::Bool) {
      mask_is_bool = true;
    } else if (m.dtype() != dt) {
      return std::nullopt;
    }
    if (m.dim() == 2) {
      m = ops::view(m, {1, 1, m.size(0), m.size(1)});
    } else if (m.dim() == 3) {
      m = ops::view(m, {m.size(0), 1, m.size(1), m.size(2)});
    } else if (m.dim() != 4) {
      return std::nullopt;
    }
    mask = materializeForGraph(m);
    has_mask = true;
  }

  Tensor output = alloc_tensor_4d(B, H, L, E, dt, q.device());
  if (output.numel() == 0) {
    return unsqueezed ? ops::squeeze(output, 1) : output;
  }

  const int64_t align_elems = (E == 64) ? 2 : ((E == 128 || E == 256) ? 4 : 1);
  auto is_aligned_t = [&](const Tensor& t, NSUInteger byte_off) {
    if (align_elems <= 1) {
      return false;
    }
    const int64_t mask_a = align_elems - 1;
    return (byte_off & 15u) == 0u && t.stride(3) == 1 &&
           (t.stride(0) & mask_a) == 0 && (t.stride(1) & mask_a) == 0 &&
           (t.stride(2) & mask_a) == 0;
  };
  const uint32_t kv_aligned = (is_aligned_t(q, qv.byte_offset) &&
                               is_aligned_t(k, kv.byte_offset) &&
                               is_aligned_t(v, vv.byte_offset))
      ? 1u
      : 0u;

  id<MTLBuffer> q_buf = qv.buf;
  id<MTLBuffer> k_buf = kv.buf;
  id<MTLBuffer> v_buf = vv.buf;
  const NSUInteger q_off = qv.byte_offset;
  const NSUInteger k_off = kv.byte_offset;
  const NSUInteger v_off = vv.byte_offset;
  id<MTLBuffer> out_buf = mtlBufferOf(output);
  MPSStream* mpsStream = getCurrentMPSStream();

  // Fast 1-pass wide decode (512 or 1024 threads/TG, <= 12.7 KiB smem, 1
  // launch, zero scratch buffer) for aligned unmasked non-causal zero-softcap
  // decode when enough heads saturate the GPU cores.
  const bool wide_aligned_ok = ((E == 96) || (kv_aligned != 0u)) &&
      k.stride(2) <= (1LL << 20) && v.stride(2) <= (1LL << 20);
  if (!has_mask && !is_causal && softcap_val == 0.0 && wide_aligned_ok &&
      (E == 64 || E == 96 || E == 128) &&
      (B * H * L >= 8) && (S >= 128 && S <= 4096) &&
      (gqa_factor <= 2 || S <= 1024)) {
    SdpaDecodeParamsHost p{};
    p.B = static_cast<uint32_t>(B);
    p.H = static_cast<uint32_t>(H);
    p.H_kv = static_cast<uint32_t>(k.size(1));
    p.L = static_cast<uint32_t>(L);
    p.N = static_cast<uint32_t>(S);
    p.gqa_factor = static_cast<uint32_t>(gqa_factor);
    p.num_groups = static_cast<uint32_t>(H);
    p.num_splits = 1u;
    p.scale = static_cast<float>(scale_factor);
    p.softcap = 0.0f;
    p.kv_aligned = kv_aligned;
    p.q_strides[0] = static_cast<uint64_t>(q.stride(0));
    p.q_strides[1] = static_cast<uint64_t>(q.stride(1));
    p.q_strides[2] = static_cast<uint64_t>(q.stride(2));
    p.k_strides[0] = static_cast<uint64_t>(k.stride(0));
    p.k_strides[1] = static_cast<uint64_t>(k.stride(1));
    p.k_strides[2] = static_cast<uint64_t>(k.stride(2));
    p.v_strides[0] = static_cast<uint64_t>(v.stride(0));
    p.v_strides[1] = static_cast<uint64_t>(v.stride(1));
    p.v_strides[2] = static_cast<uint64_t>(v.stride(2));

    const bool want_bn32 = (S >= 256) && (B * H * L <= 48);
    const WideDecodePsoEntry wide = getCachedWideDecodePSO(dt, E, want_bn32);
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:wide.pso];
        [computeEncoder setBuffer:q_buf offset:q_off atIndex:0];
        [computeEncoder setBuffer:k_buf offset:k_off atIndex:1];
        [computeEncoder setBuffer:v_buf offset:v_off atIndex:2];
        [computeEncoder setBuffer:out_buf offset:0 atIndex:3];
        [computeEncoder setBytes:&p length:sizeof(p) atIndex:4];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(
                            static_cast<NSUInteger>(B * H),
                            static_cast<NSUInteger>(L), 1)
                       threadsPerThreadgroup:MTLSizeMake(wide.tgp_w, 1, 1)];
      }
    });
    return unsqueezed ? ops::squeeze(output, 1) : output;
  }

  // Pick GQA group tile (processes up to 4 query heads per KV load).
  int64_t g_tile = 1;
  if (!has_mask) {
    if (E <= 128 && (gqa_factor % 4 == 0)) {
      g_tile = 4;
    } else if (gqa_factor % 2 == 0) {
      g_tile = 2;
    }
  }
  const int64_t num_groups = H / g_tile;
  const int64_t base_tgs = B * num_groups * L;

  // Zero-smem zero-barrier Split-KV Pass 1 uses 1 simdgroup (32 threads) per
  // split; target ~256 simdgroups (8/core on 32-core M5 Max) with >= 32 KV
  // tokens per split and num_splits <= 32.
  int64_t num_splits = 1;
  if (S >= 128 && base_tgs < 256) {
    const int64_t want = (256 + base_tgs - 1) / base_tgs;
    const int64_t max_by_s = std::max<int64_t>(1, S / 32);
    num_splits = std::min<int64_t>({want, max_by_s, int64_t{32}});
  }

  SdpaDecodeParamsHost p{};
  p.B = static_cast<uint32_t>(B);
  p.H = static_cast<uint32_t>(H);
  p.H_kv = static_cast<uint32_t>(k.size(1));
  p.L = static_cast<uint32_t>(L);
  p.N = static_cast<uint32_t>(S);
  p.gqa_factor = static_cast<uint32_t>(gqa_factor);
  p.num_groups = static_cast<uint32_t>(num_groups);
  p.num_splits = static_cast<uint32_t>(num_splits);
  p.scale = static_cast<float>(scale_factor);
  p.softcap = static_cast<float>(softcap_val);
  p.kv_aligned = kv_aligned;
  p.q_strides[0] = static_cast<uint64_t>(q.stride(0));
  p.q_strides[1] = static_cast<uint64_t>(q.stride(1));
  p.q_strides[2] = static_cast<uint64_t>(q.stride(2));
  p.k_strides[0] = static_cast<uint64_t>(k.stride(0));
  p.k_strides[1] = static_cast<uint64_t>(k.stride(1));
  p.k_strides[2] = static_cast<uint64_t>(k.stride(2));
  p.v_strides[0] = static_cast<uint64_t>(v.stride(0));
  p.v_strides[1] = static_cast<uint64_t>(v.stride(1));
  p.v_strides[2] = static_cast<uint64_t>(v.stride(2));
  if (has_mask) {
    p.mask_strides[0] = mask.size(0) > 1 ? static_cast<uint64_t>(mask.stride(0)) : 0ULL;
    p.mask_strides[1] = mask.size(1) > 1 ? static_cast<uint64_t>(mask.stride(1)) : 0ULL;
    p.mask_strides[2] = mask.size(2) > 1 ? static_cast<uint64_t>(mask.stride(2)) : 0ULL;
    p.mask_strides[3] = mask.size(3) > 1 ? static_cast<uint64_t>(mask.stride(3)) : 0ULL;
  }

  const uint32_t dim_code =
      (E == 64) ? 0u : ((E == 96) ? 1u : ((E == 128) ? 2u : 3u));
  const uint32_t g_code = (g_tile == 1) ? 0u : ((g_tile == 2) ? 1u : 2u);
  const uint32_t mask_code =
      has_mask ? (mask_is_bool ? 2u : 3u) : (is_causal ? 1u : 0u);
  const uint32_t dt_code = attn_dtype_code(dt);

  auto make_decode_name = [&](const char* prefix) -> std::string {
    const std::string dtype = scalarToMetalTypeString(dt);
    const std::string mask_suffix =
        has_mask ? (mask_is_bool ? "_maskbool" : "_mask" + dtype)
                 : (is_causal ? "_masknone_causal" : "_masknone");
    return std::string(prefix) + dtype + "_d" + std::to_string(E) + "_g" +
           std::to_string(g_tile) + mask_suffix;
  };

  id<MTLBuffer> m_buf = has_mask ? mtlBufferOf(mask) : nil;

  if (num_splits <= 1) {
    const uint32_t pso_key =
        (1u << 24) | (dt_code << 8) | (dim_code << 6) | (g_code << 4) | mask_code;
    id<MTLComputePipelineState> pso = getCachedAttnPSO(
        pso_key, [&]() { return make_decode_name("sdpa_decode_1pass_"); });
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:pso];
        [computeEncoder setBuffer:q_buf offset:q_off atIndex:0];
        [computeEncoder setBuffer:k_buf offset:k_off atIndex:1];
        [computeEncoder setBuffer:v_buf offset:v_off atIndex:2];
        [computeEncoder setBuffer:out_buf offset:0 atIndex:3];
        [computeEncoder setBuffer:m_buf offset:0 atIndex:4];
        [computeEncoder setBytes:&p length:sizeof(p) atIndex:5];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(
                            static_cast<NSUInteger>(B * num_groups),
                            static_cast<NSUInteger>(L), 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    });
  } else {
    // Pack O_part, L_part, and M_part into a single 256B-aligned scratch buffer
    // to eliminate 3x allocator roundtrips and stay Graph-capture safe.
    auto align256 = [](int64_t n) -> int64_t {
      return (n + 255) & ~int64_t(255);
    };
    const int64_t total_slots = B * H * L * num_splits;
    const int64_t o_bytes =
        align256(total_slots * E * static_cast<int64_t>(sizeof(float)));
    const int64_t l_bytes =
        align256(total_slots * static_cast<int64_t>(sizeof(float)));
    const int64_t m_bytes =
        align256(total_slots * static_cast<int64_t>(sizeof(float)));
    const int64_t total_bytes = o_bytes + l_bytes + m_bytes;
    // Reuse a per-stream scratch buffer on eager calls (zero allocator traffic),
    // while allocating an immutable Graph-owned buffer during Graph capture.
    Tensor scratch;
    if (!mpsStream->isCapturing()) {
      static std::mutex scratch_mu;
      static std::unordered_map<uint32_t, Tensor> stream_scratch;
      std::lock_guard<std::mutex> lk(scratch_mu);
      Tensor& cached = stream_scratch[mpsStream->streamId()];
      if (!cached.defined() || cached.numel() < total_bytes) {
        const int64_t alloc_bytes = std::max<int64_t>(total_bytes, 1024 * 1024);
        cached = Tensor::empty({alloc_bytes}, DType::UInt8, q.device());
      }
      scratch = cached;
    } else {
      scratch = Tensor::empty({total_bytes}, DType::UInt8, q.device());
    }
    id<MTLBuffer> scratch_buf = mtlBufferOf(scratch);
    const NSUInteger l_off = static_cast<NSUInteger>(o_bytes);
    const NSUInteger m_off = static_cast<NSUInteger>(o_bytes + l_bytes);

    const uint32_t pass1_key =
        (2u << 24) | (dt_code << 8) | (dim_code << 6) | (g_code << 4) | mask_code;
    const uint32_t pass2_key =
        (3u << 24) | (dt_code << 8) | (dim_code << 6);
    id<MTLComputePipelineState> pass1PSO = getCachedAttnPSO(
        pass1_key, [&]() { return make_decode_name("sdpa_decode_split1_"); });
    id<MTLComputePipelineState> pass2PSO = getCachedAttnPSO(pass2_key, [&]() {
      return "sdpa_decode_split2_" + scalarToMetalTypeString(dt) + "_d" +
             std::to_string(E);
    });

    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:pass1PSO];
        [computeEncoder setBuffer:q_buf offset:q_off atIndex:0];
        [computeEncoder setBuffer:k_buf offset:k_off atIndex:1];
        [computeEncoder setBuffer:v_buf offset:v_off atIndex:2];
        [computeEncoder setBuffer:scratch_buf offset:0 atIndex:3];
        [computeEncoder setBuffer:scratch_buf offset:l_off atIndex:4];
        [computeEncoder setBuffer:scratch_buf offset:m_off atIndex:5];
        [computeEncoder setBuffer:m_buf offset:0 atIndex:6];
        [computeEncoder setBytes:&p length:sizeof(p) atIndex:7];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(
                            static_cast<NSUInteger>(B * num_groups),
                            static_cast<NSUInteger>(L),
                            static_cast<NSUInteger>(num_splits))
                       threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [computeEncoder setComputePipelineState:pass2PSO];
        [computeEncoder setBuffer:scratch_buf offset:0 atIndex:0];
        [computeEncoder setBuffer:scratch_buf offset:l_off atIndex:1];
        [computeEncoder setBuffer:scratch_buf offset:m_off atIndex:2];
        [computeEncoder setBuffer:out_buf offset:0 atIndex:3];
        [computeEncoder setBytes:&p length:sizeof(p) atIndex:4];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(
                            static_cast<NSUInteger>(B * H),
                            static_cast<NSUInteger>(L), 1)
                       threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    });
  }

  return unsqueezed ? ops::squeeze(output, 1) : output;
}

// ---------------------------------------------------------------------------
// FlashAttention prefill (Metal 4 NAX v2, register-resident FP32 fast prefill,
// and Metal 3.2 simdgroup_matrix fallback)
// ---------------------------------------------------------------------------
std::optional<Tensor> sdpa_prefill_shader(const Tensor& q_in,
                                          const Tensor& k_in,
                                          const Tensor& v_in,
                                          const std::optional<Tensor>& mask_,
                                          bool is_causal,
                                          double scale_factor,
                                          double softcap_val,
                                          int64_t gqa_factor,
                                          bool unsqueezed) {
  const int64_t B = q_in.size(0);
  const int64_t H = q_in.size(1);
  const int64_t qL = q_in.size(2);
  const int64_t kL = k_in.size(2);
  const int64_t D = q_in.size(3);
  const DType dt = q_in.dtype();
  if (!prefill_attention_supports_head_dim(D) || !is_supported_attn_dtype(dt) ||
      v_in.size(1) != k_in.size(1)) {
    return std::nullopt;
  }

  UnitStrideView qv = prepareUnitStrideView(q_in);
  UnitStrideView kv = prepareUnitStrideView(k_in);
  UnitStrideView vv = prepareUnitStrideView(v_in);
  const Tensor& q = qv.backing;
  const Tensor& k = kv.backing;
  const Tensor& v = vv.backing;
  if (q.stride(-1) != 1 || k.stride(-1) != 1 || v.stride(-1) != 1) {
    return std::nullopt;
  }

  const bool has_mask = mask_.has_value() && mask_->defined();
  Tensor mask;
  if (has_mask) {
    Tensor m = *mask_;
    if (m.dtype() == DType::Bool || m.dtype() == dt) {
      if (m.dim() == 2) {
        m = ops::view(m, {1, 1, m.size(0), m.size(1)});
      } else if (m.dim() == 3) {
        m = ops::view(m, {m.size(0), 1, m.size(1), m.size(2)});
      }
      if (m.dim() != 4) {
        return std::nullopt;
      }
      mask = materializeForGraph(m);
    } else {
      return std::nullopt;
    }
  }

  Tensor output = alloc_tensor_4d(B, H, qL, D, dt, q.device());
  if (output.numel() == 0) {
    return unsqueezed ? ops::squeeze(output, 1) : output;
  }

  id<MTLBuffer> q_buf = qv.buf;
  id<MTLBuffer> k_buf = kv.buf;
  id<MTLBuffer> v_buf = vv.buf;
  const NSUInteger q_off = qv.byte_offset;
  const NSUInteger k_off = kv.byte_offset;
  const NSUInteger v_off = vv.byte_offset;
  id<MTLBuffer> o_buf = mtlBufferOf(output);
  MPSStream* mpsStream = getCurrentMPSStream();

  // Fast Path A: Unmasked zero-softcap aligned Metal 4 NAX v2 (FP16, BF16,
  // and TF32 FP32 when float32MatmulPrecision != HIGHEST; ALIGNED fast-path
  // specialization, in-place float S->P MMA, TG-uniform L1 sync, zero smem).
  const NSUInteger v4_byte_mask =
      (dt == DType::Float32) ? 15u : 7u;
  auto is_al4_i32 = [&](const Tensor& t, NSUInteger byte_off) {
    return (byte_off & v4_byte_mask) == 0u && (t.stride(0) & 3) == 0 &&
           (t.stride(1) & 3) == 0 && (t.stride(2) & 3) == 0 &&
           t.stride(2) <= (1LL << 20);
  };
  const bool nax_v2_aligned =
      is_al4_i32(q, q_off) && is_al4_i32(k, k_off) && is_al4_i32(v, v_off) &&
      is_al4_i32(output, 0u);
  const bool can_nax_v2 = !has_mask && softcap_val == 0.0 && nax_v2_aligned &&
      supports_nax_head_dim(D) &&
      (((dt == DType::Float16 || dt == DType::BFloat16) && has_nax_sdpa_v2()) ||
       (dt == DType::Float32 && allow_tf32_sdpa() && has_nax_sdpa_v2_f32()));
  if (can_nax_v2) {
    PrefillAttnParamsHost params{};
    params.B = static_cast<int>(B);
    params.H = static_cast<int>(H);
    params.D = static_cast<int>(D);
    params.qL = static_cast<int>(qL);
    params.kL = static_cast<int>(kL);
    params.gqa_factor = static_cast<int>(gqa_factor);
    params.scale = static_cast<float>(scale_factor);
    params.softcapping = static_cast<float>(softcap_val);
    params.Q_strides[0] = q.stride(0);
    params.Q_strides[1] = q.stride(1);
    params.Q_strides[2] = q.stride(2);
    params.K_strides[0] = k.stride(0);
    params.K_strides[1] = k.stride(1);
    params.K_strides[2] = k.stride(2);
    params.V_strides[0] = v.stride(0);
    params.V_strides[1] = v.stride(1);
    params.V_strides[2] = v.stride(2);
    params.O_strides[0] = output.stride(0);
    params.O_strides[1] = output.stride(1);
    params.O_strides[2] = output.stride(2);

    id<MTLComputePipelineState> v2PSO = nil;
    NSUInteger nQ = static_cast<NSUInteger>((qL + 63) / 64);
    MTLSize tpg_dims = MTLSizeMake(32, 4, 1);

    // 8-simdgroup (BQ=128, 256 threads/TG) path for non-causal BD=64 TF32
    // halves K/V L2/DRAM traffic when supported by the GPU's register budget.
    const bool wm8_al = ((qL & 127) == 0) && ((kL & 31) == 0);
    const bool try_wm8 =
        (dt == DType::Float32) && (D == 64) && !is_causal && (qL >= 128) && (kL >= 32);
    if (try_wm8) {
      const uint32_t dt_code = attn_dtype_code(dt);
      const uint32_t slot = (dt_code << 1) | (wm8_al ? 1u : 0u);
      const uint32_t wm8_key = (28u << 24) | slot;
      thread_local bool wm8_probed[8] = {};
      thread_local id<MTLComputePipelineState> wm8_pso_cache[8] = {};
      if (!wm8_probed[slot]) {
        wm8_probed[slot] = true;
        const std::string kname = "prefill_nax_v2_wm8_" +
            prefill_dtype_str(dt) + "_bd64_dc0" + (wm8_al ? "_al1" : "");
        if (MetalShaderLibrary::getBundledLibrary().hasFunction(kname)) {
          id<MTLComputePipelineState> pso = getCachedAttnPSO(
              wm8_key, [&]() { return kname; }, 0x7u, 0x8u);
          if (pso && [pso maxTotalThreadsPerThreadgroup] >= 256) {
            wm8_pso_cache[slot] = pso;
          }
        }
      }
      if (wm8_pso_cache[slot] != nil) {
        v2PSO = wm8_pso_cache[slot];
        nQ = static_cast<NSUInteger>((qL + 127) / 128);
        tpg_dims = MTLSizeMake(32, 8, 1);
      }
    }

    if (v2PSO == nil) {
      const bool v2_al_qk = ((qL & 63) == 0) && ((kL & 31) == 0);
      const uint32_t v2_key = (16u << 24) | (attn_dtype_code(dt) << 5) |
          (nax_dim_tag(D) << 2) | (v2_al_qk ? 2u : 0u) | (is_causal ? 1u : 0u);
      v2PSO = getCachedAttnPSO(
          v2_key,
          [&]() {
            return "prefill_nax_v2_" + prefill_dtype_str(dt) + "_bd" +
                   std::to_string(D) + "_dc" + (is_causal ? "1" : "0") +
                   (v2_al_qk ? "_al1" : "");
          },
          0x7u, 0x8u);
    }

    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:v2PSO];
        [computeEncoder setBuffer:q_buf offset:q_off atIndex:0];
        [computeEncoder setBuffer:k_buf offset:k_off atIndex:1];
        [computeEncoder setBuffer:v_buf offset:v_off atIndex:2];
        [computeEncoder setBuffer:o_buf offset:0 atIndex:3];
        [computeEncoder setBytes:&params length:sizeof(params) atIndex:4];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(
                            nQ, static_cast<NSUInteger>(H),
                            static_cast<NSUInteger>(B))
                       threadsPerThreadgroup:tpg_dims];
      }
    });
    return unsqueezed ? ops::squeeze(output, 1) : output;
  }

  // Fast Path B: Metal 3.2 register-resident high-occupancy FP32 prefill
  // (strict IEEE-754 FP32 / non-NAX Macs, D in {32, 64, 128}, no mask,
  // zero softcap, 16-byte aligned; 0-Vs-conflict Ks/Vs smem).
  auto is_f32_al4 = [](const Tensor& t, NSUInteger byte_off) {
    return (byte_off & 15u) == 0u && (t.stride(0) & 3) == 0 &&
           (t.stride(1) & 3) == 0 && (t.stride(2) & 3) == 0;
  };
  const bool f32_fast_aligned = is_f32_al4(q, q_off) && is_f32_al4(k, k_off) &&
      is_f32_al4(v, v_off) && is_f32_al4(output, 0u);
  if (!has_mask && softcap_val == 0.0 && f32_fast_aligned &&
      dt == DType::Float32 && (D == 32 || D == 64 || D == 128)) {
    id<MTLComputePipelineState> f32PSO = nil;
    NSUInteger nQ = static_cast<NSUInteger>((qL + 31) / 32);
    NSUInteger tgp_w = 128;

    // Zero-bank-conflict non-aliased BK=32 (LDK=36, LDV=72, 18.0 KiB, 2
    // barriers/iter, pre-scaled Q_reg, lazy softmax) for aligned non-causal
    // BD=64 strict FP32.
    if (D == 64 && !is_causal && (qL & 31) == 0 && (kL & 31) == 0) {
      thread_local bool bk32_probed = false;
      thread_local id<MTLComputePipelineState> bk32_pso = nil;
      if (!bk32_probed) {
        bk32_probed = true;
        const std::string kname = "prefill_attention_f32_fast_d64_bk32_dc0_al1";
        if (MetalShaderLibrary::getBundledLibrary().hasFunction(kname)) {
          bk32_pso = getCachedAttnPSO(
              (27u << 24), [&]() { return kname; }, 0x7u, 0x8u);
        }
      }
      if (bk32_pso != nil) {
        f32PSO = bk32_pso;
        nQ = static_cast<NSUInteger>(qL / 32);
        tgp_w = 128;
      }
    }

    if (f32PSO == nil) {
      const int64_t bk_mask = (D >= 64) ? 15 : 31;
      const bool f32_al_qk = ((qL & 31) == 0) && ((kL & bk_mask) == 0);
      const uint32_t dim_tag = (D == 32) ? 0u : ((D == 64) ? 1u : 2u);
      const uint32_t f32_key = (15u << 24) | (dim_tag << 2) |
          (f32_al_qk ? 2u : 0u) | (is_causal ? 1u : 0u);
      f32PSO = getCachedAttnPSO(
          f32_key,
          [&]() {
            return "prefill_attention_f32_fast_d" + std::to_string(D) + "_dc" +
                   (is_causal ? "1" : "0") + (f32_al_qk ? "_al1" : "");
          },
          0x7u, 0x8u);
    }
    PrefillF32FastParamsHost fp{};
    fp.B = static_cast<uint32_t>(B);
    fp.H = static_cast<uint32_t>(H);
    fp.H_kv = static_cast<uint32_t>(k.size(1));
    fp.Lq = static_cast<uint32_t>(qL);
    fp.Lk = static_cast<uint32_t>(kL);
    fp.D = static_cast<uint32_t>(D);
    fp.scale = static_cast<float>(scale_factor);
    fp.softcap = static_cast<float>(softcap_val);
    fp.q_strides[0] = static_cast<uint64_t>(q.stride(0));
    fp.q_strides[1] = static_cast<uint64_t>(q.stride(1));
    fp.q_strides[2] = static_cast<uint64_t>(q.stride(2));
    fp.k_strides[0] = static_cast<uint64_t>(k.stride(0));
    fp.k_strides[1] = static_cast<uint64_t>(k.stride(1));
    fp.k_strides[2] = static_cast<uint64_t>(k.stride(2));
    fp.v_strides[0] = static_cast<uint64_t>(v.stride(0));
    fp.v_strides[1] = static_cast<uint64_t>(v.stride(1));
    fp.v_strides[2] = static_cast<uint64_t>(v.stride(2));
    fp.o_strides[0] = static_cast<uint64_t>(output.stride(0));
    fp.o_strides[1] = static_cast<uint64_t>(output.stride(1));
    fp.o_strides[2] = static_cast<uint64_t>(output.stride(2));

    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:f32PSO];
        [computeEncoder setBuffer:q_buf offset:q_off atIndex:0];
        [computeEncoder setBuffer:k_buf offset:k_off atIndex:1];
        [computeEncoder setBuffer:v_buf offset:v_off atIndex:2];
        [computeEncoder setBuffer:o_buf offset:0 atIndex:3];
        [computeEncoder setBytes:&fp length:sizeof(fp) atIndex:4];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(
                            nQ, static_cast<NSUInteger>(H),
                            static_cast<NSUInteger>(B))
                       threadsPerThreadgroup:MTLSizeMake(tgp_w, 1, 1)];
      }
    });
    return unsqueezed ? ops::squeeze(output, 1) : output;
  }

  PrefillAttnParamsHost params{};
  params.B = static_cast<int>(B);
  params.H = static_cast<int>(H);
  params.D = static_cast<int>(D);
  params.qL = static_cast<int>(qL);
  params.kL = static_cast<int>(kL);
  params.gqa_factor = static_cast<int>(gqa_factor);
  params.scale = static_cast<float>(scale_factor);
  params.softcapping = static_cast<float>(softcap_val);
  params.Q_strides[0] = q.stride(0);
  params.Q_strides[1] = q.stride(1);
  params.Q_strides[2] = q.stride(2);
  params.K_strides[0] = k.stride(0);
  params.K_strides[1] = k.stride(1);
  params.K_strides[2] = k.stride(2);
  params.V_strides[0] = v.stride(0);
  params.V_strides[1] = v.stride(1);
  params.V_strides[2] = v.stride(2);
  params.O_strides[0] = output.stride(0);
  params.O_strides[1] = output.stride(1);
  params.O_strides[2] = output.stride(2);

  const bool mask_is_bool = has_mask && (mask.dtype() == DType::Bool);
  const bool use_nax =
      has_nax_sdpa_prefill() && (dt == DType::Float16 || dt == DType::BFloat16) &&
      supports_nax_head_dim(D);
  const PrefillBlockShape shape = use_nax
      ? PrefillBlockShape{64, 32, 4, 1}
      : prefill_block_shape_for_head_dim(D, dt);
  const uint32_t pso_key = ((use_nax ? 5u : 4u) << 24) |
      (attn_dtype_code(dt) << 12) | (static_cast<uint32_t>(D) << 3) |
      (has_mask ? 4u : 0u) | (mask_is_bool ? 2u : 0u) | (is_causal ? 1u : 0u);

  id<MTLComputePipelineState> PSO = getCachedAttnPSO(pso_key, [&]() {
    const std::string dtype_str = prefill_dtype_str(dt);
    const std::string mask_dtype_str = mask_is_bool ? "bool_" : dtype_str;
    if (use_nax) {
      return "prefill_attention_nax_" + dtype_str + "_bd" + std::to_string(D) +
             "_hm" + (has_mask ? "1" : "0") + "_dc" + (is_causal ? "1" : "0") +
             "_mask" + mask_dtype_str;
    }
    return "prefill_attention_" + dtype_str + "_bq" +
           std::to_string(shape.BQ) + "_bk" + std::to_string(shape.BK) +
           "_bd" + std::to_string(D) + "_wm" + std::to_string(shape.WM) +
           "_wn" + std::to_string(shape.WN) + "_hm" + (has_mask ? "1" : "0") +
           "_dc" + (is_causal ? "1" : "0") + "_mask" + mask_dtype_str;
  });

  PrefillAttnMaskParamsHost mask_params{};
  if (has_mask) {
    mask_params.M_strides[0] = mask.size(0) > 1 ? mask.stride(0) : 0;
    mask_params.M_strides[1] = mask.size(1) > 1 ? mask.stride(1) : 0;
    mask_params.M_strides[2] = mask.size(2) > 1 ? mask.stride(2) : 0;
    mask_params.M_strides[3] = mask.size(3) > 1 ? mask.stride(3) : 0;
  }

  id<MTLBuffer> m_buf = has_mask ? mtlBufferOf(mask) : nil;

  const int64_t nQ = (qL + shape.BQ - 1) / shape.BQ;
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:PSO];
      [computeEncoder setBuffer:q_buf offset:q_off atIndex:0];
      [computeEncoder setBuffer:k_buf offset:k_off atIndex:1];
      [computeEncoder setBuffer:v_buf offset:v_off atIndex:2];
      [computeEncoder setBuffer:o_buf offset:0 atIndex:3];
      [computeEncoder setBytes:&params length:sizeof(params) atIndex:4];
      [computeEncoder setBytes:&mask_params length:sizeof(mask_params) atIndex:5];
      [computeEncoder setBuffer:m_buf offset:0 atIndex:6];
      MTLSize gridSize = MTLSizeMake(static_cast<NSUInteger>(nQ),
                                     static_cast<NSUInteger>(H),
                                     static_cast<NSUInteger>(B));
      MTLSize threadgroupSize =
          MTLSizeMake(32, static_cast<NSUInteger>(shape.WM),
                      static_cast<NSUInteger>(shape.WN));
      [computeEncoder dispatchThreadgroups:gridSize
                     threadsPerThreadgroup:threadgroupSize];
    }
  });

  return unsqueezed ? ops::squeeze(output, 1) : output;
}

// ---------------------------------------------------------------------------
// Native Metal general dense FlashAttention forward returning (O, LSE).
// Works for both [B, H, L, D] (`heads_second = true`) and [B, L, H, D]
// (`heads_second = false`), any D <= 256, GQA, causal/window, softcap, mask.
// ---------------------------------------------------------------------------
std::pair<Tensor, Tensor> flash_dense_fwd_lse_impl(
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    const std::optional<Tensor>& attn_mask,
    bool heads_second,
    int64_t win_left,
    int64_t win_right,
    bool causal_top_left,
    double scale_factor,
    double softcap_val) {
  const DType dt_in = q_in.dtype();
  const int64_t B_in = q_in.size(0);
  const int64_t H_in = heads_second ? q_in.size(1) : q_in.size(2);
  const int64_t Lq_in = heads_second ? q_in.size(2) : q_in.size(1);
  const int64_t D_in = q_in.size(3);
  const int64_t H_kv_in = heads_second ? k_in.size(1) : k_in.size(2);
  const int64_t Lk_in = heads_second ? k_in.size(2) : k_in.size(1);
  const bool no_mask_in = !attn_mask.has_value() || !attn_mask->defined();

  // Metal 4 NAX fast forward-with-LSE path (FP16/BF16, plus TF32 FP32 when
  // float32MatmulPrecision != HIGHEST).
  const bool can_nax_lse = no_mask_in && supports_nax_head_dim(D_in) &&
      k_in.size(3) == D_in && v_in.size(3) == D_in && H_kv_in > 0 &&
      (H_in % H_kv_in == 0) &&
      (((dt_in == DType::Float16 || dt_in == DType::BFloat16) && has_nax_sdpa_bwd()) ||
       (dt_in == DType::Float32 && allow_tf32_sdpa() && has_nax_sdpa_bwd_f32()));
  if (can_nax_lse) {
    Tensor out = alloc_tensor_4d(
        q_in.size(0), q_in.size(1), q_in.size(2), q_in.size(3), dt_in,
        q_in.device());
    Tensor lse = alloc_tensor_3d(B_in, H_in, Lq_in, DType::Float32, q_in.device());
    if (out.numel() == 0) {
      return {out, lse};
    }
    UnitStrideView qv = prepareUnitStrideView(q_in);
    UnitStrideView kv = prepareUnitStrideView(k_in);
    UnitStrideView vv = prepareUnitStrideView(v_in);
    const Tensor& q = qv.backing;
    const Tensor& k = kv.backing;
    const Tensor& v = vv.backing;

    const int h_dim = heads_second ? 1 : 2;
    const int s_dim = heads_second ? 2 : 1;
    FlashNaxParamsHost np{};
    np.B = static_cast<uint32_t>(B_in);
    np.H = static_cast<uint32_t>(H_in);
    np.H_kv = static_cast<uint32_t>(H_kv_in);
    np.Lq = static_cast<uint32_t>(Lq_in);
    np.Lk = static_cast<uint32_t>(Lk_in);
    np.D = static_cast<uint32_t>(D_in);
    np.win_left = static_cast<int32_t>(win_left);
    np.win_right = static_cast<int32_t>(win_right);
    np.scale = static_cast<float>(scale_factor);
    np.softcap = static_cast<float>(softcap_val);
    np.causal_top_left = causal_top_left ? 1u : 0u;
    np.q_strides[0] = static_cast<uint64_t>(q.stride(0));
    np.q_strides[1] = static_cast<uint64_t>(q.stride(h_dim));
    np.q_strides[2] = static_cast<uint64_t>(q.stride(s_dim));
    np.k_strides[0] = static_cast<uint64_t>(k.stride(0));
    np.k_strides[1] = static_cast<uint64_t>(k.stride(h_dim));
    np.k_strides[2] = static_cast<uint64_t>(k.stride(s_dim));
    np.v_strides[0] = static_cast<uint64_t>(v.stride(0));
    np.v_strides[1] = static_cast<uint64_t>(v.stride(h_dim));
    np.v_strides[2] = static_cast<uint64_t>(v.stride(s_dim));
    np.o_strides[0] = static_cast<uint64_t>(out.stride(0));
    np.o_strides[1] = static_cast<uint64_t>(out.stride(h_dim));
    np.o_strides[2] = static_cast<uint64_t>(out.stride(s_dim));
    np.lse_strides[0] = static_cast<uint64_t>(lse.stride(0));
    np.lse_strides[1] = static_cast<uint64_t>(lse.stride(1));
    np.lse_strides[2] = static_cast<uint64_t>(lse.stride(2));

    const uint32_t pso_key =
        (17u << 24) | (attn_dtype_code(dt_in) << 4) | (nax_dim_tag(D_in) << 1);
    id<MTLComputePipelineState> pso = getCachedAttnPSO(
        pso_key,
        [&]() {
          return "flash_fwd_lse_nax_" + scalarToMetalTypeString(dt_in) + "_d" +
                 std::to_string(D_in);
        },
        0x7u, 0x18u);
    id<MTLBuffer> q_buf = qv.buf;
    id<MTLBuffer> k_buf = kv.buf;
    id<MTLBuffer> v_buf = vv.buf;
    const NSUInteger q_off = qv.byte_offset;
    const NSUInteger k_off = kv.byte_offset;
    const NSUInteger v_off = vv.byte_offset;
    id<MTLBuffer> o_buf = mtlBufferOf(out);
    id<MTLBuffer> lse_buf = mtlBufferOf(lse);
    const NSUInteger n_qb = static_cast<NSUInteger>((Lq_in + 63) / 64);

    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:q_buf offset:q_off atIndex:0];
        [encoder setBuffer:k_buf offset:k_off atIndex:1];
        [encoder setBuffer:v_buf offset:v_off atIndex:2];
        [encoder setBuffer:o_buf offset:0 atIndex:3];
        [encoder setBuffer:lse_buf offset:0 atIndex:4];
        [encoder setBuffer:lse_buf offset:0 atIndex:5];
        [encoder setBytes:&np length:sizeof(np) atIndex:6];
        [encoder dispatchThreadgroups:MTLSizeMake(n_qb,
                                                  static_cast<NSUInteger>(H_in),
                                                  static_cast<NSUInteger>(B_in))
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    });
    return {out, lse};
  }

  Tensor q = materializeForGraph(q_in);
  Tensor k = materializeForGraph(k_in);
  Tensor v = materializeForGraph(v_in);
  const DType dt = q.dtype();
  const int64_t B = q.size(0);
  const int64_t H = heads_second ? q.size(1) : q.size(2);
  const int64_t Lq = heads_second ? q.size(2) : q.size(1);
  const int64_t D = q.size(3);
  const int64_t H_kv = heads_second ? k.size(1) : k.size(2);
  const int64_t Lk = heads_second ? k.size(2) : k.size(1);

  if (D > 256) {
    TP_THROW(RuntimeError,
             "MPS native flash attention supports head_dim <= 256, got ", D);
  }

  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(q.shape()), dt,
                             q.device());
  Tensor lse = Tensor::empty({B, H, Lq}, DType::Float32, q.device());
  if (out.numel() == 0) {
    return {out, lse};
  }

  Tensor mask_c;
  uint32_t mask_mode = 0;
  uint64_t mask_strides[4] = {0, 0, 0, 0};
  prepare_attn_mask_4d(attn_mask, B, H, Lq, Lk, mask_c, mask_mode, mask_strides);

  FlashDenseAttnParamsHost p{};
  p.B = static_cast<uint32_t>(B);
  p.H = static_cast<uint32_t>(H);
  p.H_kv = static_cast<uint32_t>(H_kv);
  p.Lq = static_cast<uint32_t>(Lq);
  p.Lk = static_cast<uint32_t>(Lk);
  p.D = static_cast<uint32_t>(D);
  p.win_left = static_cast<int32_t>(win_left);
  p.win_right = static_cast<int32_t>(win_right);
  p.scale = static_cast<float>(scale_factor);
  p.softcap = static_cast<float>(softcap_val);
  p.mask_mode = mask_mode;
  p.causal_top_left = causal_top_left ? 1u : 0u;
  p.is_packed = 0u;

  const int h_dim = heads_second ? 1 : 2;
  const int s_dim = heads_second ? 2 : 1;
  p.q_strides[0] = static_cast<uint64_t>(q.stride(0));
  p.q_strides[1] = static_cast<uint64_t>(q.stride(h_dim));
  p.q_strides[2] = static_cast<uint64_t>(q.stride(s_dim));
  p.k_strides[0] = static_cast<uint64_t>(k.stride(0));
  p.k_strides[1] = static_cast<uint64_t>(k.stride(h_dim));
  p.k_strides[2] = static_cast<uint64_t>(k.stride(s_dim));
  p.v_strides[0] = static_cast<uint64_t>(v.stride(0));
  p.v_strides[1] = static_cast<uint64_t>(v.stride(h_dim));
  p.v_strides[2] = static_cast<uint64_t>(v.stride(s_dim));
  p.o_strides[0] = static_cast<uint64_t>(out.stride(0));
  p.o_strides[1] = static_cast<uint64_t>(out.stride(h_dim));
  p.o_strides[2] = static_cast<uint64_t>(out.stride(s_dim));
  p.lse_strides[0] = static_cast<uint64_t>(lse.stride(0));
  p.lse_strides[1] = static_cast<uint64_t>(lse.stride(1));
  p.lse_strides[2] = static_cast<uint64_t>(lse.stride(2));
  for (int i = 0; i < 4; ++i) p.mask_strides[i] = mask_strides[i];

  const bool use_tiled_fwd =
      (mask_mode == 0u) &&
      (dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16) &&
      (D == 32 || D == 64 || D == 128);
  const std::string suffix = scalarToMetalTypeString(dt);
  const uint32_t dt_code = attn_dtype_code(dt);
  const uint32_t dim_tag = (D == 32) ? 0u : ((D == 64) ? 1u : 2u);
  id<MTLComputePipelineState> pso = use_tiled_fwd
      ? getCachedAttnPSO(
            (11u << 24) | (dt_code << 2) | dim_tag,
            [&]() {
              return "flash_fwd_lse_tiled_" + suffix + "_d" + std::to_string(D);
            })
      : getCachedAttnPSO(
            (12u << 24) | dt_code,
            [&]() { return "flash_sdpa_fwd_lse_" + suffix; });

  id<MTLBuffer> q_buf = mtlBufferOf(q);
  id<MTLBuffer> k_buf = mtlBufferOf(k);
  id<MTLBuffer> v_buf = mtlBufferOf(v);
  id<MTLBuffer> m_buf = (mask_mode != 0) ? mtlBufferOf(mask_c) : nil;
  id<MTLBuffer> o_buf = mtlBufferOf(out);
  id<MTLBuffer> lse_buf = mtlBufferOf(lse);

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      if (use_tiled_fwd) {
        const NSUInteger n_qb = static_cast<NSUInteger>((Lq + 31) / 32);
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:k_buf offset:0 atIndex:1];
        [encoder setBuffer:v_buf offset:0 atIndex:2];
        [encoder setBuffer:o_buf offset:0 atIndex:3];
        [encoder setBuffer:lse_buf offset:0 atIndex:4];
        [encoder setBytes:&p length:sizeof(p) atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake(n_qb,
                                                  static_cast<NSUInteger>(H),
                                                  static_cast<NSUInteger>(B))
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:k_buf offset:0 atIndex:1];
        [encoder setBuffer:v_buf offset:0 atIndex:2];
        [encoder setBuffer:m_buf offset:0 atIndex:3];
        [encoder setBuffer:o_buf offset:0 atIndex:4];
        [encoder setBuffer:lse_buf offset:0 atIndex:5];
        [encoder setBytes:&p length:sizeof(p) atIndex:6];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(Lq),
                                                  static_cast<NSUInteger>(H),
                                                  static_cast<NSUInteger>(B))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }
  });
  return {out, lse};
}

// ---------------------------------------------------------------------------
// Metal 4 NAX Fused SDPA Backward (no precomputed O/LSE):
// Single coalesced encoder running 3 zero-smem zero-barrier NAX kernels:
//   1. flash_fwd_lse_d_nax -> computes LSE & D_vec in registers (zero O alloc!)
//   2. flash_bwd_dq_nax    -> computes dQ
//   3. flash_bwd_dkv_nax   -> computes dK, dV (zero atomics, GQA-fused)
// Zero-copy on strided Q/K/V/dO views, supports causal/window/GQA/softcap &
// Graph capture across all sequence lengths.
// ---------------------------------------------------------------------------
std::tuple<Tensor, Tensor, Tensor> flash_sdpa_bwd_nax_fused_impl(
    const Tensor& go_in,
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    bool heads_second,
    int64_t win_left,
    int64_t win_right,
    bool causal_top_left,
    double scale_factor,
    double softcap_val) {
  const DType dt = q_in.dtype();
  const int64_t B = q_in.size(0);
  const int64_t H = heads_second ? q_in.size(1) : q_in.size(2);
  const int64_t Lq = heads_second ? q_in.size(2) : q_in.size(1);
  const int64_t D = q_in.size(3);
  const int64_t H_kv = heads_second ? k_in.size(1) : k_in.size(2);
  const int64_t Lk = heads_second ? k_in.size(2) : k_in.size(1);

  Tensor dq = alloc_tensor_4d(
      q_in.size(0), q_in.size(1), q_in.size(2), q_in.size(3), dt,
      q_in.device());
  Tensor dk = alloc_tensor_4d(
      k_in.size(0), k_in.size(1), k_in.size(2), k_in.size(3), dt,
      k_in.device());
  Tensor dv = alloc_tensor_4d(
      v_in.size(0), v_in.size(1), v_in.size(2), v_in.size(3), dt,
      v_in.device());
  if (dq.numel() == 0 || dk.numel() == 0) {
    if (dq.numel() > 0) dq.zero_();
    if (dk.numel() > 0) dk.zero_();
    if (dv.numel() > 0) dv.zero_();
    return {dq, dk, dv};
  }

  UnitStrideView qv = prepareUnitStrideView(q_in);
  UnitStrideView kv = prepareUnitStrideView(k_in);
  UnitStrideView vv = prepareUnitStrideView(v_in);
  UnitStrideView gov = prepareUnitStrideView(go_in);
  const Tensor& q = qv.backing;
  const Tensor& k = kv.backing;
  const Tensor& v = vv.backing;
  const Tensor& go = gov.backing;

  const int64_t lq_pad = (Lq + 3) & ~int64_t(3);
  const int64_t lse_elems = B * H * lq_pad;
  const int64_t lse_bytes =
      ((lse_elems * static_cast<int64_t>(sizeof(float))) + 255) & ~int64_t(255);
  const int64_t total_scratch_bytes = 2 * lse_bytes;

  MPSStream* stream = getCurrentMPSStream();
  Tensor bwd_scratch;
  if (!stream->isCapturing()) {
    static std::mutex bwd_scratch_mu;
    static std::unordered_map<uint32_t, Tensor> stream_bwd_scratch;
    std::lock_guard<std::mutex> lk(bwd_scratch_mu);
    Tensor& cached = stream_bwd_scratch[stream->streamId()];
    if (!cached.defined() || cached.numel() < total_scratch_bytes) {
      const int64_t alloc_bytes =
          std::max<int64_t>(total_scratch_bytes, 1024 * 1024);
      cached = Tensor::empty({alloc_bytes}, DType::UInt8, q.device());
    }
    bwd_scratch = cached;
  } else {
    bwd_scratch = Tensor::empty({total_scratch_bytes}, DType::UInt8, q.device());
  }

  const int h_dim = heads_second ? 1 : 2;
  const int s_dim = heads_second ? 2 : 1;
  FlashNaxParamsHost np{};
  np.B = static_cast<uint32_t>(B);
  np.H = static_cast<uint32_t>(H);
  np.H_kv = static_cast<uint32_t>(H_kv);
  np.Lq = static_cast<uint32_t>(Lq);
  np.Lk = static_cast<uint32_t>(Lk);
  np.D = static_cast<uint32_t>(D);
  np.win_left = static_cast<int32_t>(win_left);
  np.win_right = static_cast<int32_t>(win_right);
  np.scale = static_cast<float>(scale_factor);
  np.softcap = static_cast<float>(softcap_val);
  np.causal_top_left = causal_top_left ? 1u : 0u;
  np.q_strides[0] = static_cast<uint64_t>(q.stride(0));
  np.q_strides[1] = static_cast<uint64_t>(q.stride(h_dim));
  np.q_strides[2] = static_cast<uint64_t>(q.stride(s_dim));
  np.k_strides[0] = static_cast<uint64_t>(k.stride(0));
  np.k_strides[1] = static_cast<uint64_t>(k.stride(h_dim));
  np.k_strides[2] = static_cast<uint64_t>(k.stride(s_dim));
  np.v_strides[0] = static_cast<uint64_t>(v.stride(0));
  np.v_strides[1] = static_cast<uint64_t>(v.stride(h_dim));
  np.v_strides[2] = static_cast<uint64_t>(v.stride(s_dim));
  np.do_strides[0] = static_cast<uint64_t>(go.stride(0));
  np.do_strides[1] = static_cast<uint64_t>(go.stride(h_dim));
  np.do_strides[2] = static_cast<uint64_t>(go.stride(s_dim));
  np.dq_strides[0] = static_cast<uint64_t>(dq.stride(0));
  np.dq_strides[1] = static_cast<uint64_t>(dq.stride(h_dim));
  np.dq_strides[2] = static_cast<uint64_t>(dq.stride(s_dim));
  np.dk_strides[0] = static_cast<uint64_t>(dk.stride(0));
  np.dk_strides[1] = static_cast<uint64_t>(dk.stride(h_dim));
  np.dk_strides[2] = static_cast<uint64_t>(dk.stride(s_dim));
  np.dv_strides[0] = static_cast<uint64_t>(dv.stride(0));
  np.dv_strides[1] = static_cast<uint64_t>(dv.stride(h_dim));
  np.dv_strides[2] = static_cast<uint64_t>(dv.stride(s_dim));
  np.lse_strides[0] = static_cast<uint64_t>(H * lq_pad);
  np.lse_strides[1] = static_cast<uint64_t>(lq_pad);
  np.lse_strides[2] = 1ull;

  const std::string suffix = scalarToMetalTypeString(dt);
  const uint32_t dt_code = attn_dtype_code(dt);
  const uint32_t dtag = nax_dim_tag(D);
  id<MTLComputePipelineState> fwd_d_pso = getCachedAttnPSO(
      (17u << 24) | (dt_code << 4) | (dtag << 1) | 1u,
      [&]() {
        return "flash_fwd_lse_d_nax_" + suffix + "_d" + std::to_string(D);
      },
      0xFu, 0x30u);
  id<MTLComputePipelineState> dq_pso = getCachedAttnPSO(
      (18u << 24) | (dt_code << 4) | dtag,
      [&]() {
        return "flash_bwd_dq_nax_" + suffix + "_d" + std::to_string(D);
      },
      0x3Fu, 0x40u);
  const bool use_dkv_dsplit = (D == 128) && (softcap_val == 0.0);
  id<MTLComputePipelineState> dkv_pso = use_dkv_dsplit
      ? getCachedAttnPSO(
            (26u << 24) | dt_code,
            [&]() {
              return "flash_bwd_dkv_nax_dsplit_" + suffix + "_d128";
            },
            0x3Fu, 0xC0u)
      : getCachedAttnPSO(
            (19u << 24) | (dt_code << 4) | dtag,
            [&]() {
              return "flash_bwd_dkv_nax_" + suffix + "_d" + std::to_string(D);
            },
            0x3Fu, 0xC0u);

  id<MTLBuffer> q_buf = qv.buf;
  id<MTLBuffer> k_buf = kv.buf;
  id<MTLBuffer> v_buf = vv.buf;
  id<MTLBuffer> do_buf = gov.buf;
  const NSUInteger q_off = qv.byte_offset;
  const NSUInteger k_off = kv.byte_offset;
  const NSUInteger v_off = vv.byte_offset;
  const NSUInteger do_off = gov.byte_offset;
  id<MTLBuffer> scratch_buf = mtlBufferOf(bwd_scratch);
  const NSUInteger dvec_off = static_cast<NSUInteger>(lse_bytes);
  id<MTLBuffer> dq_buf = mtlBufferOf(dq);
  id<MTLBuffer> dk_buf = mtlBufferOf(dk);
  id<MTLBuffer> dv_buf = mtlBufferOf(dv);

  const NSUInteger n_qb = static_cast<NSUInteger>((Lq + 63) / 64);
  const NSUInteger n_kb =
      static_cast<NSUInteger>(use_dkv_dsplit ? ((Lk + 31) / 32) : ((Lk + 63) / 64));

  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      // Pass 1: Fused LSE + D_vec (zero O allocation/traffic)
      [encoder setComputePipelineState:fwd_d_pso];
      [encoder setBuffer:q_buf offset:q_off atIndex:0];
      [encoder setBuffer:k_buf offset:k_off atIndex:1];
      [encoder setBuffer:v_buf offset:v_off atIndex:2];
      [encoder setBuffer:do_buf offset:do_off atIndex:3];
      [encoder setBuffer:scratch_buf offset:0 atIndex:4];
      [encoder setBuffer:scratch_buf offset:dvec_off atIndex:5];
      [encoder setBytes:&np length:sizeof(np) atIndex:6];
      [encoder dispatchThreadgroups:MTLSizeMake(n_qb,
                                                static_cast<NSUInteger>(H),
                                                static_cast<NSUInteger>(B))
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Pass 2: NAX dQ
      [encoder setComputePipelineState:dq_pso];
      [encoder setBuffer:q_buf offset:q_off atIndex:0];
      [encoder setBuffer:k_buf offset:k_off atIndex:1];
      [encoder setBuffer:v_buf offset:v_off atIndex:2];
      [encoder setBuffer:do_buf offset:do_off atIndex:3];
      [encoder setBuffer:scratch_buf offset:0 atIndex:4];
      [encoder setBuffer:scratch_buf offset:dvec_off atIndex:5];
      [encoder setBuffer:dq_buf offset:0 atIndex:6];
      [encoder setBytes:&np length:sizeof(np) atIndex:7];
      [encoder dispatchThreadgroups:MTLSizeMake(n_qb,
                                                static_cast<NSUInteger>(H),
                                                static_cast<NSUInteger>(B))
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Pass 3: NAX dK, dV (zero atomics, GQA-fused)
      [encoder setComputePipelineState:dkv_pso];
      [encoder setBuffer:q_buf offset:q_off atIndex:0];
      [encoder setBuffer:k_buf offset:k_off atIndex:1];
      [encoder setBuffer:v_buf offset:v_off atIndex:2];
      [encoder setBuffer:do_buf offset:do_off atIndex:3];
      [encoder setBuffer:scratch_buf offset:0 atIndex:4];
      [encoder setBuffer:scratch_buf offset:dvec_off atIndex:5];
      [encoder setBuffer:dk_buf offset:0 atIndex:6];
      [encoder setBuffer:dv_buf offset:0 atIndex:7];
      [encoder setBytes:&np length:sizeof(np) atIndex:8];
      [encoder dispatchThreadgroups:MTLSizeMake(n_kb,
                                                static_cast<NSUInteger>(H_kv),
                                                static_cast<NSUInteger>(B))
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });
  return {dq, dk, dv};
}

// ---------------------------------------------------------------------------
// Native Metal FlashAttention-2 Backward (supports dense & packed varlen,
// GQA, causal/window, softcap, optional mask — zero atomics).
// ---------------------------------------------------------------------------
std::tuple<Tensor, Tensor, Tensor> flash_bwd_impl(
    const Tensor& grad_out_in,
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    const Tensor& out_in,
    const Tensor& lse_in,
    const std::optional<Tensor>& attn_mask,
    const std::optional<Tensor>& cu_seq_q_in,
    const std::optional<Tensor>& cu_seq_k_in,
    bool heads_second,
    int64_t win_left,
    int64_t win_right,
    bool causal_top_left,
    double scale_factor,
    double softcap_val) {
  const bool is_packed =
      cu_seq_q_in.has_value() && cu_seq_q_in->defined();
  const bool no_mask_in = !attn_mask.has_value() || !attn_mask->defined();
  const DType dt_in = q_in.dtype();
  const bool can_nax_bwd = !is_packed && no_mask_in &&
      q_in.dim() == 4 && k_in.dim() == 4 && v_in.dim() == 4 &&
      out_in.dim() == 4 && grad_out_in.dim() == 4 &&
      supports_nax_head_dim(q_in.size(3)) &&
      k_in.size(3) == q_in.size(3) && v_in.size(3) == q_in.size(3) &&
      out_in.size(3) == q_in.size(3) && grad_out_in.size(3) == q_in.size(3) &&
      (((dt_in == DType::Float16 || dt_in == DType::BFloat16) && has_nax_sdpa_bwd()) ||
       (dt_in == DType::Float32 && allow_tf32_sdpa() && has_nax_sdpa_bwd_f32()));
  if (can_nax_bwd) {
    const int64_t B = q_in.size(0);
    const int64_t H = heads_second ? q_in.size(1) : q_in.size(2);
    const int64_t Lq = heads_second ? q_in.size(2) : q_in.size(1);
    const int64_t D = q_in.size(3);
    const int64_t H_kv = heads_second ? k_in.size(1) : k_in.size(2);
    const int64_t Lk = heads_second ? k_in.size(2) : k_in.size(1);

    Tensor lse_f32 =
        (lse_in.dtype() == DType::Float32) ? lse_in : lse_in.to(DType::Float32);
    if (lse_f32.dim() == 4 && lse_f32.size(3) == 1) {
      lse_f32 = ops::squeeze(lse_f32, 3);
    }
    if (H_kv > 0 && (H % H_kv == 0) && lse_f32.dim() == 3 &&
        lse_f32.size(0) == B && lse_f32.size(1) == H && lse_f32.size(2) == Lq) {
      Tensor dq = Tensor::empty(static_cast<std::vector<int64_t>>(q_in.shape()),
                                dt_in, q_in.device());
      Tensor dk = Tensor::empty(static_cast<std::vector<int64_t>>(k_in.shape()),
                                dt_in, k_in.device());
      Tensor dv = Tensor::empty(static_cast<std::vector<int64_t>>(v_in.shape()),
                                dt_in, v_in.device());
      if (dq.numel() == 0 || dk.numel() == 0) {
        if (dq.numel() > 0) dq.zero_();
        if (dk.numel() > 0) dk.zero_();
        if (dv.numel() > 0) dv.zero_();
        return {dq, dk, dv};
      }

      UnitStrideView qv = prepareUnitStrideView(q_in);
      UnitStrideView kv = prepareUnitStrideView(k_in);
      UnitStrideView vv = prepareUnitStrideView(v_in);
      UnitStrideView ov = prepareUnitStrideView(out_in);
      UnitStrideView gov = prepareUnitStrideView(grad_out_in);
      const Tensor& q = qv.backing;
      const Tensor& k = kv.backing;
      const Tensor& v = vv.backing;
      const Tensor& o = ov.backing;
      const Tensor& go = gov.backing;

      Tensor lse = materializeForGraph(lse_f32);
      Tensor d_vec = Tensor::empty({B, H, Lq}, DType::Float32, q.device());

      const int h_dim = heads_second ? 1 : 2;
      const int s_dim = heads_second ? 2 : 1;

      StridedPreprocessParamsHost pp{};
      pp.B = static_cast<uint32_t>(B);
      pp.H = static_cast<uint32_t>(H);
      pp.Lq = static_cast<uint32_t>(Lq);
      pp.D = static_cast<uint32_t>(D);
      pp.o_strides[0] = static_cast<uint64_t>(o.stride(0));
      pp.o_strides[1] = static_cast<uint64_t>(o.stride(h_dim));
      pp.o_strides[2] = static_cast<uint64_t>(o.stride(s_dim));
      pp.do_strides[0] = static_cast<uint64_t>(go.stride(0));
      pp.do_strides[1] = static_cast<uint64_t>(go.stride(h_dim));
      pp.do_strides[2] = static_cast<uint64_t>(go.stride(s_dim));
      pp.lse_strides[0] = static_cast<uint64_t>(d_vec.stride(0));
      pp.lse_strides[1] = static_cast<uint64_t>(d_vec.stride(1));
      pp.lse_strides[2] = static_cast<uint64_t>(d_vec.stride(2));

      FlashNaxParamsHost np{};
      np.B = static_cast<uint32_t>(B);
      np.H = static_cast<uint32_t>(H);
      np.H_kv = static_cast<uint32_t>(H_kv);
      np.Lq = static_cast<uint32_t>(Lq);
      np.Lk = static_cast<uint32_t>(Lk);
      np.D = static_cast<uint32_t>(D);
      np.win_left = static_cast<int32_t>(win_left);
      np.win_right = static_cast<int32_t>(win_right);
      np.scale = static_cast<float>(scale_factor);
      np.softcap = static_cast<float>(softcap_val);
      np.causal_top_left = causal_top_left ? 1u : 0u;
      np.q_strides[0] = static_cast<uint64_t>(q.stride(0));
      np.q_strides[1] = static_cast<uint64_t>(q.stride(h_dim));
      np.q_strides[2] = static_cast<uint64_t>(q.stride(s_dim));
      np.k_strides[0] = static_cast<uint64_t>(k.stride(0));
      np.k_strides[1] = static_cast<uint64_t>(k.stride(h_dim));
      np.k_strides[2] = static_cast<uint64_t>(k.stride(s_dim));
      np.v_strides[0] = static_cast<uint64_t>(v.stride(0));
      np.v_strides[1] = static_cast<uint64_t>(v.stride(h_dim));
      np.v_strides[2] = static_cast<uint64_t>(v.stride(s_dim));
      np.do_strides[0] = static_cast<uint64_t>(go.stride(0));
      np.do_strides[1] = static_cast<uint64_t>(go.stride(h_dim));
      np.do_strides[2] = static_cast<uint64_t>(go.stride(s_dim));
      np.dq_strides[0] = static_cast<uint64_t>(dq.stride(0));
      np.dq_strides[1] = static_cast<uint64_t>(dq.stride(h_dim));
      np.dq_strides[2] = static_cast<uint64_t>(dq.stride(s_dim));
      np.dk_strides[0] = static_cast<uint64_t>(dk.stride(0));
      np.dk_strides[1] = static_cast<uint64_t>(dk.stride(h_dim));
      np.dk_strides[2] = static_cast<uint64_t>(dk.stride(s_dim));
      np.dv_strides[0] = static_cast<uint64_t>(dv.stride(0));
      np.dv_strides[1] = static_cast<uint64_t>(dv.stride(h_dim));
      np.dv_strides[2] = static_cast<uint64_t>(dv.stride(s_dim));
      np.lse_strides[0] = static_cast<uint64_t>(lse.stride(0));
      np.lse_strides[1] = static_cast<uint64_t>(lse.stride(1));
      np.lse_strides[2] = static_cast<uint64_t>(lse.stride(2));

      const std::string suffix = scalarToMetalTypeString(dt_in);
      const uint32_t dt_code = attn_dtype_code(dt_in);
      const uint32_t dtag = nax_dim_tag(D);
      id<MTLComputePipelineState> pre_pso = getCachedAttnPSO(
          (20u << 24) | dt_code,
          [&]() { return "flash_bwd_preprocess_strided_" + suffix; });
      id<MTLComputePipelineState> dq_pso = getCachedAttnPSO(
          (18u << 24) | (dt_code << 4) | dtag, [&]() {
            return "flash_bwd_dq_nax_" + suffix + "_d" + std::to_string(D);
          });
      const bool use_dkv_dsplit = (D == 128) && (softcap_val == 0.0);
      id<MTLComputePipelineState> dkv_pso = use_dkv_dsplit
          ? getCachedAttnPSO((26u << 24) | dt_code, [&]() {
              return "flash_bwd_dkv_nax_dsplit_" + suffix + "_d128";
            })
          : getCachedAttnPSO((19u << 24) | (dt_code << 4) | dtag, [&]() {
              return "flash_bwd_dkv_nax_" + suffix + "_d" + std::to_string(D);
            });

      id<MTLBuffer> q_buf = qv.buf;
      id<MTLBuffer> k_buf = kv.buf;
      id<MTLBuffer> v_buf = vv.buf;
      id<MTLBuffer> o_buf = ov.buf;
      id<MTLBuffer> do_buf = gov.buf;
      const NSUInteger q_off = qv.byte_offset;
      const NSUInteger k_off = kv.byte_offset;
      const NSUInteger v_off = vv.byte_offset;
      const NSUInteger o_off = ov.byte_offset;
      const NSUInteger do_off = gov.byte_offset;
      id<MTLBuffer> lse_buf = mtlBufferOf(lse);
      id<MTLBuffer> dvec_buf = mtlBufferOf(d_vec);
      id<MTLBuffer> dq_buf = mtlBufferOf(dq);
      id<MTLBuffer> dk_buf = mtlBufferOf(dk);
      id<MTLBuffer> dv_buf = mtlBufferOf(dv);

      const NSUInteger n_pre = static_cast<NSUInteger>((Lq + 3) / 4);
      const NSUInteger n_qb = static_cast<NSUInteger>((Lq + 63) / 64);
      const NSUInteger n_kb = static_cast<NSUInteger>(
          use_dkv_dsplit ? ((Lk + 31) / 32) : ((Lk + 63) / 64));

      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
          [encoder setComputePipelineState:pre_pso];
          [encoder setBuffer:o_buf offset:o_off atIndex:0];
          [encoder setBuffer:do_buf offset:do_off atIndex:1];
          [encoder setBuffer:dvec_buf offset:0 atIndex:2];
          [encoder setBytes:&pp length:sizeof(pp) atIndex:3];
          [encoder dispatchThreadgroups:MTLSizeMake(n_pre,
                                                    static_cast<NSUInteger>(H),
                                                    static_cast<NSUInteger>(B))
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          [encoder setComputePipelineState:dq_pso];
          [encoder setBuffer:q_buf offset:q_off atIndex:0];
          [encoder setBuffer:k_buf offset:k_off atIndex:1];
          [encoder setBuffer:v_buf offset:v_off atIndex:2];
          [encoder setBuffer:do_buf offset:do_off atIndex:3];
          [encoder setBuffer:lse_buf offset:0 atIndex:4];
          [encoder setBuffer:dvec_buf offset:0 atIndex:5];
          [encoder setBuffer:dq_buf offset:0 atIndex:6];
          [encoder setBytes:&np length:sizeof(np) atIndex:7];
          [encoder dispatchThreadgroups:MTLSizeMake(n_qb,
                                                    static_cast<NSUInteger>(H),
                                                    static_cast<NSUInteger>(B))
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          [encoder setComputePipelineState:dkv_pso];
          [encoder setBuffer:q_buf offset:q_off atIndex:0];
          [encoder setBuffer:k_buf offset:k_off atIndex:1];
          [encoder setBuffer:v_buf offset:v_off atIndex:2];
          [encoder setBuffer:do_buf offset:do_off atIndex:3];
          [encoder setBuffer:lse_buf offset:0 atIndex:4];
          [encoder setBuffer:dvec_buf offset:0 atIndex:5];
          [encoder setBuffer:dk_buf offset:0 atIndex:6];
          [encoder setBuffer:dv_buf offset:0 atIndex:7];
          [encoder setBytes:&np length:sizeof(np) atIndex:8];
          [encoder dispatchThreadgroups:MTLSizeMake(n_kb,
                                                    static_cast<NSUInteger>(H_kv),
                                                    static_cast<NSUInteger>(B))
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      });
      return {dq, dk, dv};
    }
  }

  Tensor q = materializeForGraph(q_in);
  Tensor k = materializeForGraph(k_in);
  Tensor v = materializeForGraph(v_in);
  Tensor o = materializeForGraph(out_in);
  Tensor dout = materializeForGraph(grad_out_in);
  Tensor lse_f32 =
      (lse_in.dtype() == DType::Float32) ? lse_in : lse_in.to(DType::Float32);
  if (!is_packed && lse_f32.dim() == 4 && lse_f32.size(3) == 1) {
    lse_f32 = ops::squeeze(lse_f32, 3);
  }
  Tensor lse = materializeForGraph(lse_f32);

  const DType dt = q.dtype();
  int64_t B = 0, H = 0, H_kv = 0, Lq = 0, Lk = 0, D = 0;
  if (is_packed) {
    B = cu_seq_q_in->size(0) - 1;
    Lq = q.size(0);
    H = q.size(1);
    D = q.size(2);
    Lk = k.size(0);
    H_kv = k.size(1);
  } else {
    B = q.size(0);
    H = heads_second ? q.size(1) : q.size(2);
    Lq = heads_second ? q.size(2) : q.size(1);
    D = q.size(3);
    H_kv = heads_second ? k.size(1) : k.size(2);
    Lk = heads_second ? k.size(2) : k.size(1);
  }

  if (D > 256) {
    TP_THROW(RuntimeError,
             "MPS native flash attention backward supports head_dim <= 256, got ",
             D);
  }

  Tensor dq = Tensor::empty(static_cast<std::vector<int64_t>>(q.shape()), dt,
                            q.device());
  Tensor dk = Tensor::empty(static_cast<std::vector<int64_t>>(k.shape()), dt,
                            k.device());
  Tensor dv = Tensor::empty(static_cast<std::vector<int64_t>>(v.shape()), dt,
                            v.device());
  if (dq.numel() == 0 || dk.numel() == 0) {
    if (dq.numel() > 0) dq.zero_();
    if (dk.numel() > 0) dk.zero_();
    if (dv.numel() > 0) dv.zero_();
    return {dq, dk, dv};
  }

  Tensor d_vec = Tensor::empty(
      is_packed ? std::vector<int64_t>{H, Lq}
                : std::vector<int64_t>{B, H, Lq},
      DType::Float32, q.device());

  Tensor mask_c;
  uint32_t mask_mode = 0;
  uint64_t mask_strides[4] = {0, 0, 0, 0};
  if (!is_packed) {
    prepare_attn_mask_4d(attn_mask, B, H, Lq, Lk, mask_c, mask_mode,
                         mask_strides);
  }

  Tensor cu_q_c, cu_k_c;
  if (is_packed) {
    cu_q_c = (cu_seq_q_in->dtype() == DType::Int32)
        ? materializeForGraph(*cu_seq_q_in)
        : materializeForGraph(cu_seq_q_in->to(DType::Int32));
    const Tensor& ck_ref =
        (cu_seq_k_in.has_value() && cu_seq_k_in->defined()) ? *cu_seq_k_in
                                                            : *cu_seq_q_in;
    cu_k_c = (ck_ref.dtype() == DType::Int32)
        ? materializeForGraph(ck_ref)
        : materializeForGraph(ck_ref.to(DType::Int32));
  }

  FlashDenseAttnParamsHost p{};
  p.B = static_cast<uint32_t>(B);
  p.H = static_cast<uint32_t>(H);
  p.H_kv = static_cast<uint32_t>(H_kv);
  p.Lq = static_cast<uint32_t>(Lq);
  p.Lk = static_cast<uint32_t>(Lk);
  p.D = static_cast<uint32_t>(D);
  p.win_left = static_cast<int32_t>(win_left);
  p.win_right = static_cast<int32_t>(win_right);
  p.scale = static_cast<float>(scale_factor);
  p.softcap = static_cast<float>(softcap_val);
  p.mask_mode = mask_mode;
  p.causal_top_left = causal_top_left ? 1u : 0u;
  p.is_packed = is_packed ? 1u : 0u;

  if (is_packed) {
    p.q_strides[0] = 0;
    p.q_strides[1] = static_cast<uint64_t>(q.stride(1));
    p.q_strides[2] = static_cast<uint64_t>(q.stride(0));
    p.k_strides[0] = 0;
    p.k_strides[1] = static_cast<uint64_t>(k.stride(1));
    p.k_strides[2] = static_cast<uint64_t>(k.stride(0));
    p.v_strides[0] = 0;
    p.v_strides[1] = static_cast<uint64_t>(v.stride(1));
    p.v_strides[2] = static_cast<uint64_t>(v.stride(0));
    p.o_strides[0] = 0;
    p.o_strides[1] = static_cast<uint64_t>(o.stride(1));
    p.o_strides[2] = static_cast<uint64_t>(o.stride(0));
    // Packed LSE layout is [H, total_q].
    p.lse_strides[0] = 0;
    p.lse_strides[1] = static_cast<uint64_t>(lse.stride(0));
    p.lse_strides[2] = static_cast<uint64_t>(lse.stride(1));
  } else {
    const int h_dim = heads_second ? 1 : 2;
    const int s_dim = heads_second ? 2 : 1;
    p.q_strides[0] = static_cast<uint64_t>(q.stride(0));
    p.q_strides[1] = static_cast<uint64_t>(q.stride(h_dim));
    p.q_strides[2] = static_cast<uint64_t>(q.stride(s_dim));
    p.k_strides[0] = static_cast<uint64_t>(k.stride(0));
    p.k_strides[1] = static_cast<uint64_t>(k.stride(h_dim));
    p.k_strides[2] = static_cast<uint64_t>(k.stride(s_dim));
    p.v_strides[0] = static_cast<uint64_t>(v.stride(0));
    p.v_strides[1] = static_cast<uint64_t>(v.stride(h_dim));
    p.v_strides[2] = static_cast<uint64_t>(v.stride(s_dim));
    p.o_strides[0] = static_cast<uint64_t>(o.stride(0));
    p.o_strides[1] = static_cast<uint64_t>(o.stride(h_dim));
    p.o_strides[2] = static_cast<uint64_t>(o.stride(s_dim));
    p.lse_strides[0] = static_cast<uint64_t>(lse.stride(0));
    p.lse_strides[1] = static_cast<uint64_t>(lse.stride(1));
    p.lse_strides[2] = static_cast<uint64_t>(lse.stride(2));
  }
  for (int i = 0; i < 4; ++i) p.mask_strides[i] = mask_strides[i];

  const bool use_tiled_bwd =
      !is_packed && (mask_mode == 0u) &&
      (dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16) &&
      (D == 32 || D == 64 || D == 128);

  const std::string suffix = scalarToMetalTypeString(dt);
  const uint32_t dt_code = attn_dtype_code(dt);
  const uint32_t dim_tag = (D == 32) ? 0u : ((D == 64) ? 1u : 2u);
  const bool dkv_small_tile = (dt == DType::Float32 && D == 128);
  const int64_t dkv_bk = dkv_small_tile ? 16 : 32;
  const NSUInteger dkv_tgp = dkv_small_tile ? 64 : 128;
  id<MTLComputePipelineState> pre_pso = getCachedAttnPSO(
      (6u << 24) | dt_code,
      [&]() { return "flash_bwd_preprocess_" + suffix; });
  id<MTLComputePipelineState> dq_pso = use_tiled_bwd
      ? getCachedAttnPSO(
            (7u << 24) | (dt_code << 2) | dim_tag,
            [&]() {
              return "flash_bwd_dq_tiled_" + suffix + "_d" + std::to_string(D);
            })
      : getCachedAttnPSO(
            (8u << 24) | dt_code, [&]() { return "flash_bwd_dq_" + suffix; });
  id<MTLComputePipelineState> dkv_pso = use_tiled_bwd
      ? getCachedAttnPSO(
            (9u << 24) | (dt_code << 2) | dim_tag,
            [&]() {
              return "flash_bwd_dkv_tiled_" + suffix + "_d" + std::to_string(D);
            })
      : getCachedAttnPSO(
            (10u << 24) | dt_code, [&]() { return "flash_bwd_dkv_" + suffix; });

  id<MTLBuffer> q_buf = mtlBufferOf(q);
  id<MTLBuffer> k_buf = mtlBufferOf(k);
  id<MTLBuffer> v_buf = mtlBufferOf(v);
  id<MTLBuffer> o_buf = mtlBufferOf(o);
  id<MTLBuffer> do_buf = mtlBufferOf(dout);
  id<MTLBuffer> lse_buf = mtlBufferOf(lse);
  id<MTLBuffer> dvec_buf = mtlBufferOf(d_vec);
  id<MTLBuffer> m_buf = (!is_packed && mask_mode != 0) ? mtlBufferOf(mask_c) : nil;
  id<MTLBuffer> cuq_buf = is_packed ? mtlBufferOf(cu_q_c) : nil;
  id<MTLBuffer> cuk_buf = is_packed ? mtlBufferOf(cu_k_c) : nil;
  id<MTLBuffer> dq_buf = mtlBufferOf(dq);
  id<MTLBuffer> dk_buf = mtlBufferOf(dk);
  id<MTLBuffer> dv_buf = mtlBufferOf(dv);

  const NSUInteger grid_b = is_packed ? 1 : static_cast<NSUInteger>(B);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      // Pass 1: D_vec = sum(dO * O)
      [encoder setComputePipelineState:pre_pso];
      [encoder setBuffer:o_buf offset:0 atIndex:0];
      [encoder setBuffer:do_buf offset:0 atIndex:1];
      [encoder setBuffer:dvec_buf offset:0 atIndex:2];
      [encoder setBytes:&p length:sizeof(p) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(Lq),
                                                static_cast<NSUInteger>(H),
                                                grid_b)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      if (use_tiled_bwd) {
        // Pass 2: Tiled simdgroup_matrix dQ (BQ=32, BK=32, 128 threads)
        const NSUInteger n_qb = static_cast<NSUInteger>((Lq + 31) / 32);
        [encoder setComputePipelineState:dq_pso];
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:k_buf offset:0 atIndex:1];
        [encoder setBuffer:v_buf offset:0 atIndex:2];
        [encoder setBuffer:do_buf offset:0 atIndex:3];
        [encoder setBuffer:lse_buf offset:0 atIndex:4];
        [encoder setBuffer:dvec_buf offset:0 atIndex:5];
        [encoder setBuffer:dq_buf offset:0 atIndex:6];
        [encoder setBytes:&p length:sizeof(p) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(n_qb,
                                                  static_cast<NSUInteger>(H),
                                                  grid_b)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Pass 3: Tiled simdgroup_matrix dK, dV (BK=32/16, 128/64 threads)
        const NSUInteger n_kb =
            static_cast<NSUInteger>((Lk + dkv_bk - 1) / dkv_bk);
        [encoder setComputePipelineState:dkv_pso];
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:k_buf offset:0 atIndex:1];
        [encoder setBuffer:v_buf offset:0 atIndex:2];
        [encoder setBuffer:do_buf offset:0 atIndex:3];
        [encoder setBuffer:lse_buf offset:0 atIndex:4];
        [encoder setBuffer:dvec_buf offset:0 atIndex:5];
        [encoder setBuffer:dk_buf offset:0 atIndex:6];
        [encoder setBuffer:dv_buf offset:0 atIndex:7];
        [encoder setBytes:&p length:sizeof(p) atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake(n_kb,
                                                  static_cast<NSUInteger>(H_kv),
                                                  grid_b)
                threadsPerThreadgroup:MTLSizeMake(dkv_tgp, 1, 1)];
      } else {
        // Pass 2: General dQ (varlen / masked / FP32 / arbitrary head_dim)
        [encoder setComputePipelineState:dq_pso];
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:k_buf offset:0 atIndex:1];
        [encoder setBuffer:v_buf offset:0 atIndex:2];
        [encoder setBuffer:do_buf offset:0 atIndex:3];
        [encoder setBuffer:lse_buf offset:0 atIndex:4];
        [encoder setBuffer:dvec_buf offset:0 atIndex:5];
        [encoder setBuffer:m_buf offset:0 atIndex:6];
        [encoder setBuffer:cuq_buf offset:0 atIndex:7];
        [encoder setBuffer:cuk_buf offset:0 atIndex:8];
        [encoder setBuffer:dq_buf offset:0 atIndex:9];
        [encoder setBytes:&p length:sizeof(p) atIndex:10];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(Lq),
                                                  static_cast<NSUInteger>(H),
                                                  grid_b)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Pass 3: General dK, dV (zero atomics, fused GQA reduction)
        [encoder setComputePipelineState:dkv_pso];
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:k_buf offset:0 atIndex:1];
        [encoder setBuffer:v_buf offset:0 atIndex:2];
        [encoder setBuffer:do_buf offset:0 atIndex:3];
        [encoder setBuffer:lse_buf offset:0 atIndex:4];
        [encoder setBuffer:dvec_buf offset:0 atIndex:5];
        [encoder setBuffer:m_buf offset:0 atIndex:6];
        [encoder setBuffer:cuq_buf offset:0 atIndex:7];
        [encoder setBuffer:cuk_buf offset:0 atIndex:8];
        [encoder setBuffer:dk_buf offset:0 atIndex:9];
        [encoder setBuffer:dv_buf offset:0 atIndex:10];
        [encoder setBytes:&p length:sizeof(p) atIndex:11];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(Lk),
                                                  static_cast<NSUInteger>(H_kv),
                                                  grid_b)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }
  });

  return {dq, dk, dv};
}

// ---------------------------------------------------------------------------
// Native Metal PagedAttention forward (1-pass + 2-pass Split-KV Decode)
// ---------------------------------------------------------------------------
std::pair<Tensor, Tensor> paged_attention_fwd_impl(
    const Tensor& q_in,
    const Tensor& k_cache_in,
    const Tensor& v_cache_in,
    const std::optional<Tensor>& cu_seq_q_in,
    uint32_t uniform_q_len,
    const Tensor& block_table_in,
    const Tensor& seqused_k_in,
    int64_t max_k,
    int64_t win_left,
    int64_t win_right,
    double scale_factor,
    double softcap_val,
    std::optional<int64_t> num_splits_opt) {
  Tensor q = materializeForGraph(q_in);
  Tensor kc = materializeForGraph(k_cache_in);
  Tensor vc = materializeForGraph(v_cache_in);
  Tensor cu_q;
  if (uniform_q_len == 0u && cu_seq_q_in.has_value() && cu_seq_q_in->defined()) {
    cu_q = (cu_seq_q_in->dtype() == DType::Int32)
        ? materializeForGraph(*cu_seq_q_in)
        : materializeForGraph(cu_seq_q_in->to(DType::Int32));
  }
  Tensor bt = (block_table_in.dtype() == DType::Int32)
      ? materializeForGraph(block_table_in)
      : materializeForGraph(block_table_in.to(DType::Int32));
  Tensor seqk = (seqused_k_in.dtype() == DType::Int32)
      ? materializeForGraph(seqused_k_in)
      : materializeForGraph(seqused_k_in.to(DType::Int32));

  const DType dt = q.dtype();
  const int64_t total_q = q.size(0);
  const int64_t H = q.size(1);
  const int64_t D = q.size(2);
  const int64_t block_size = kc.size(1);
  const int64_t H_kv = kc.size(2);
  const int64_t Dv = vc.size(3);
  const int64_t B = bt.size(0);
  const int64_t max_blocks = bt.size(1);

  if (D > 256 || Dv > 256) {
    TP_THROW(RuntimeError,
             "MPS paged_attention supports head_dim <= 256, got D=", D,
             " Dv=", Dv);
  }
  if (H % H_kv != 0) {
    TP_THROW(RuntimeError,
             "MPS paged_attention requires H % H_kv == 0");
  }

  Tensor out = Tensor::empty({total_q, H, Dv}, dt, q.device());
  Tensor lse = Tensor::empty({H, total_q}, DType::Float32, q.device());
  if (total_q == 0 || out.numel() == 0) {
    return {out, lse};
  }

  const bool can_wide_1pass =
      is_supported_attn_dtype(dt) && (D == Dv) &&
      (D == 32 || D == 64 || D == 96 || D == 128) &&
      (block_size > 0) &&
      (!num_splits_opt.has_value() || *num_splits_opt <= 1) &&
      (max_k <= 4096);

  // Choose Split-KV count for long-context paged decode beyond 1-pass wide range.
  uint32_t num_splits = 1u;
  if (!can_wide_1pass) {
    if (num_splits_opt.has_value() && *num_splits_opt > 1) {
      num_splits = static_cast<uint32_t>(std::min<int64_t>(*num_splits_opt, 32));
    } else if (max_k >= 512 && total_q * H <= 256) {
      num_splits = static_cast<uint32_t>(
          std::min<int64_t>(32, std::max<int64_t>(4, max_k / 128)));
    }
  }

  PagedAttnParamsHost p{};
  p.B = static_cast<uint32_t>(B);
  p.H = static_cast<uint32_t>(H);
  p.H_kv = static_cast<uint32_t>(H_kv);
  p.D = static_cast<uint32_t>(D);
  p.Dv = static_cast<uint32_t>(Dv);
  p.block_size = static_cast<uint32_t>(block_size);
  p.max_blocks = static_cast<uint32_t>(max_blocks);
  p.total_q = static_cast<uint32_t>(total_q);
  p.win_left = static_cast<int32_t>(win_left);
  p.win_right = static_cast<int32_t>(win_right);
  p.scale = static_cast<float>(scale_factor);
  p.softcap = static_cast<float>(softcap_val);
  p.num_splits = num_splits;
  p.uniform_q_len = uniform_q_len;

  const std::string suffix = scalarToMetalTypeString(dt);
  const uint32_t dt_code = attn_dtype_code(dt);
  id<MTLBuffer> q_buf = mtlBufferOf(q);
  id<MTLBuffer> kc_buf = mtlBufferOf(kc);
  id<MTLBuffer> vc_buf = mtlBufferOf(vc);
  id<MTLBuffer> bt_buf = mtlBufferOf(bt);
  id<MTLBuffer> seqk_buf = mtlBufferOf(seqk);
  id<MTLBuffer> cuq_buf = cu_q.defined() ? mtlBufferOf(cu_q) : seqk_buf;
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> lse_buf = mtlBufferOf(lse);

  MPSStream* stream = getCurrentMPSStream();
  if (can_wide_1pass) {
    const uint32_t dim_code = nax_dim_tag(D);
    const bool want_bn32 = (max_k >= 256) && (total_q * H <= 48);
    uint32_t bn = want_bn32 ? 32u : 16u;
    const uint32_t wide_key =
        (24u << 24) | (dt_code << 8) | (dim_code << 4) | (want_bn32 ? 1u : 0u);
    id<MTLComputePipelineState> widePSO = getCachedAttnPSO(wide_key, [&]() {
      return "paged_attention_1pass_wide_" + suffix + "_d" +
             std::to_string(D) + "_bn" + std::to_string(bn);
    });
    if (bn == 32u && [widePSO maxTotalThreadsPerThreadgroup] < 1024) {
      bn = 16u;
      const uint32_t wide16_key =
          (24u << 24) | (dt_code << 8) | (dim_code << 4);
      widePSO = getCachedAttnPSO(wide16_key, [&]() {
        return "paged_attention_1pass_wide_" + suffix + "_d" +
               std::to_string(D) + "_bn16";
      });
    }
    const NSUInteger tgp_w = static_cast<NSUInteger>(bn * 32u);
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
        [encoder setComputePipelineState:widePSO];
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:kc_buf offset:0 atIndex:1];
        [encoder setBuffer:vc_buf offset:0 atIndex:2];
        [encoder setBuffer:bt_buf offset:0 atIndex:3];
        [encoder setBuffer:seqk_buf offset:0 atIndex:4];
        [encoder setBuffer:cuq_buf offset:0 atIndex:5];
        [encoder setBuffer:out_buf offset:0 atIndex:6];
        [encoder setBuffer:lse_buf offset:0 atIndex:7];
        [encoder setBytes:&p length:sizeof(p) atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total_q),
                                                  static_cast<NSUInteger>(H), 1)
                threadsPerThreadgroup:MTLSizeMake(tgp_w, 1, 1)];
      }
    });
    return {out, lse};
  }

  if (num_splits <= 1u) {
    id<MTLComputePipelineState> pso = getCachedAttnPSO(
        (25u << 24) | (0u << 8) | dt_code,
        [&]() { return "paged_attention_1pass_" + suffix; });
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:kc_buf offset:0 atIndex:1];
        [encoder setBuffer:vc_buf offset:0 atIndex:2];
        [encoder setBuffer:bt_buf offset:0 atIndex:3];
        [encoder setBuffer:seqk_buf offset:0 atIndex:4];
        [encoder setBuffer:cuq_buf offset:0 atIndex:5];
        [encoder setBuffer:out_buf offset:0 atIndex:6];
        [encoder setBuffer:lse_buf offset:0 atIndex:7];
        [encoder setBytes:&p length:sizeof(p) atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total_q),
                                                  static_cast<NSUInteger>(H), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    });
  } else {
    Tensor o_part = Tensor::empty(
        {total_q, H, static_cast<int64_t>(num_splits), Dv},
        DType::Float32, q.device());
    Tensor m_part = Tensor::empty(
        {total_q, H, static_cast<int64_t>(num_splits)},
        DType::Float32, q.device());
    Tensor l_part = Tensor::empty(
        {total_q, H, static_cast<int64_t>(num_splits)},
        DType::Float32, q.device());
    id<MTLBuffer> op_buf = mtlBufferOf(o_part);
    id<MTLBuffer> mp_buf = mtlBufferOf(m_part);
    id<MTLBuffer> lp_buf = mtlBufferOf(l_part);

    id<MTLComputePipelineState> pso1 = getCachedAttnPSO(
        (25u << 24) | (1u << 8) | dt_code,
        [&]() { return "paged_attention_split_1_" + suffix; });
    id<MTLComputePipelineState> pso2 = getCachedAttnPSO(
        (25u << 24) | (2u << 8) | dt_code,
        [&]() { return "paged_attention_split_2_" + suffix; });
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso1];
        [encoder setBuffer:q_buf offset:0 atIndex:0];
        [encoder setBuffer:kc_buf offset:0 atIndex:1];
        [encoder setBuffer:vc_buf offset:0 atIndex:2];
        [encoder setBuffer:bt_buf offset:0 atIndex:3];
        [encoder setBuffer:seqk_buf offset:0 atIndex:4];
        [encoder setBuffer:cuq_buf offset:0 atIndex:5];
        [encoder setBuffer:op_buf offset:0 atIndex:6];
        [encoder setBuffer:mp_buf offset:0 atIndex:7];
        [encoder setBuffer:lp_buf offset:0 atIndex:8];
        [encoder setBytes:&p length:sizeof(p) atIndex:9];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total_q),
                                                  static_cast<NSUInteger>(H),
                                                  static_cast<NSUInteger>(num_splits))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [encoder setComputePipelineState:pso2];
        [encoder setBuffer:op_buf offset:0 atIndex:0];
        [encoder setBuffer:mp_buf offset:0 atIndex:1];
        [encoder setBuffer:lp_buf offset:0 atIndex:2];
        [encoder setBuffer:out_buf offset:0 atIndex:3];
        [encoder setBuffer:lse_buf offset:0 atIndex:4];
        [encoder setBytes:&p length:sizeof(p) atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total_q),
                                                  static_cast<NSUInteger>(H), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    });
  }
  return {out, lse};
}

// ---------------------------------------------------------------------------
// Native Metal Varlen FlashAttention Forward (packed [total_q, H, D])
// ---------------------------------------------------------------------------
std::pair<Tensor, Tensor> varlen_flash_attn_fwd_impl(
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    const Tensor& cu_seq_q_in,
    const std::optional<Tensor>& cu_seq_k_in,
    const std::optional<Tensor>& seqused_k_in,
    int64_t win_left,
    int64_t win_right,
    bool causal_top_left,
    double scale_factor,
    double softcap_val) {
  Tensor q = materializeForGraph(q_in);
  Tensor k = materializeForGraph(k_in);
  Tensor v = materializeForGraph(v_in);
  Tensor cu_q = (cu_seq_q_in.dtype() == DType::Int32)
      ? materializeForGraph(cu_seq_q_in)
      : materializeForGraph(cu_seq_q_in.to(DType::Int32));
  const Tensor& ck_ref =
      (cu_seq_k_in.has_value() && cu_seq_k_in->defined()) ? *cu_seq_k_in
                                                          : cu_seq_q_in;
  Tensor cu_k = (ck_ref.dtype() == DType::Int32)
      ? materializeForGraph(ck_ref)
      : materializeForGraph(ck_ref.to(DType::Int32));

  const bool has_seqused = seqused_k_in.has_value() && seqused_k_in->defined();
  Tensor seqk;
  if (has_seqused) {
    seqk = (seqused_k_in->dtype() == DType::Int32)
        ? materializeForGraph(*seqused_k_in)
        : materializeForGraph(seqused_k_in->to(DType::Int32));
  }

  const DType dt = q.dtype();
  const int64_t B = cu_q.size(0) - 1;
  const int64_t total_q = q.size(0);
  const int64_t H = q.size(1);
  const int64_t D = q.size(2);
  const int64_t total_k = k.size(0);
  const int64_t H_kv = k.size(1);
  const int64_t Dv = v.size(2);

  if (D > 256 || Dv > 256) {
    TP_THROW(RuntimeError,
             "MPS varlen_flash_attn supports head_dim <= 256, got D=", D,
             " Dv=", Dv);
  }
  if (H % H_kv != 0) {
    TP_THROW(RuntimeError, "MPS varlen_flash_attn requires H % H_kv == 0");
  }

  Tensor out = Tensor::empty({total_q, H, Dv}, dt, q.device());
  Tensor lse = Tensor::empty({H, total_q}, DType::Float32, q.device());
  if (total_q == 0 || out.numel() == 0) {
    return {out, lse};
  }

  VarlenAttnParamsHost p{};
  p.B = static_cast<uint32_t>(B);
  p.H = static_cast<uint32_t>(H);
  p.H_kv = static_cast<uint32_t>(H_kv);
  p.D = static_cast<uint32_t>(D);
  p.Dv = static_cast<uint32_t>(Dv);
  p.total_q = static_cast<uint32_t>(total_q);
  p.total_k = static_cast<uint32_t>(total_k);
  p.has_seqused_k = has_seqused ? 1u : 0u;
  p.win_left = static_cast<int32_t>(win_left);
  p.win_right = static_cast<int32_t>(win_right);
  p.scale = static_cast<float>(scale_factor);
  p.softcap = static_cast<float>(softcap_val);
  p.causal_top_left = causal_top_left ? 1u : 0u;

  const std::string kname =
      "varlen_flash_attn_fwd_" + scalarToMetalTypeString(dt);
  id<MTLBuffer> q_buf = mtlBufferOf(q);
  id<MTLBuffer> k_buf = mtlBufferOf(k);
  id<MTLBuffer> v_buf = mtlBufferOf(v);
  id<MTLBuffer> cuq_buf = mtlBufferOf(cu_q);
  id<MTLBuffer> cuk_buf = mtlBufferOf(cu_k);
  id<MTLBuffer> seqk_buf = has_seqused ? mtlBufferOf(seqk) : nil;
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> lse_buf = mtlBufferOf(lse);

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      id<MTLComputePipelineState> pso =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              kname);
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:q_buf offset:0 atIndex:0];
      [encoder setBuffer:k_buf offset:0 atIndex:1];
      [encoder setBuffer:v_buf offset:0 atIndex:2];
      [encoder setBuffer:cuq_buf offset:0 atIndex:3];
      [encoder setBuffer:cuk_buf offset:0 atIndex:4];
      [encoder setBuffer:seqk_buf offset:0 atIndex:5];
      [encoder setBuffer:out_buf offset:0 atIndex:6];
      [encoder setBuffer:lse_buf offset:0 atIndex:7];
      [encoder setBytes:&p length:sizeof(p) atIndex:8];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total_q),
                                                static_cast<NSUInteger>(H), 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  return {out, lse};
}

// Composed pure-GPU math fallback (used ONLY when dropout_p > 0 or D > 256).
Tensor sdpa_math_dropout_fallback(
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    double scale_factor,
    double softcap_val,
    int64_t gqa_factor) {
  const int64_t H = q_in.size(1);
  const int64_t L = q_in.size(2);
  const int64_t S = k_in.size(2);
  const DType dt = q_in.dtype();
  Tensor k = (gqa_factor > 1) ? expand_kv_heads(k_in, H) : k_in;
  Tensor v = (gqa_factor > 1) ? expand_kv_heads(v_in, H) : v_in;

  Tensor scores = ops::matmul(q_in, k.transpose(-2, -1));
  scores = ops::mul(scores, Scalar(scale_factor));
  if (softcap_val > 0.0) {
    scores = ops::mul(ops::tanh(ops::div(scores, Scalar(softcap_val))),
                      Scalar(softcap_val));
  }
  if (is_causal) {
    Tensor row = ops::view(ops::arange(Scalar(L), DType::Int32, q_in.device()),
                           {L, 1});
    Tensor col = ops::view(ops::arange(Scalar(S), DType::Int32, q_in.device()),
                           {1, S});
    Tensor causal = ops::le(col, row);
    scores = ops::where(causal, scores,
                        Tensor::full({}, kNegInf, dt, q_in.device()));
  }
  if (attn_mask.has_value() && attn_mask->defined()) {
    const Tensor& am = *attn_mask;
    if (am.dtype() == DType::Bool) {
      scores = ops::where(am, scores,
                          Tensor::full({}, kNegInf, dt, q_in.device()));
    } else {
      Tensor cast = (am.dtype() == dt) ? am : am.to(dt);
      scores = ops::add(scores, cast);
    }
  }
  Tensor probs = ops::softmax(scores, -1, DType::Undefined);
  if (dropout_p > 0.0) {
    auto [dropped, mask] = ops::native_dropout(probs, dropout_p, true);
    (void)mask;
    probs = dropped;
  }
  return ops::matmul(probs, v);
}

struct DenseSoftmaxParamsHost {
  uint32_t Lq;
  uint32_t Lk;
  uint32_t ld_s;
  float scale;
  int32_t win_left;
  int32_t win_right;
  uint32_t causal_top_left;
  uint32_t total_rows;
};

struct AttnMPSMatMulKey {
  bool ta;
  bool tb;
  uint64_t m;
  uint64_t n;
  uint64_t k;
  bool operator==(const AttnMPSMatMulKey& o) const {
    return ta == o.ta && tb == o.tb && m == o.m && n == o.n && k == o.k;
  }
};

struct AttnMPSMatMulKeyHash {
  size_t operator()(const AttnMPSMatMulKey& x) const noexcept {
    size_t h = static_cast<size_t>(x.ta) | (static_cast<size_t>(x.tb) << 1);
    h ^= std::hash<uint64_t>{}(x.m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct AttnMPSMatMulCache {
  std::unordered_map<AttnMPSMatMulKey, MPSMatrixMultiplication*, AttnMPSMatMulKeyHash> map;
  ~AttnMPSMatMulCache() { clear(); }
  void clear() {
    for (auto& kv : map) {
      [kv.second release];
    }
    map.clear();
  }
  void maybe_evict() {
    if (map.size() > 248) {
      clear();
    }
  }
  MPSMatrixMultiplication* get(id<MTLDevice> dev, bool ta, bool tb,
                               uint64_t m, uint64_t n, uint64_t k) {
    AttnMPSMatMulKey key{ta, tb, m, n, k};
    auto it = map.find(key);
    if (it != map.end()) {
      return it->second;
    }
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
         initWithDevice:dev
          transposeLeft:ta ? YES : NO
         transposeRight:tb ? YES : NO
             resultRows:static_cast<NSUInteger>(m)
          resultColumns:static_cast<NSUInteger>(n)
        interiorColumns:static_cast<NSUInteger>(k)
                  alpha:1.0
                   beta:0.0];
    if (mm == nil) {
      return nil;
    }
    map.emplace(key, mm);
    return mm;
  }
};

struct AttnMPSMatDescKey {
  uint64_t rows;
  uint64_t cols;
  uint64_t ld;
  uint64_t batch;
  bool operator==(const AttnMPSMatDescKey& o) const {
    return rows == o.rows && cols == o.cols && ld == o.ld && batch == o.batch;
  }
};

struct AttnMPSMatDescKeyHash {
  size_t operator()(const AttnMPSMatDescKey& x) const noexcept {
    size_t h = std::hash<uint64_t>{}(x.rows);
    h ^= std::hash<uint64_t>{}(x.cols) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.ld) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.batch) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

// Bounded per-thread cache of immutable FP32 MPSMatrixDescriptor objects.
// Always call maybe_evict() ONCE before a multi-descriptor lookup batch inside
// an @autoreleasepool so cached pointers are never invalidated mid-batch.
struct AttnMPSMatDescCache {
  std::unordered_map<AttnMPSMatDescKey, MPSMatrixDescriptor*, AttnMPSMatDescKeyHash> map;
  ~AttnMPSMatDescCache() { clear(); }
  void clear() {
    for (auto& kv : map) {
      [kv.second release];
    }
    map.clear();
  }
  void maybe_evict() {
    if (map.size() > 500) {
      clear();
    }
  }
  MPSMatrixDescriptor* get(int64_t rows, int64_t cols, int64_t ld, int64_t batch) {
    AttnMPSMatDescKey key{
        static_cast<uint64_t>(rows), static_cast<uint64_t>(cols),
        static_cast<uint64_t>(ld), static_cast<uint64_t>(batch)};
    auto it = map.find(key);
    if (it != map.end()) {
      return it->second;
    }
    const NSUInteger rb = static_cast<NSUInteger>(ld) * 4u;
    const NSUInteger mb = static_cast<NSUInteger>(rows) * rb;
    MPSMatrixDescriptor* desc = (batch > 1)
        ? [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                                columns:static_cast<NSUInteger>(cols)
                                               matrices:static_cast<NSUInteger>(batch)
                                               rowBytes:rb
                                            matrixBytes:mb
                                               dataType:MPSDataTypeFloat32]
        : [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                                columns:static_cast<NSUInteger>(cols)
                                               rowBytes:rb
                                               dataType:MPSDataTypeFloat32];
    if (desc == nil) {
      return nil;
    }
    [desc retain];
    map.emplace(key, desc);
    return desc;
  }
};

struct PendingPackF32 {
  Tensor src_keep;
  id<MTLBuffer> src_buf = nil;
  NSUInteger src_off = 0;
  id<MTLBuffer> dst_buf = nil;
  PackBHSDParamsHost params{};
  bool needed = false;
};

// Prepares a contiguous FP32 [B, target_h, L, D] tensor for MPSMatrixMultiplication.
// When `t` is a 16B-aligned float4-packable 4D view (including GQA head
// expansion when t.size(1) < target_h), defers a single coalesced float4
// pack/expand into `pending` instead of calling generic copy_/repeat_interleave.
Tensor prepare_f32_bhsd_or_defer_pack(const Tensor& t, int64_t target_h,
                                      PendingPackF32& pending) {
  pending.needed = false;
  if (t.size(1) == target_h && t.is_contiguous() && t.storage_offset() == 0) {
    return t;
  }
  if (t.dim() == 4 && t.dtype() == DType::Float32 && t.stride(3) == 1 &&
      t.storage_offset() >= 0 && (t.size(3) & 3) == 0 &&
      t.stride(0) >= 0 && t.stride(1) >= 0 && t.stride(2) >= 0 &&
      (t.stride(0) & 3) == 0 && (t.stride(1) & 3) == 0 &&
      (t.stride(2) & 3) == 0 && t.size(1) > 0 && (target_h % t.size(1) == 0)) {
    void* raw_buf = getMTLBufferFromPointer(t.impl()->storage().data());
    const NSUInteger off = static_cast<NSUInteger>(t.storage_offset()) * 4u;
    if (raw_buf != nullptr && (off & 15u) == 0u) {
      Tensor dst = Tensor::empty(
          {t.size(0), target_h, t.size(2), t.size(3)}, DType::Float32,
          t.device());
      pending.src_keep = t;
      pending.src_buf = (__bridge id<MTLBuffer>)raw_buf;
      pending.src_off = off;
      pending.dst_buf = mtlBufferOf(dst);
      pending.params.B = static_cast<uint32_t>(t.size(0));
      pending.params.H = static_cast<uint32_t>(target_h);
      pending.params.H_kv = static_cast<uint32_t>(t.size(1));
      pending.params.L = static_cast<uint32_t>(t.size(2));
      pending.params.D = static_cast<uint32_t>(t.size(3));
      pending.params.pad0 = 0u;
      pending.params.s0 = static_cast<uint64_t>(t.stride(0));
      pending.params.s1 = static_cast<uint64_t>(t.stride(1));
      pending.params.s2 = static_cast<uint64_t>(t.stride(2));
      pending.needed = true;
      return dst;
    }
  }
  Tensor base = materializeForGraph(t);
  if (base.size(1) != target_h) {
    return materializeForGraph(expand_kv_heads(base, target_h));
  }
  return base;
}

// Fast FP32 dense SDPA forward fallback (for head dims unsupported by prefill
// shaders, Lk <= 512, Lq <= 512, no mask/softcap): 2 batched
// MPSMatrixMultiplication + 1 zero-barrier float4 in-place softmax.
std::optional<Tensor> try_sdpa_fp32_mps_fwd(
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    bool is_causal,
    double scale_factor,
    int64_t gqa_factor,
    bool unsqueezed) {
  const int64_t B = q_in.size(0);
  const int64_t H = q_in.size(1);
  const int64_t Lq = q_in.size(2);
  const int64_t D = q_in.size(3);
  const int64_t Lk = k_in.size(2);
  const int64_t BH = B * H;
  if (q_in.dtype() != DType::Float32 || B == 0 || H == 0 || Lq == 0 ||
      Lk == 0 || D == 0 || Lq > 512 || Lk > 512 ||
      BH * Lq * Lk > 16LL * 1024LL * 1024LL) {
    return std::nullopt;
  }
  MPSStream* stream = getCurrentMPSStream();
  if (stream->isCapturing()) {
    return std::nullopt;
  }

  Tensor q = materializeForGraph(q_in);
  Tensor k_base = materializeForGraph(k_in);
  Tensor v_base = materializeForGraph(v_in);
  Tensor k = (gqa_factor > 1) ? materializeForGraph(expand_kv_heads(k_base, H)) : k_base;
  Tensor v = (gqa_factor > 1) ? materializeForGraph(expand_kv_heads(v_base, H)) : v_base;

  const int64_t ld_s = (Lk + 15) & ~int64_t(15);
  Tensor scores = Tensor::empty({BH, Lq, ld_s}, DType::Float32, q.device());
  Tensor out = Tensor::empty({B, H, Lq, D}, DType::Float32, q.device());

  thread_local AttnMPSMatMulCache mm_cache;
  thread_local AttnMPSMatDescCache desc_cache;
  id<MTLDevice> dev = stream->device();
  MPSMatrixMultiplication* mm_qk = nil;
  MPSMatrixMultiplication* mm_pv = nil;
  MPSMatrixDescriptor* descQ = nil;
  MPSMatrixDescriptor* descK = nil;
  MPSMatrixDescriptor* descS = nil;
  @autoreleasepool {
    mm_cache.maybe_evict();
    mm_qk = mm_cache.get(
        dev, /*ta=*/false, /*tb=*/true, static_cast<uint64_t>(Lq),
        static_cast<uint64_t>(Lk), static_cast<uint64_t>(D));
    mm_pv = mm_cache.get(
        dev, /*ta=*/false, /*tb=*/false, static_cast<uint64_t>(Lq),
        static_cast<uint64_t>(D), static_cast<uint64_t>(Lk));
    if (mm_qk == nil || mm_pv == nil) {
      return std::nullopt;
    }
    desc_cache.maybe_evict();
    descQ = desc_cache.get(Lq, D, D, BH);
    descK = desc_cache.get(Lk, D, D, BH);
    descS = desc_cache.get(Lq, Lk, ld_s, BH);
    if (descQ == nil || descK == nil || descS == nil) {
      return std::nullopt;
    }
  }

  const bool sm_v2 = (Lk <= 256);
  id<MTLComputePipelineState> sm_pso = getCachedAttnPSO(
      (13u << 24) | (sm_v2 ? 1u : 0u), [&]() {
        return std::string(sm_v2 ? "sdpa_dense_softmax_inplace_float_v2"
                                 : "sdpa_dense_softmax_inplace_float");
      });

  DenseSoftmaxParamsHost sp{};
  sp.Lq = static_cast<uint32_t>(Lq);
  sp.Lk = static_cast<uint32_t>(Lk);
  sp.ld_s = static_cast<uint32_t>(ld_s);
  sp.scale = static_cast<float>(scale_factor);
  sp.win_left = -1;
  sp.win_right = is_causal ? 0 : -1;
  sp.causal_top_left = 1u;
  sp.total_rows = static_cast<uint32_t>(BH * Lq);
  const NSUInteger sm_tgs = static_cast<NSUInteger>((BH * Lq + 3) / 4);

  id<MTLBuffer> q_buf = mtlBufferOf(q);
  id<MTLBuffer> k_buf = mtlBufferOf(k);
  id<MTLBuffer> v_buf = mtlBufferOf(v);
  id<MTLBuffer> s_buf = mtlBufferOf(scores);
  id<MTLBuffer> o_buf = mtlBufferOf(out);

  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      MPSMatrix* matQ = [[[MPSMatrix alloc] initWithBuffer:q_buf offset:0 descriptor:descQ] autorelease];
      MPSMatrix* matK = [[[MPSMatrix alloc] initWithBuffer:k_buf offset:0 descriptor:descK] autorelease];
      MPSMatrix* matV = [[[MPSMatrix alloc] initWithBuffer:v_buf offset:0 descriptor:descK] autorelease];
      MPSMatrix* matS = [[[MPSMatrix alloc] initWithBuffer:s_buf offset:0 descriptor:descS] autorelease];
      MPSMatrix* matO = [[[MPSMatrix alloc] initWithBuffer:o_buf offset:0 descriptor:descQ] autorelease];

      stream->endKernelCoalescing();
      id<MTLCommandBuffer> cmdBuf = stream->commandBuffer();
      mm_qk.batchStart = 0;
      mm_qk.batchSize = static_cast<NSUInteger>(BH);
      [mm_qk encodeToCommandBuffer:cmdBuf
                        leftMatrix:matQ
                       rightMatrix:matK
                      resultMatrix:matS];

      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:sm_pso];
      [enc setBuffer:s_buf offset:0 atIndex:0];
      [enc setBytes:&sp length:sizeof(sp) atIndex:1];
      [enc dispatchThreadgroups:MTLSizeMake(sm_tgs, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      stream->endKernelCoalescing();
      cmdBuf = stream->commandBuffer();
      mm_pv.batchStart = 0;
      mm_pv.batchSize = static_cast<NSUInteger>(BH);
      [mm_pv encodeToCommandBuffer:cmdBuf
                        leftMatrix:matS
                       rightMatrix:matV
                      resultMatrix:matO];
    }
  });
  return unsqueezed ? ops::squeeze(out, 1) : out;
}

// Fast FP32 dense SDPA backward (Lk <= 1024, Lq <= 1024, no mask/softcap):
// 5 hardware-tuned batched MPSMatrixMultiplication + 2 zero-barrier float4
// in-place Metal softmax kernels + optional coalesced float4 input packing
// inside one serialized command sequence. Automatically chunks across BH to
// keep workspace <= 64 MiB per buffer for large B*H*Lq*Lk (e.g. 4x8x1024).
std::optional<std::tuple<Tensor, Tensor, Tensor>> try_sdpa_fp32_mps_bwd(
    const Tensor& go_in,
    const Tensor& q_in,
    const Tensor& k_in,
    const Tensor& v_in,
    bool is_causal,
    double scale_factor) {
  const int64_t B = q_in.size(0);
  const int64_t H = q_in.size(1);
  const int64_t Lq = q_in.size(2);
  const int64_t D = q_in.size(3);
  const int64_t H_kv = k_in.size(1);
  const int64_t Lk = k_in.size(2);
  const int64_t BH = B * H;
  if (q_in.dtype() != DType::Float32 || B == 0 || H == 0 || Lq == 0 ||
      Lk == 0 || D == 0 || Lq > 1024 || Lk > 1024) {
    return std::nullopt;
  }
  MPSStream* stream = getCurrentMPSStream();
  if (stream->isCapturing()) {
    return std::nullopt;
  }

  const int64_t gqa = H / H_kv;
  PendingPackF32 pack_q, pack_go, pack_k, pack_v;
  Tensor q = prepare_f32_bhsd_or_defer_pack(q_in, H, pack_q);
  Tensor go = prepare_f32_bhsd_or_defer_pack(go_in, H, pack_go);
  Tensor k = prepare_f32_bhsd_or_defer_pack(k_in, H, pack_k);
  Tensor v = prepare_f32_bhsd_or_defer_pack(v_in, H, pack_v);
  const bool any_pack =
      pack_q.needed || pack_go.needed || pack_k.needed || pack_v.needed;
  const bool fused_gqa_reduce = (gqa > 1) && ((D & 3) == 0);

  const int64_t ld_s = (Lk + 15) & ~int64_t(15);
  constexpr int64_t kMaxWorkspaceElems = 16LL * 1024LL * 1024LL;
  const int64_t mat_elems = Lq * ld_s;
  const int64_t chunk_bh = std::min<int64_t>(
      BH, std::max<int64_t>(1, kMaxWorkspaceElems / mat_elems));
  const int64_t rem_bh = BH % chunk_bh;

  Tensor scores = Tensor::empty({chunk_bh, Lq, ld_s}, DType::Float32, q.device());
  Tensor dp_buf_t = Tensor::empty({chunk_bh, Lq, ld_s}, DType::Float32, q.device());
  Tensor dq = Tensor::empty({B, H, Lq, D}, DType::Float32, q.device());
  Tensor dk_full = Tensor::empty({B, H, Lk, D}, DType::Float32, q.device());
  Tensor dv_full = Tensor::empty({B, H, Lk, D}, DType::Float32, q.device());
  Tensor dk_out = fused_gqa_reduce
      ? Tensor::empty({B, H_kv, Lk, D}, DType::Float32, q.device())
      : Tensor();
  Tensor dv_out = fused_gqa_reduce
      ? Tensor::empty({B, H_kv, Lk, D}, DType::Float32, q.device())
      : Tensor();

  thread_local AttnMPSMatMulCache mm_cache;
  thread_local AttnMPSMatDescCache desc_cache;
  id<MTLDevice> dev = stream->device();
  MPSMatrixMultiplication* mm_qk = nil;
  MPSMatrixMultiplication* mm_pt_do = nil;
  MPSMatrixMultiplication* mm_do_vt = nil;
  MPSMatrixMultiplication* mm_ds_k = nil;
  MPSMatrixMultiplication* mm_dst_q = nil;
  MPSMatrixDescriptor* descQ_full = nil;
  MPSMatrixDescriptor* descK_full = nil;
  MPSMatrixDescriptor* descS_full = nil;
  MPSMatrixDescriptor* descQ_rem = nil;
  MPSMatrixDescriptor* descK_rem = nil;
  MPSMatrixDescriptor* descS_rem = nil;
  @autoreleasepool {
    mm_cache.maybe_evict();
    mm_qk = mm_cache.get(
        dev, /*ta=*/false, /*tb=*/true, static_cast<uint64_t>(Lq),
        static_cast<uint64_t>(Lk), static_cast<uint64_t>(D));
    mm_pt_do = mm_cache.get(
        dev, /*ta=*/true, /*tb=*/false, static_cast<uint64_t>(Lk),
        static_cast<uint64_t>(D), static_cast<uint64_t>(Lq));
    mm_do_vt = mm_cache.get(
        dev, /*ta=*/false, /*tb=*/true, static_cast<uint64_t>(Lq),
        static_cast<uint64_t>(Lk), static_cast<uint64_t>(D));
    mm_ds_k = mm_cache.get(
        dev, /*ta=*/false, /*tb=*/false, static_cast<uint64_t>(Lq),
        static_cast<uint64_t>(D), static_cast<uint64_t>(Lk));
    mm_dst_q = mm_cache.get(
        dev, /*ta=*/true, /*tb=*/false, static_cast<uint64_t>(Lk),
        static_cast<uint64_t>(D), static_cast<uint64_t>(Lq));
    if (mm_qk == nil || mm_pt_do == nil || mm_do_vt == nil || mm_ds_k == nil ||
        mm_dst_q == nil) {
      return std::nullopt;
    }
    desc_cache.maybe_evict();
    descQ_full = desc_cache.get(Lq, D, D, chunk_bh);
    descK_full = desc_cache.get(Lk, D, D, chunk_bh);
    descS_full = desc_cache.get(Lq, Lk, ld_s, chunk_bh);
    if (descQ_full == nil || descK_full == nil || descS_full == nil) {
      return std::nullopt;
    }
    if (rem_bh > 0) {
      descQ_rem = desc_cache.get(Lq, D, D, rem_bh);
      descK_rem = desc_cache.get(Lk, D, D, rem_bh);
      descS_rem = desc_cache.get(Lq, Lk, ld_s, rem_bh);
      if (descQ_rem == nil || descK_rem == nil || descS_rem == nil) {
        return std::nullopt;
      }
    }
  }

  const uint32_t sm_tier = (Lk <= 256) ? 1u : ((Lk <= 512) ? 0u : 2u);
  id<MTLComputePipelineState> sm_fwd_pso = getCachedAttnPSO(
      (13u << 24) | sm_tier, [&]() {
        if (sm_tier == 1u) return std::string("sdpa_dense_softmax_inplace_float_v2");
        if (sm_tier == 0u) return std::string("sdpa_dense_softmax_inplace_float");
        return std::string("sdpa_dense_softmax_inplace_float_v8");
      });
  id<MTLComputePipelineState> sm_bwd_pso = getCachedAttnPSO(
      (14u << 24) | sm_tier, [&]() {
        if (sm_tier == 1u) return std::string("sdpa_dense_softmax_bwd_inplace_float_v2");
        if (sm_tier == 0u) return std::string("sdpa_dense_softmax_bwd_inplace_float");
        return std::string("sdpa_dense_softmax_bwd_inplace_float_v8");
      });
  id<MTLComputePipelineState> pack_pso = any_pack
      ? getCachedAttnPSO(21u << 24,
                         []() { return std::string("sdpa_pack_bhsd_f32"); })
      : nil;
  id<MTLComputePipelineState> gqa_red_pso = fused_gqa_reduce
      ? getCachedAttnPSO(
            23u << 24,
            []() { return std::string("sdpa_gqa_reduce_dkv_f32"); })
      : nil;

  DenseSoftmaxParamsHost sp_base{};
  sp_base.Lq = static_cast<uint32_t>(Lq);
  sp_base.Lk = static_cast<uint32_t>(Lk);
  sp_base.ld_s = static_cast<uint32_t>(ld_s);
  sp_base.scale = static_cast<float>(scale_factor);
  sp_base.win_left = -1;
  sp_base.win_right = is_causal ? 0 : -1;
  sp_base.causal_top_left = 1u;

  GqaReduceDkvParamsHost gp{};
  gp.B = static_cast<uint32_t>(B);
  gp.H_kv = static_cast<uint32_t>(H_kv);
  gp.gqa = static_cast<uint32_t>(gqa);
  gp.Lk = static_cast<uint32_t>(Lk);
  gp.D = static_cast<uint32_t>(D);

  id<MTLBuffer> q_buf = mtlBufferOf(q);
  id<MTLBuffer> k_buf = mtlBufferOf(k);
  id<MTLBuffer> v_buf = mtlBufferOf(v);
  id<MTLBuffer> go_buf = mtlBufferOf(go);
  id<MTLBuffer> s_buf = mtlBufferOf(scores);
  id<MTLBuffer> dp_buf = mtlBufferOf(dp_buf_t);
  id<MTLBuffer> dq_buf = mtlBufferOf(dq);
  id<MTLBuffer> dk_buf = mtlBufferOf(dk_full);
  id<MTLBuffer> dv_buf = mtlBufferOf(dv_full);
  id<MTLBuffer> dk_out_buf = fused_gqa_reduce ? mtlBufferOf(dk_out) : nil;
  id<MTLBuffer> dv_out_buf = fused_gqa_reduce ? mtlBufferOf(dv_out) : nil;

  const NSUInteger q_mat_bytes = static_cast<NSUInteger>(Lq * D) * 4u;
  const NSUInteger k_mat_bytes = static_cast<NSUInteger>(Lk * D) * 4u;

  std::array<const PendingPackF32*, 4> packs = {
      &pack_q, &pack_go, &pack_k, &pack_v};

  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      if (any_pack) {
        id<MTLComputeCommandEncoder> penc = stream->commandEncoder();
        [penc setComputePipelineState:pack_pso];
        for (int pi = 0; pi < 4; ++pi) {
          const PendingPackF32* pk = packs[static_cast<size_t>(pi)];
          if (!pk->needed) {
            continue;
          }
          [penc setBuffer:pk->src_buf offset:pk->src_off atIndex:0];
          [penc setBuffer:pk->dst_buf offset:0 atIndex:1];
          [penc setBytes:&pk->params length:sizeof(pk->params) atIndex:2];
          mtl_dispatch3DJob(
              penc, pack_pso, static_cast<NSUInteger>(pk->params.D / 4u),
              static_cast<NSUInteger>(pk->params.L),
              static_cast<NSUInteger>(pk->params.B * pk->params.H));
        }
      }

      for (int64_t b0 = 0; b0 < BH; b0 += chunk_bh) {
        const int64_t cur_bh = std::min<int64_t>(chunk_bh, BH - b0);
        const bool is_full = (cur_bh == chunk_bh);
        MPSMatrixDescriptor* dQ = is_full ? descQ_full : descQ_rem;
        MPSMatrixDescriptor* dK = is_full ? descK_full : descK_rem;
        MPSMatrixDescriptor* dS = is_full ? descS_full : descS_rem;
        const NSUInteger q_off = static_cast<NSUInteger>(b0) * q_mat_bytes;
        const NSUInteger k_off = static_cast<NSUInteger>(b0) * k_mat_bytes;

        MPSMatrix* matQ = [[[MPSMatrix alloc] initWithBuffer:q_buf offset:q_off descriptor:dQ] autorelease];
        MPSMatrix* matK = [[[MPSMatrix alloc] initWithBuffer:k_buf offset:k_off descriptor:dK] autorelease];
        MPSMatrix* matV = [[[MPSMatrix alloc] initWithBuffer:v_buf offset:k_off descriptor:dK] autorelease];
        MPSMatrix* matdO = [[[MPSMatrix alloc] initWithBuffer:go_buf offset:q_off descriptor:dQ] autorelease];
        MPSMatrix* matS = [[[MPSMatrix alloc] initWithBuffer:s_buf offset:0 descriptor:dS] autorelease];
        MPSMatrix* matdP = [[[MPSMatrix alloc] initWithBuffer:dp_buf offset:0 descriptor:dS] autorelease];
        MPSMatrix* matdQ = [[[MPSMatrix alloc] initWithBuffer:dq_buf offset:q_off descriptor:dQ] autorelease];
        MPSMatrix* matdK = [[[MPSMatrix alloc] initWithBuffer:dk_buf offset:k_off descriptor:dK] autorelease];
        MPSMatrix* matdV = [[[MPSMatrix alloc] initWithBuffer:dv_buf offset:k_off descriptor:dK] autorelease];

        DenseSoftmaxParamsHost sp = sp_base;
        sp.total_rows = static_cast<uint32_t>(cur_bh * Lq);
        const NSUInteger sm_tgs = static_cast<NSUInteger>((cur_bh * Lq + 3) / 4);

        stream->endKernelCoalescing();
        id<MTLCommandBuffer> cmdBuf = stream->commandBuffer();
        mm_qk.batchStart = 0;
        mm_qk.batchSize = static_cast<NSUInteger>(cur_bh);
        [mm_qk encodeToCommandBuffer:cmdBuf
                          leftMatrix:matQ
                         rightMatrix:matK
                        resultMatrix:matS];

        id<MTLComputeCommandEncoder> enc1 = stream->commandEncoder();
        [enc1 setComputePipelineState:sm_fwd_pso];
        [enc1 setBuffer:s_buf offset:0 atIndex:0];
        [enc1 setBytes:&sp length:sizeof(sp) atIndex:1];
        [enc1 dispatchThreadgroups:MTLSizeMake(sm_tgs, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        stream->endKernelCoalescing();
        cmdBuf = stream->commandBuffer();
        mm_pt_do.batchStart = 0;
        mm_pt_do.batchSize = static_cast<NSUInteger>(cur_bh);
        [mm_pt_do encodeToCommandBuffer:cmdBuf
                             leftMatrix:matS
                            rightMatrix:matdO
                           resultMatrix:matdV];

        mm_do_vt.batchStart = 0;
        mm_do_vt.batchSize = static_cast<NSUInteger>(cur_bh);
        [mm_do_vt encodeToCommandBuffer:cmdBuf
                             leftMatrix:matdO
                            rightMatrix:matV
                           resultMatrix:matdP];

        id<MTLComputeCommandEncoder> enc2 = stream->commandEncoder();
        [enc2 setComputePipelineState:sm_bwd_pso];
        [enc2 setBuffer:s_buf offset:0 atIndex:0];
        [enc2 setBuffer:dp_buf offset:0 atIndex:1];
        [enc2 setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc2 dispatchThreadgroups:MTLSizeMake(sm_tgs, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        stream->endKernelCoalescing();
        cmdBuf = stream->commandBuffer();
        mm_ds_k.batchStart = 0;
        mm_ds_k.batchSize = static_cast<NSUInteger>(cur_bh);
        [mm_ds_k encodeToCommandBuffer:cmdBuf
                            leftMatrix:matdP
                           rightMatrix:matK
                          resultMatrix:matdQ];

        mm_dst_q.batchStart = 0;
        mm_dst_q.batchSize = static_cast<NSUInteger>(cur_bh);
        [mm_dst_q encodeToCommandBuffer:cmdBuf
                             leftMatrix:matdP
                            rightMatrix:matQ
                           resultMatrix:matdK];
      }

      if (fused_gqa_reduce) {
        id<MTLComputeCommandEncoder> renc = stream->commandEncoder();
        [renc setComputePipelineState:gqa_red_pso];
        [renc setBuffer:dk_buf offset:0 atIndex:0];
        [renc setBuffer:dv_buf offset:0 atIndex:1];
        [renc setBuffer:dk_out_buf offset:0 atIndex:2];
        [renc setBuffer:dv_out_buf offset:0 atIndex:3];
        [renc setBytes:&gp length:sizeof(gp) atIndex:4];
        mtl_dispatch3DJob(
            renc, gqa_red_pso, static_cast<NSUInteger>(D / 4),
            static_cast<NSUInteger>(Lk),
            static_cast<NSUInteger>(B * H_kv));
      }
    }
  });

  if (fused_gqa_reduce) {
    return std::make_tuple(dq, dk_out, dv_out);
  }
  if (gqa > 1) {
    Tensor dk = ops::sum(ops::view(dk_full, {B, H_kv, gqa, Lk, D}),
                         std::vector<int64_t>{2}, false);
    Tensor dv = ops::sum(ops::view(dv_full, {B, H_kv, gqa, Lk, D}),
                         std::vector<int64_t>{2}, false);
    return std::make_tuple(dq, dk, dv);
  }
  return std::make_tuple(dq, dk_full, dv_full);
}

} // namespace

// ---------------------------------------------------------------------------
// Public MPS Attention Kernel Registrations
// ---------------------------------------------------------------------------

Tensor scaled_dot_product_attention_kernel(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa,
    std::optional<double> softcap) {
  const double softcap_val =
      (softcap.has_value() && *softcap > 0.0) ? *softcap : 0.0;
  if (softcap_val > 0.0 && dropout_p > 0.0) {
    TP_THROW(RuntimeError, "Softcapping does not support dropout for now");
  }
  if (!query.device().is_mps() || !key.device().is_mps() ||
      !value.device().is_mps()) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention: tensors must be on the MPS device");
  }

  const int64_t q_ndim = query.dim();
  bool unsqueezed = false;
  Tensor q_unsq, k_unsq, v_unsq;
  if (q_ndim == 3) {
    q_unsq = ops::unsqueeze(query, 1);
    k_unsq = ops::unsqueeze(key, 1);
    v_unsq = ops::unsqueeze(value, 1);
    unsqueezed = true;
  } else if (q_ndim != 4) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention: expected 3D or 4D query");
  }
  const Tensor& q = unsqueezed ? q_unsq : query;
  const Tensor& k = unsqueezed ? k_unsq : key;
  const Tensor& v = unsqueezed ? v_unsq : value;

  const int64_t H = q.size(1);
  const int64_t L = q.size(2);
  const int64_t E = q.size(3);
  if (k.size(3) != E || v.size(3) != E) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention: head dims must match");
  }
  if (v.size(1) != k.size(1)) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention: key/value head counts must match");
  }

  const int64_t kH = k.size(1);
  int64_t gqa_factor = 1;
  if (kH != H) {
    if (!enable_gqa) {
      TP_THROW(RuntimeError,
               "scaled_dot_product_attention: key/value head count must match "
               "query heads (enable GQA with enable_gqa=True)");
    }
    if (H % kH != 0) {
      TP_THROW(RuntimeError,
               "scaled_dot_product_attention: GQA requires q_heads % "
               "kv_heads == 0");
    }
    gqa_factor = H / kH;
  }

  const DType dt = q.dtype();
  if (!is_supported_attn_dtype(dt)) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention: MPS supports float32/float16/"
             "bfloat16");
  }

  const double scale_factor =
      scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(E));

  // Fast decode shaders (L <= 8, E in {64,96,128,256}, no dropout, supports softcap).
  const bool mask_compatible =
      !attn_mask.has_value() || !attn_mask->defined() ||
      attn_mask->dtype() == DType::Bool || attn_mask->dtype() == dt;
  const bool vector_head_supported =
      E == 64 || E == 96 || E == 128 || E == 256;
  const bool causal_with_mask =
      is_causal && attn_mask.has_value() && attn_mask->defined();
  if (dropout_p == 0.0 && L <= 8 && mask_compatible && vector_head_supported &&
      !causal_with_mask) {
    auto decoded = sdpa_decode_fast_shader(
        q, k, v, attn_mask, is_causal, scale_factor, softcap_val, gqa_factor,
        unsqueezed);
    if (decoded.has_value()) {
      return *decoded;
    }
  }

  // Fast FlashAttention prefill (NAX v2 for BF16/FP16, register-resident
  // high-occupancy FP32 fast prefill, and Metal 3.2 simdgroup_matrix fallback;
  // zero DRAM score materialization, zero-copy QKV views, supports softcap).
  if (dropout_p == 0.0 && L > 8) {
    auto prefilled = sdpa_prefill_shader(q, k, v, attn_mask, is_causal,
                                         scale_factor, softcap_val, gqa_factor,
                                         unsqueezed);
    if (prefilled.has_value()) {
      return *prefilled;
    }
  }

  // Fast FP32 dense batched MPSMatrixMultiplication + zero-barrier float4
  // softmax fallback for non-standard head dims (L, S <= 512, no mask/softcap).
  if (dropout_p == 0.0 && dt == DType::Float32 && L > 8 && softcap_val == 0.0 &&
      (!attn_mask.has_value() || !attn_mask->defined())) {
    auto fast_f32 = try_sdpa_fp32_mps_fwd(
        q, k, v, is_causal, scale_factor, gqa_factor, unsqueezed);
    if (fast_f32.has_value()) {
      return *fast_f32;
    }
  }

  // General native Metal FlashAttention forward (any head_dim <= 256, softcap,
  // causal+mask, GQA, zero uncached MPSGraph).
  if (dropout_p == 0.0 && E <= 256) {
    const int64_t win_right = is_causal ? 0 : -1;
    auto [out, lse] = flash_dense_fwd_lse_impl(
        q, k, v, attn_mask, /*heads_second=*/true, /*win_left=*/-1, win_right,
        /*causal_top_left=*/true, scale_factor, softcap_val);
    (void)lse;
    return unsqueezed ? ops::squeeze(out, 1) : out;
  }

  // Pure-GPU composed fallback for dropout > 0 or head_dim > 256.
  Tensor out = sdpa_math_dropout_fallback(
      q, k, v, attn_mask, dropout_p, is_causal, scale_factor, softcap_val,
      gqa_factor);
  return unsqueezed ? ops::squeeze(out, 1) : out;
}

std::tuple<Tensor, Tensor> sdpa_with_lse_mps(
    const Tensor& query, const Tensor& key, const Tensor& value,
    bool is_causal, int64_t impl) {
  (void)impl;
  const double scale_factor =
      1.0 / std::sqrt(static_cast<double>(query.size(-1)));
  auto [out, lse] = flash_dense_fwd_lse_impl(
      query, key, value, std::nullopt, /*heads_second=*/true,
      /*win_left=*/-1, /*win_right=*/is_causal ? 0 : -1,
      /*causal_top_left=*/true, scale_factor, /*softcap_val=*/0.0);
  return {out, lse};
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_mps(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask,
    double dropout_p, bool is_causal, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap) {
  if (dropout_p > 0.0) {
    TP_THROW(NotImplementedError,
             "scaled_dot_product_attention_backward on MPS does not support "
             "dropout_p > 0");
  }
  const double softcap_val =
      (softcap.has_value() && *softcap > 0.0) ? *softcap : 0.0;

  Tensor go = grad_output;
  Tensor q = query;
  Tensor k = key;
  Tensor v = value;
  const bool unsqueezed = (q.dim() == 3);
  if (unsqueezed) {
    go = ops::unsqueeze(go, 1);
    q = ops::unsqueeze(q, 1);
    k = ops::unsqueeze(k, 1);
    v = ops::unsqueeze(v, 1);
  }
  if (!enable_gqa && q.size(1) != k.size(1)) {
    TP_THROW(RuntimeError,
             "scaled_dot_product_attention_backward: head count mismatch "
             "(set enable_gqa=True)");
  }

  const double scale_factor =
      scale.has_value() ? *scale
                        : 1.0 / std::sqrt(static_cast<double>(q.size(3)));
  const int64_t win_right = is_causal ? 0 : -1;

  // Fast Metal 4 NAX fused FlashAttention-2 backward (FP16, BF16, and TF32
  // FP32 when float32MatmulPrecision != HIGHEST; D in {32, 64, 96, 128}, no
  // mask: 3 zero-smem zero-barrier NAX kernels in one coalesced encoder).
  const bool can_nax_sdpa_bwd =
      (!attn_mask.has_value() || !attn_mask->defined()) &&
      supports_nax_head_dim(q.size(3)) &&
      k.size(3) == q.size(3) && v.size(3) == q.size(3) &&
      go.size(3) == q.size(3) && k.size(1) > 0 && (q.size(1) % k.size(1) == 0) &&
      (((q.dtype() == DType::Float16 || q.dtype() == DType::BFloat16) &&
        has_nax_sdpa_bwd()) ||
       (q.dtype() == DType::Float32 && allow_tf32_sdpa() &&
        has_nax_sdpa_bwd_f32()));
  if (can_nax_sdpa_bwd) {
    auto [dq, dk, dv] = flash_sdpa_bwd_nax_fused_impl(
        go, q, k, v, /*heads_second=*/true, /*win_left=*/-1, win_right,
        /*causal_top_left=*/true, scale_factor, softcap_val);
    if (unsqueezed) {
      return {ops::squeeze(dq, 1), ops::squeeze(dk, 1), ops::squeeze(dv, 1)};
    }
    return {dq, dk, dv};
  }

  // Fast FP32 dense batched MPSMatrixMultiplication + zero-barrier float4
  // softmax backward (L,S <= 512, no mask/softcap — avoids O/LSE recompute).
  if (q.dtype() == DType::Float32 && softcap_val == 0.0 &&
      (!attn_mask.has_value() || !attn_mask->defined())) {
    auto fast_bwd = try_sdpa_fp32_mps_bwd(
        go, q, k, v, is_causal, scale_factor);
    if (fast_bwd.has_value()) {
      auto& [dq, dk, dv] = *fast_bwd;
      if (unsqueezed) {
        return {ops::squeeze(dq, 1), ops::squeeze(dk, 1), ops::squeeze(dv, 1)};
      }
      return {dq, dk, dv};
    }
  }

  // Recompute (O, LSE) in a single fused Metal pass, then run FlashAttention-2
  // backward (preprocess -> dQ -> dK/dV) with zero atomics.
  auto [out, lse] = flash_dense_fwd_lse_impl(
      q, k, v, attn_mask, /*heads_second=*/true, /*win_left=*/-1, win_right,
      /*causal_top_left=*/true, scale_factor, softcap_val);
  auto [dq, dk, dv] = flash_bwd_impl(
      go, q, k, v, out, lse, attn_mask, std::nullopt, std::nullopt,
      /*heads_second=*/true, /*win_left=*/-1, win_right,
      /*causal_top_left=*/true, scale_factor, softcap_val);
  if (unsqueezed) {
    return {ops::squeeze(dq, 1), ops::squeeze(dk, 1), ops::squeeze(dv, 1)};
  }
  return {dq, dk, dv};
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_with_lse_mps(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    bool is_causal, int64_t impl) {
  (void)impl;
  const double scale_factor =
      1.0 / std::sqrt(static_cast<double>(query.size(-1)));
  return flash_bwd_impl(
      grad_output, query, key, value, output, logsumexp, std::nullopt,
      std::nullopt, std::nullopt, /*heads_second=*/true, /*win_left=*/-1,
      /*win_right=*/is_causal ? 0 : -1, /*causal_top_left=*/true, scale_factor,
      /*softcap_val=*/0.0);
}

// `_flash_attention_forward`: unified native Metal entry point for
//   1. PagedAttention (1-pass & 2-pass Split-KV Decode when `block_table` set)
//   2. Varlen FlashAttention (packed `cum_seq_q` / `cum_seq_k`)
//   3. Batched `[B, L, H, D]` FlashAttention with LSE
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> flash_attention_forward_mps(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& cum_seq_q,
    const std::optional<Tensor>& cum_seq_k,
    int64_t max_q, int64_t max_k, double dropout_p, bool is_causal,
    bool return_debug_mask, std::optional<double> scale,
    std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& seqused_k,
    const std::optional<Tensor>& alibi_slopes,
    const std::optional<Tensor>& block_table,
    std::optional<int64_t> num_splits,
    std::optional<double> softcap) {
  (void)max_q;
  (void)return_debug_mask;
  if (dropout_p > 0.0) {
    TP_THROW(NotImplementedError,
             "_flash_attention_forward on MPS does not support dropout_p > 0");
  }
  if (alibi_slopes.has_value() && alibi_slopes->defined()) {
    TP_THROW(NotImplementedError,
             "_flash_attention_forward on MPS does not support alibi_slopes");
  }

  const bool packed = cum_seq_q.has_value() && cum_seq_q->defined();
  const bool paged = block_table.has_value() && block_table->defined();
  const int64_t win_left = window_size_left.value_or(-1);
  const int64_t win_right = is_causal ? 0 : window_size_right.value_or(-1);
  const double scale_factor =
      scale.has_value() ? *scale
                        : 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
  const double softcap_val =
      (softcap.has_value() && *softcap > 0.0) ? *softcap : 0.0;

  Tensor out, lse;
  if (paged) {
    if (!seqused_k.has_value() || !seqused_k->defined()) {
      TP_THROW(ValueError,
               "_flash_attention_forward (paged): seqused_k is required");
    }
    if (packed) {
      std::tie(out, lse) = paged_attention_fwd_impl(
          query, key, value, *cum_seq_q, /*uniform_q_len=*/0u, *block_table,
          *seqused_k, max_k, win_left, win_right, scale_factor, softcap_val,
          num_splits);
    } else {
      // Unpacked 4D [B, Q, H, D] query against paged KV cache (zero arange).
      const int64_t B = query.size(0);
      const int64_t Q = query.size(1);
      const int64_t H = query.size(2);
      const int64_t D = query.size(3);
      Tensor q_flat =
          (query.is_contiguous() ? query : query.contiguous()).reshape({B * Q, H, D});
      auto [out_flat, lse_flat] = paged_attention_fwd_impl(
          q_flat, key, value, std::nullopt, static_cast<uint32_t>(Q),
          *block_table, *seqused_k, max_k, win_left, win_right, scale_factor,
          softcap_val, num_splits);
      out = out_flat.reshape({B, Q, H, value.size(-1)});
      lse = (B == 1) ? lse_flat.reshape({1, H, Q})
                     : lse_flat.reshape({H, B, Q}).transpose(0, 1).contiguous();
    }
  } else if (packed) {
    std::tie(out, lse) = varlen_flash_attn_fwd_impl(
        query, key, value, *cum_seq_q, cum_seq_k, seqused_k, win_left,
        win_right, /*causal_top_left=*/false, scale_factor, softcap_val);
  } else {
    std::tie(out, lse) = flash_dense_fwd_lse_impl(
        query, key, value, std::nullopt, /*heads_second=*/false, win_left,
        win_right, /*causal_top_left=*/false, scale_factor, softcap_val);
  }

  // Zero rng_state directly in unified memory without encoding a fill kernel
  // (dropout_p == 0.0 is enforced above).
  Tensor rng_state = Tensor::empty({2}, DType::UInt64, query.device());
  if (id<MTLBuffer> rng_buf = mtlBufferOf(rng_state)) {
    if (void* p_rng = [rng_buf contents]) {
      std::memset(p_rng, 0, 2 * sizeof(uint64_t));
    }
  }
  Tensor unused = Tensor::empty({0}, query.dtype(), query.device());
  Tensor debug_mask = Tensor::empty({0}, query.dtype(), query.device());
  return {out, lse, rng_state, unused, debug_mask};
}

std::tuple<Tensor, Tensor, Tensor> flash_attention_backward_mps(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& out, const Tensor& logsumexp,
    const Tensor& cum_seq_q, const Tensor& cum_seq_k, int64_t max_q,
    int64_t max_k, double dropout_p, bool is_causal, const Tensor& rng_state,
    const Tensor& unused, std::optional<double> scale,
    std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& alibi_slopes,
    std::optional<double> softcap) {
  (void)max_q;
  (void)max_k;
  (void)rng_state;
  (void)unused;
  if (dropout_p > 0.0) {
    TP_THROW(NotImplementedError,
             "_flash_attention_backward on MPS does not support dropout_p > 0");
  }
  if (alibi_slopes.has_value() && alibi_slopes->defined()) {
    TP_THROW(NotImplementedError,
             "_flash_attention_backward on MPS does not support alibi_slopes");
  }

  const bool is_packed = cum_seq_q.defined() && cum_seq_q.numel() > 0;
  const int64_t win_left = window_size_left.value_or(-1);
  const int64_t win_right = is_causal ? 0 : window_size_right.value_or(-1);
  const double scale_factor =
      scale.has_value() ? *scale
                        : 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
  const double softcap_val =
      (softcap.has_value() && *softcap > 0.0) ? *softcap : 0.0;

  return flash_bwd_impl(
      grad_out, query, key, value, out, logsumexp, std::nullopt,
      is_packed ? std::optional<Tensor>(cum_seq_q) : std::nullopt,
      (is_packed && cum_seq_k.defined() && cum_seq_k.numel() > 0)
          ? std::optional<Tensor>(cum_seq_k)
          : std::nullopt,
      /*heads_second=*/false, win_left, win_right,
      /*causal_top_left=*/false, scale_factor, softcap_val);
}

// ---------------------------------------------------------------------------
// Interleaved rotary_embedding / rotary_embedding_backward,
// _transform_bias_rescale_qkv, _scaled_dot_product_attention_math,
// _native_multi_head_attention, _transformer_encoder_layer_fwd,
// and _fused_sdp_choice.
// ---------------------------------------------------------------------------

namespace {

struct InterleavedRopeParamsHost {
  uint64_t pairs;
  uint64_t tokens;
  uint64_t half_dim;
  uint64_t table_rows;
  uint64_t position_offset;
  uint32_t negate_sin;
  uint32_t pad;
};

struct TransformBiasRescaleQKVParamsHost {
  uint32_t B;
  uint32_t T;
  uint32_t D;
  uint32_t num_head;
  uint32_t dim_per_head;
  float q_scale;
  uint64_t total_elems;
};

bool is_mps_attn_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

Tensor rotary_embedding_mps_impl(const Tensor& input, const Tensor& cos,
                                 const Tensor& sin, int64_t position_offset,
                                 bool negate_sin, const char* op_name) {
  if (!input.device().is_mps() || !cos.device().is_mps() ||
      !sin.device().is_mps()) {
    TP_THROW(DeviceMismatchError, op_name,
             ": input and cos/sin must be on MPS");
  }
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, op_name,
             ": input must have at least 2 dimensions");
  }
  if ((input.size(-1) & 1) != 0) {
    TP_THROW(RuntimeError, op_name, ": the last dimension must be even");
  }
  if (!is_mps_attn_float(input.dtype())) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16 only");
  }
  if (position_offset < 0) {
    TP_THROW(RuntimeError, op_name, ": position_offset must be non-negative");
  }
  if (cos.dtype() != sin.dtype() || !is_mps_attn_float(cos.dtype())) {
    TP_THROW(RuntimeError, op_name,
             ": cos and sin must have the same floating dtype");
  }
  const int64_t tokens = input.size(-2);
  const int64_t half_dim = input.size(-1) / 2;
  int64_t table_rows = 0;
  if (cos.dim() == 1 && sin.dim() == 1) {
    if (cos.size(0) != half_dim || sin.size(0) != half_dim) {
      TP_THROW(RuntimeError, op_name,
               ": 1D cos/sin tables must have head_dim/2 entries");
    }
    table_rows = 1;
  } else if (cos.dim() == 2 && sin.dim() == 2) {
    if (cos.size(1) != half_dim || sin.size(1) != half_dim ||
        cos.size(0) != sin.size(0)) {
      TP_THROW(RuntimeError, op_name,
               ": cos/sin tables must be [positions, head_dim/2]");
    }
    table_rows = cos.size(0);
  } else {
    TP_THROW(RuntimeError, op_name,
             ": cos and sin must both be 1D or both be 2D");
  }
  if (table_rows != 1 &&
      (position_offset > table_rows || tokens > table_rows - position_offset)) {
    TP_THROW(RuntimeError, op_name,
             ": cos/sin table is shorter than the requested positions");
  }
  if (table_rows == 1 && position_offset != 0) {
    TP_THROW(RuntimeError, op_name,
             ": position_offset must be zero for a one-row table");
  }

  Tensor input_c = materializeForGraph(input);
  Tensor output = Tensor::empty(
      static_cast<std::vector<int64_t>>(input_c.shape()), input_c.dtype(),
      input_c.device());
  const int64_t pairs = input_c.numel() / 2;
  if (pairs == 0) {
    return output;
  }
  Tensor cos_f32 = materializeForGraph(
      cos.dtype() == DType::Float32 ? cos : cos.to(DType::Float32));
  Tensor sin_f32 = materializeForGraph(
      sin.dtype() == DType::Float32 ? sin : sin.to(DType::Float32));

  InterleavedRopeParamsHost params{
      static_cast<uint64_t>(pairs),
      static_cast<uint64_t>(tokens),
      static_cast<uint64_t>(half_dim),
      static_cast<uint64_t>(table_rows),
      static_cast<uint64_t>(position_offset),
      negate_sin ? 1u : 0u,
      0u};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "rotary_embedding_interleaved_" +
      scalarToMetalTypeString(input_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, input_c, output, cos_f32, sin_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(pairs));
    }
  });
  return output;
}

Tensor mps_encoder_layer_norm(const Tensor& x, int64_t embed_dim, double eps,
                              const Tensor& weight, const Tensor& bias) {
  return std::get<0>(ops::native_layer_norm(
      x, {embed_dim}, std::optional<Tensor>(weight),
      std::optional<Tensor>(bias), eps));
}

Tensor mps_encoder_ffn(const Tensor& input, const Tensor& w1, const Tensor& b1,
                       const Tensor& w2, const Tensor& b2, bool use_gelu) {
  Tensor flat = input.reshape({input.size(0) * input.size(1), input.size(2)});
  Tensor hidden =
      ops::addmm(b1, flat, ops::transpose(w1, 0, 1), Scalar(1), Scalar(1));
  if (use_gelu) {
    hidden = ops::gelu(hidden);
  }
  hidden = hidden.reshape({input.size(0), input.size(1), -1});
  Tensor flat_out =
      hidden.reshape({hidden.size(0) * hidden.size(1), hidden.size(2)});
  Tensor out =
      ops::addmm(b2, flat_out, ops::transpose(w2, 0, 1), Scalar(1), Scalar(1));
  return out.reshape({input.size(0), input.size(1), -1});
}

} // namespace

Tensor rotary_embedding_mps(const Tensor& input, const Tensor& cos,
                            const Tensor& sin, int64_t position_offset) {
  return rotary_embedding_mps_impl(input, cos, sin, position_offset,
                                   /*negate_sin=*/false, "rotary_embedding");
}

Tensor rotary_embedding_backward_mps(const Tensor& grad_out, const Tensor& cos,
                                     const Tensor& sin,
                                     int64_t position_offset) {
  return rotary_embedding_mps_impl(grad_out, cos, sin, position_offset,
                                   /*negate_sin=*/true,
                                   "rotary_embedding_backward");
}

std::tuple<Tensor, Tensor, Tensor> transform_bias_rescale_qkv_mps(
    const Tensor& qkv, const Tensor& qkv_bias, int64_t num_heads) {
  if (!qkv.device().is_mps() || !qkv_bias.device().is_mps()) {
    TP_THROW(DeviceMismatchError,
             "_transform_bias_rescale_qkv: inputs must be on MPS");
  }
  const Tensor dense = qkv.is_nested() ? qkv.to_padded_tensor(0.0) : qkv;
  if (dense.dim() != 3) {
    TP_THROW(RuntimeError,
             "_transform_bias_rescale_qkv: expected qkv to be 3-D {B, T, 3D}");
  }
  const int64_t B = dense.size(0);
  const int64_t T = dense.size(1);
  const int64_t _3D = dense.size(2);
  if (_3D % 3 != 0) {
    TP_THROW(RuntimeError, "third dimension must be a multiple of 3");
  }
  const int64_t D = _3D / 3;
  if (num_heads <= 0 || D % num_heads != 0) {
    TP_THROW(RuntimeError,
             "_transform_bias_rescale_qkv: invalid num_heads for embed_dim");
  }
  const int64_t dim_per_head = D / num_heads;
  if (qkv_bias.dim() != 1 || qkv_bias.numel() != _3D) {
    TP_THROW(RuntimeError,
             "_transform_bias_rescale_qkv: qkv_bias must be 1-D with length 3D");
  }
  if (!is_mps_attn_float(dense.dtype())) {
    TP_THROW(NotImplementedError,
             "_transform_bias_rescale_qkv: MPS supports float32/float16/bfloat16");
  }

  Tensor qkv_c = materializeForGraph(dense);
  Tensor bias_c = materializeForGraph(
      qkv_bias.dtype() == qkv_c.dtype() ? qkv_bias
                                        : qkv_bias.to(qkv_c.dtype()));
  std::vector<int64_t> out_shape = {B, num_heads, T, dim_per_head};
  Tensor q_out = Tensor::empty(out_shape, qkv_c.dtype(), qkv_c.device());
  Tensor k_out = Tensor::empty(out_shape, qkv_c.dtype(), qkv_c.device());
  Tensor v_out = Tensor::empty(out_shape, qkv_c.dtype(), qkv_c.device());
  const uint64_t total_elems = static_cast<uint64_t>(B * num_heads * T * dim_per_head);
  if (total_elems == 0) {
    return std::make_tuple(q_out, k_out, v_out);
  }

  TransformBiasRescaleQKVParamsHost params{
      static_cast<uint32_t>(B),
      static_cast<uint32_t>(T),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(num_heads),
      static_cast<uint32_t>(dim_per_head),
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim_per_head))),
      total_elems};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "transform_bias_rescale_qkv_" + scalarToMetalTypeString(qkv_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, qkv_c, bias_c, q_out, k_out, v_out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total_elems));
    }
  });
  return std::make_tuple(q_out, k_out, v_out);
}

std::tuple<Tensor, Tensor> sdpa_math_mps(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    const std::optional<Tensor>& dropout_mask, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap) {
  return tensorplay::composite::sdpa_math_composite(
      query, key, value, attn_mask, dropout_p, is_causal, dropout_mask, scale,
      enable_gqa, softcap);
}

std::tuple<Tensor, Tensor> native_multi_head_attention_mps(
    const Tensor& query, const Tensor& key, const Tensor& value,
    int64_t embed_dim, int64_t num_head, const Tensor& qkv_weight,
    const Tensor& qkv_bias, const Tensor& proj_weight, const Tensor& proj_bias,
    const std::optional<Tensor>& mask, bool need_weights,
    bool average_attn_weights, std::optional<int64_t> mask_type) {
  return tensorplay::composite::native_mha_composite(
      query, key, value, embed_dim, num_head, qkv_weight, qkv_bias,
      proj_weight, proj_bias, mask, need_weights, average_attn_weights,
      mask_type);
}

Tensor transformer_encoder_layer_fwd_mps(
    const Tensor& src, int64_t embed_dim, int64_t num_heads,
    const Tensor& qkv_weight, const Tensor& qkv_bias,
    const Tensor& proj_weight, const Tensor& proj_bias, bool use_gelu,
    bool norm_first, double eps, const Tensor& norm_weight_1,
    const Tensor& norm_bias_1, const Tensor& norm_weight_2,
    const Tensor& norm_bias_2, const Tensor& ffn_weight_1,
    const Tensor& ffn_bias_1, const Tensor& ffn_weight_2,
    const Tensor& ffn_bias_2, const std::optional<Tensor>& mask,
    std::optional<int64_t> mask_type) {
  if (src.numel() == 0) {
    return ops::clone(src);
  }
  Tensor x = src;
  if (norm_first) {
    x = mps_encoder_layer_norm(x, embed_dim, eps, norm_weight_1, norm_bias_1);
  }
  x = std::get<0>(ops::_native_multi_head_attention(
      x, x, x, embed_dim, num_heads, qkv_weight, qkv_bias, proj_weight,
      proj_bias, mask, false, true, mask_type));
  x = ops::add(x, src);
  if (!norm_first) {
    x = mps_encoder_layer_norm(x, embed_dim, eps, norm_weight_1, norm_bias_1);
  }
  const Tensor pre_ffn = x;
  if (norm_first) {
    x = mps_encoder_layer_norm(x, embed_dim, eps, norm_weight_2, norm_bias_2);
  }
  x = mps_encoder_ffn(x, ffn_weight_1, ffn_bias_1, ffn_weight_2, ffn_bias_2,
                      use_gelu);
  x = ops::add(x, pre_ffn);
  if (!norm_first) {
    x = mps_encoder_layer_norm(x, embed_dim, eps, norm_weight_2, norm_bias_2);
  }
  return x;
}

int64_t fused_sdp_choice_mps(const Tensor& query, const Tensor& key,
                             const Tensor& value,
                             const std::optional<Tensor>& attn_mask,
                             double dropout_p, bool is_causal,
                             std::optional<double> scale, bool enable_gqa,
                             std::optional<double> softcap) {
  (void)attn_mask;
  (void)is_causal;
  (void)scale;
  (void)enable_gqa;
  (void)softcap;
  auto& ctx = globalContext();
  const auto order = ctx.sdpPriorityOrder();
  const DType dt = query.dtype();
  const bool valid_float = is_mps_attn_float(dt);
  const bool can_flash = valid_float && dropout_p == 0.0 &&
      query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      query.dtype() == key.dtype() && query.dtype() == value.dtype() &&
      query.size(-1) > 0 && query.size(-1) <= 256 &&
      key.size(-1) == query.size(-1) && value.size(-1) == query.size(-1);
  for (SDPBackend backend : order) {
    switch (backend) {
      case SDPBackend::flash_attention:
        if (ctx.userEnabledFlashSDP() && can_flash) {
          return static_cast<int64_t>(SDPBackend::flash_attention);
        }
        break;
      case SDPBackend::math:
        if (ctx.userEnabledMathSDP() && valid_float) {
          return static_cast<int64_t>(SDPBackend::math);
        }
        break;
      default:
        break;
    }
  }
  return static_cast<int64_t>(SDPBackend::error);
}

struct Fp8KvAttentionParamsHost {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t Q;
  uint32_t S;
  uint32_t D;
  uint32_t fmt;
  float softmax_scale;
};

static_assert(sizeof(Fp8KvAttentionParamsHost) == 32,
              "Fp8KvAttentionParamsHost ABI mismatch");

Tensor fp8_kv_attention_mps(const Tensor& query, const Tensor& key,
                            const Tensor& value, const Tensor& k_scale,
                            const Tensor& v_scale, double scale) {
  TP_CHECK(query.dim() == 4,
           "_fp8_kv_attention: expected a 4-D query [B, H, Q, D]");
  TP_CHECK(key.dim() == 4 && value.dim() == 4,
           "_fp8_kv_attention: expected 4-D key and value caches");
  TP_CHECK(query.device().is_mps() && key.device().is_mps() &&
               value.device().is_mps() && k_scale.device().is_mps() &&
               v_scale.device().is_mps(),
           "_fp8_kv_attention: expected MPS tensors");
  const DType qdt = query.dtype();
  TP_CHECK(qdt == DType::BFloat16 || qdt == DType::Float16 ||
               qdt == DType::Float32,
           "_fp8_kv_attention: expected Float16, BFloat16, or Float32 query");
  TP_CHECK((key.dtype() == DType::Float8_e4m3fn &&
            value.dtype() == DType::Float8_e4m3fn) ||
               (key.dtype() == DType::Float8_e5m2 &&
                value.dtype() == DType::Float8_e5m2),
           "_fp8_kv_attention: expected matching E4M3FN or E5M2 KV caches");
  TP_CHECK(key.size(0) == query.size(0) && key.size(1) == value.size(1) &&
               key.size(2) == value.size(2) && key.size(3) == value.size(3) &&
               key.size(3) == query.size(3),
           "_fp8_kv_attention: incompatible query/key/value shapes");
  const int64_t B = query.size(0);
  const int64_t H = query.size(1);
  const int64_t Q = query.size(2);
  const int64_t D = query.size(3);
  const int64_t H_kv = key.size(1);
  const int64_t S = key.size(2);
  TP_CHECK(H_kv >= 1 && H >= H_kv && (H % H_kv) == 0,
           "_fp8_kv_attention: H must be a positive multiple of H_kv");
  TP_CHECK(S >= 1 && D >= 1 && D <= 256,
           "_fp8_kv_attention: expected S >= 1 and 1 <= D <= 256");
  TP_CHECK(k_scale.numel() == B * H_kv && v_scale.numel() == B * H_kv,
           "_fp8_kv_attention: expected one scale per (batch, kv_head)");

  Tensor out = Tensor::empty({B, H, Q, D}, qdt, query.device());
  if (B == 0 || Q == 0) {
    return out;
  }

  Tensor q_c = materializeForGraph(query);
  Tensor k_c = key.is_contiguous() ? key : key.contiguous();
  Tensor v_c = value.is_contiguous() ? value : value.contiguous();
  Tensor ks_c = (k_scale.dtype() == DType::Float32)
                    ? materializeForGraph(k_scale)
                    : materializeForGraph(k_scale.to(DType::Float32));
  Tensor vs_c = (v_scale.dtype() == DType::Float32)
                    ? materializeForGraph(v_scale)
                    : materializeForGraph(v_scale.to(DType::Float32));

  const float softmax_scale =
      (scale > 0.0) ? static_cast<float>(scale)
                    : (1.0f / std::sqrt(static_cast<float>(D)));
  Fp8KvAttentionParamsHost params{
      static_cast<uint32_t>(B),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(H_kv),
      static_cast<uint32_t>(Q),
      static_cast<uint32_t>(S),
      static_cast<uint32_t>(D),
      key.dtype() == DType::Float8_e5m2 ? 1u : 0u,
      softmax_scale,
  };

  id<MTLBuffer> q_buf = mtlBufferOf(q_c);
  id<MTLBuffer> k_buf = mtlBufferOf(k_c);
  id<MTLBuffer> v_buf = mtlBufferOf(v_c);
  id<MTLBuffer> ks_buf = mtlBufferOf(ks_c);
  id<MTLBuffer> vs_buf = mtlBufferOf(vs_c);
  id<MTLBuffer> o_buf = mtlBufferOf(out);
  const NSUInteger k_off =
      static_cast<NSUInteger>(k_c.storage_offset()) *
      static_cast<NSUInteger>(k_c.itemsize());
  const NSUInteger v_off =
      static_cast<NSUInteger>(v_c.storage_offset()) *
      static_cast<NSUInteger>(v_c.itemsize());

  const std::string kname =
      "fp8_kv_attention_fwd_" + scalarToMetalTypeString(qdt);
  id<MTLComputePipelineState> pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kname);

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:q_buf offset:0 atIndex:0];
      [encoder setBuffer:k_buf offset:k_off atIndex:1];
      [encoder setBuffer:v_buf offset:v_off atIndex:2];
      [encoder setBuffer:ks_buf offset:0 atIndex:3];
      [encoder setBuffer:vs_buf offset:0 atIndex:4];
      [encoder setBuffer:o_buf offset:0 atIndex:5];
      [encoder setBytes:&params length:sizeof(params) atIndex:6];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(Q),
                                                static_cast<NSUInteger>(H),
                                                static_cast<NSUInteger>(B))
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  return out;
}

TENSORPLAY_LIBRARY_IMPL(MPS, AttentionKernels) {
  m.impl("scaled_dot_product_attention", scaled_dot_product_attention_kernel);
  m.impl("scaled_dot_product_attention_backward", sdpa_backward_mps);
  m.impl("_scaled_dot_product_attention_with_lse", sdpa_with_lse_mps);
  m.impl("_scaled_dot_product_attention_backward_with_lse",
         sdpa_backward_with_lse_mps);
  m.impl("_flash_attention_forward", flash_attention_forward_mps);
  m.impl("_flash_attention_backward", flash_attention_backward_mps);
  m.impl("rotary_embedding", rotary_embedding_mps);
  m.impl("rotary_embedding_backward", rotary_embedding_backward_mps);
  m.impl("_transform_bias_rescale_qkv", transform_bias_rescale_qkv_mps);
  m.impl("_scaled_dot_product_attention_math", sdpa_math_mps);
  m.impl("_native_multi_head_attention", native_multi_head_attention_mps);
  m.impl("_transformer_encoder_layer_fwd", transformer_encoder_layer_fwd_mps);
  m.impl("_fused_sdp_choice", fused_sdp_choice_mps);
  m.impl("_fp8_kv_attention", fp8_kv_attention_mps);
}

} // namespace mps
} // namespace tensorplay
