#include "Tensor.h"
#include "Dispatcher.h"
#include "DType.h"
#include "Scalar.h"
#include "Exception.h"
#include "OperationUtils.h"
#include "OutWrite.h"
#include "Quantizer.h"
#include "QuantElementwise.h"
#include "QuantNormalization.h"
#include "QuantPacked.h"
#include "SizesAndStrides.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include "tensorplay/ops/TPXOpsGenerated.h"

#include <Metal/Metal.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tensorplay {
namespace mps {

// Defined in BlasKernels.mm.
Tensor mm_kernel(const Tensor& self, const Tensor& mat2);

// The bundled Metal shader library (Quantized.metal).
static inline MetalShaderLibrary& lib() {
  return MetalShaderLibrary::getBundledLibrary();
}

// ---------------------------------------------------------------------------
// Native Metal quantized kernels:
//   - Zero-sync per-tensor / per-channel affine quantize & dequantize
//   - Weight-only int8 and int4 (W4A16) SIMD-group GEMV and tiled
//     simdgroup_matrix GEMM
//   - FP8 _scaled_mm (E4M3FN / E5M2 / FNUZ, tensorwise / rowwise / blockwise)
//   - MXFP4 (E2M1 + E8M0) and NF4 (QLoRA 16-level codebook) pack/dequant/gemv
// ---------------------------------------------------------------------------

namespace {

// Host-mirror parameter structs matching Quantized.metal byte-for-byte.
struct QuantPerTensorParams {
  uint64_t numel;
  int64_t zero_point;
  int64_t qmin;
  int64_t qmax;
  float inv_scale;
  uint32_t pad0;
};

struct QuantPerChannelParams {
  uint64_t numel;
  uint64_t stride_on_axis;
  uint64_t channels;
  int64_t qmin;
  int64_t qmax;
};

struct DequantPerTensorParams {
  uint64_t numel;
  int64_t zero_point;
  float scale;
  uint32_t pad0;
};

struct DequantPerChannelParams {
  uint64_t numel;
  uint64_t stride_on_axis;
  uint64_t channels;
};

struct W4A16Params {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t group_shift;
  uint32_t split_sz;
  uint32_t flags;
  uint32_t num_groups;
  uint32_t pad1;
};

struct Fp8ScaledMmParams {
  uint64_t stride_a0;
  uint64_t stride_a1;
  uint64_t stride_b0;
  uint64_t stride_b1;
  uint64_t stride_sa0;
  uint64_t stride_sa1;
  uint64_t stride_sb0;
  uint64_t stride_sb1;
  uint64_t stride_out0;
  uint64_t stride_out1;
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t fmt_a;
  uint32_t fmt_b;
  uint32_t mode_a;
  uint32_t mode_b;
  uint32_t block_k;
  uint32_t block_mn;
  uint32_t has_bias;
  uint32_t has_scale_res;
  uint32_t flags;
};

struct Fp4PackParams {
  uint64_t num_blocks;
  uint32_t block_size;
  uint32_t pad0;
};

struct Fp4DequantParams {
  uint64_t num_bytes;
  uint64_t bytes_per_row;
  uint64_t blocks_per_row;
  uint32_t half_bs;
  uint32_t pad0;
};

struct Nf4MegaDequantParams {
  uint64_t num_bytes;
  uint64_t bytes_per_row;
  uint64_t blocks_per_row;
  uint64_t scaler_blocks_per_row;
  uint32_t half_bs;
  uint32_t scaler_block_size;
  uint32_t flags;
  uint32_t pad0;
};

struct Fp4GemvParams {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t block_size;
};

static_assert(sizeof(QuantPerTensorParams) == 40, "QuantPerTensorParams ABI mismatch");
static_assert(sizeof(QuantPerChannelParams) == 40, "QuantPerChannelParams ABI mismatch");
static_assert(sizeof(DequantPerTensorParams) == 24, "DequantPerTensorParams ABI mismatch");
static_assert(sizeof(DequantPerChannelParams) == 24, "DequantPerChannelParams ABI mismatch");
static_assert(sizeof(W4A16Params) == 32, "W4A16Params ABI mismatch");
static_assert(sizeof(Fp8ScaledMmParams) == 128, "Fp8ScaledMmParams ABI mismatch");
static_assert(sizeof(Fp4PackParams) == 16, "Fp4PackParams ABI mismatch");
static_assert(sizeof(Fp4DequantParams) == 32, "Fp4DequantParams ABI mismatch");
static_assert(sizeof(Nf4MegaDequantParams) == 48, "Nf4MegaDequantParams ABI mismatch");
static_assert(sizeof(Fp4GemvParams) == 16, "Fp4GemvParams ABI mismatch");

// Binds any MPS tensor's underlying MTLBuffer with its exact storage byte
// offset, avoiding copies for transposed or sliced views (including FP8).
inline void bind_raw_buffer(id<MTLComputeCommandEncoder> encoder,
                            const Tensor& t,
                            unsigned idx) {
  void* raw = t.impl()->storage().data();
  void* buf = getMTLBufferFromPointer(raw);
  if (!buf) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  const NSUInteger byte_offset =
      static_cast<NSUInteger>(t.storage_offset()) *
      static_cast<NSUInteger>(t.itemsize());
  [encoder setBuffer:(__bridge id<MTLBuffer>)buf offset:byte_offset atIndex:idx];
}

// Maps a quantized dtype to its underlying integer storage dtype.
DType underlying_storage(DType dtype) {
  switch (dtype) {
    case DType::QInt8:
      return DType::Int8;
    case DType::QUInt8:
      return DType::UInt8;
    case DType::QInt32:
      return DType::Int32;
    default:
      TP_THROW(TypeError, "unsupported quantized dtype ", toString(dtype));
  }
}

std::pair<int64_t, int64_t> quantized_range(DType dtype) {
  switch (dtype) {
    case DType::QInt8:
      return {-128, 127};
    case DType::QUInt8:
      return {0, 255};
    case DType::QInt32:
      return {std::numeric_limits<int32_t>::min(),
              std::numeric_limits<int32_t>::max()};
    default:
      TP_THROW(TypeError, "unsupported quantized dtype ", toString(dtype));
  }
}

uint32_t group_size_to_shift(int64_t qGroupSize) {
  switch (qGroupSize) {
    case 32:
      return 5u;
    case 64:
      return 6u;
    case 128:
      return 7u;
    case 256:
      return 8u;
    default:
      TP_THROW(ValueError,
               "qGroupSize must be 32, 64, 128 or 256, got ", qGroupSize);
  }
}

uint32_t select_gemv_m_tile(int64_t M) {
  if (M <= 1) return 1u;
  if (M <= 4) return 4u;
  return 8u;
}

int64_t ceil_div_i64(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

DType fp4_out_dtype_from_code(int64_t code) {
  if (code == 1) return DType::Float16;
  if (code == 2) return DType::BFloat16;
  return DType::Float32;
}

uint32_t fp8_format_code(DType dt) {
  switch (dt) {
    case DType::Float8_e4m3fn:
      return 0u;
    case DType::Float8_e5m2:
      return 1u;
    case DType::Float8_e4m3fnuz:
      return 2u;
    case DType::Float8_e5m2fnuz:
      return 3u;
    default:
      TP_THROW(TypeError, "_scaled_mm: unsupported float8 dtype ", toString(dt));
  }
}

std::string fp8_mm_out_suffix(DType dt) {
  switch (dt) {
    case DType::Float32:
      return "float";
    case DType::Float16:
      return "half";
    case DType::BFloat16:
      return "bfloat";
    case DType::Float8_e4m3fn:
      return "e4m3fn";
    case DType::Float8_e5m2:
      return "e5m2";
    default:
      TP_THROW(TypeError, "_scaled_mm: unsupported output dtype ", toString(dt));
  }
}

struct ResolvedFp8Scaling {
  uint32_t mode_a = 0; // 0=TensorWise, 1=RowWise, 2=Block1xB, 3=BlockBxB
  uint32_t mode_b = 0;
  uint32_t block_k = 128;
  uint32_t block_mn = 128;
};

ResolvedFp8Scaling resolve_fp8_scaling_modes(const Tensor& mat1,
                                             const Tensor& mat2,
                                             const Tensor& scale_a,
                                             const Tensor& scale_b) {
  TP_CHECK_VALUE(
      scale_a.dtype() == DType::Float32 && scale_b.dtype() == DType::Float32,
      "_scaled_mm: scale_a and scale_b must be float32, got ",
      toString(scale_a.dtype()), " and ", toString(scale_b.dtype()));

  if (scale_a.numel() == 1 && scale_b.numel() == 1) {
    return {0u, 0u, 128u, 128u};
  }

  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  const int64_t N = mat2.size(1);

  const bool a_rowwise =
      scale_a.dim() == 2 && scale_a.size(0) == M && scale_a.size(1) == 1;
  const bool b_rowwise =
      scale_b.dim() == 2 && scale_b.size(0) == 1 && scale_b.size(1) == N;
  if (a_rowwise && b_rowwise) {
    return {1u, 1u, 128u, 128u};
  }

  if (scale_a.dim() == 2 && scale_b.dim() == 2) {
    for (int blk : {128, 64, 32, 16, 256}) {
      const int64_t k_blocks = ceil_div_i64(K, blk);
      const int64_t m_blocks = ceil_div_i64(M, blk);
      const int64_t n_blocks = ceil_div_i64(N, blk);

      const bool a_1x = (scale_a.size(0) == M && scale_a.size(1) == k_blocks);
      const bool b_1x = (scale_b.size(0) == k_blocks && scale_b.size(1) == N);
      const bool a_2d = (scale_a.size(0) == m_blocks && scale_a.size(1) == k_blocks);
      const bool b_2d = (scale_b.size(0) == k_blocks && scale_b.size(1) == n_blocks);

      if (a_2d && b_1x) {
        return {3u, 2u, static_cast<uint32_t>(blk), static_cast<uint32_t>(blk)};
      }
      if (a_1x && b_2d) {
        return {2u, 3u, static_cast<uint32_t>(blk), static_cast<uint32_t>(blk)};
      }
      if (a_1x && b_1x) {
        return {2u, 2u, static_cast<uint32_t>(blk), static_cast<uint32_t>(blk)};
      }
      if (a_2d && b_2d) {
        return {3u, 3u, static_cast<uint32_t>(blk), static_cast<uint32_t>(blk)};
      }
    }
  }

  TP_THROW(ValueError,
           "_scaled_mm: unsupported scale shapes for operands (",
           M, "x", K, ") and (", K, "x", N, ")");
}

int w4a16_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    default: return -1;
  }
}

id<MTLComputePipelineState> get_w4a16_gemv_pso(uint32_t m_tile, DType dt) {
  const int dslot = w4a16_dtype_slot(dt);
  const int mslot = (m_tile == 1u) ? 0 : ((m_tile == 4u) ? 1 : 2);
  static id<MTLComputePipelineState> cache[3][3] = {
      {nil, nil, nil}, {nil, nil, nil}, {nil, nil, nil}};
  if (cache[mslot][dslot] == nil) {
    const std::string kname =
        "w4a16_gemv_" + std::to_string(m_tile) + "_" + scalarToMetalTypeString(dt);
    id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
    mpsRegisterPsoAccessMask((__bridge void*)pso, 0x1Fu, 0x20u);
    cache[mslot][dslot] = pso;
  }
  return cache[mslot][dslot];
}

id<MTLComputePipelineState> get_w4a16_gemv_fast32_pso(DType dt,
                                                      bool scales_ng) {
  const int dslot = w4a16_dtype_slot(dt);
  const int sslot = scales_ng ? 1 : 0;
  static id<MTLComputePipelineState> cache[2][3] = {
      {nil, nil, nil}, {nil, nil, nil}};
  static bool probed[2][3] = {{false, false, false}, {false, false, false}};
  if (!probed[sslot][dslot]) {
    if (dt == DType::Float16 || dt == DType::BFloat16) {
      const std::string kname =
          std::string(scales_ng ? "w4a16_gemv_1_fast32_ng_"
                                : "w4a16_gemv_1_fast32_gn_") +
          scalarToMetalTypeString(dt);
      if (lib().hasFunction(kname)) {
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        mpsRegisterPsoAccessMask((__bridge void*)pso, 0x1Fu, 0x20u);
        cache[sslot][dslot] = pso;
      }
    }
    probed[sslot][dslot] = true;
  }
  return cache[sslot][dslot];
}

id<MTLComputePipelineState> get_w4a16_gemv_fast_pso(DType dt) {
  const int dslot = w4a16_dtype_slot(dt);
  static id<MTLComputePipelineState> cache[3] = {nil, nil, nil};
  static bool probed[3] = {false, false, false};
  if (!probed[dslot]) {
    if (dt == DType::Float16 || dt == DType::BFloat16) {
      const std::string kname =
          "w4a16_gemv_1_fast_" + scalarToMetalTypeString(dt);
      if (lib().hasFunction(kname)) {
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        mpsRegisterPsoAccessMask((__bridge void*)pso, 0x1Fu, 0x20u);
        cache[dslot] = pso;
      }
    }
    probed[dslot] = true;
  }
  return cache[dslot];
}

// bm_slot: 0=64_64 (NSG=4, 128 threads), 1=128_64 (NSG=8, 256 threads)
id<MTLComputePipelineState> get_w4a16_gemm_nax_staged_pso(int bm_slot, DType dt) {
  const int dslot = w4a16_dtype_slot(dt);
  static id<MTLComputePipelineState> cache[2][3] = {
      {nil, nil, nil}, {nil, nil, nil}};
  static bool probed[2][3] = {
      {false, false, false}, {false, false, false}};
  if (!probed[bm_slot][dslot]) {
    static constexpr const char* kBmTag[2] = {"64_64_", "128_64_"};
    const std::string kname =
        std::string("w4a16_gemm_nax_staged_") + kBmTag[bm_slot] +
        scalarToMetalTypeString(dt);
    if (lib().hasFunction(kname)) {
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      mpsRegisterPsoAccessMask((__bridge void*)pso, 0x1Fu, 0x20u);
      cache[bm_slot][dslot] = pso;
    }
    probed[bm_slot][dslot] = true;
  }
  return cache[bm_slot][dslot];
}

// bm_slot: 0=32_64, 1=64_64, 2=128_64
id<MTLComputePipelineState> get_w4a16_gemm_mpp_pso(int bm_slot, DType dt) {
  const int dslot = w4a16_dtype_slot(dt);
  static id<MTLComputePipelineState> cache[3][3] = {
      {nil, nil, nil}, {nil, nil, nil}, {nil, nil, nil}};
  static bool probed[3][3] = {
      {false, false, false}, {false, false, false}, {false, false, false}};
  if (!probed[bm_slot][dslot]) {
    static constexpr const char* kBmTag[3] = {"32_64_", "64_64_", "128_64_"};
    const std::string kname =
        std::string("w4a16_gemm_mpp_") + kBmTag[bm_slot] +
        scalarToMetalTypeString(dt);
    if (lib().hasFunction(kname)) {
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      mpsRegisterPsoAccessMask((__bridge void*)pso, 0x1Fu, 0x20u);
      cache[bm_slot][dslot] = pso;
    }
    probed[bm_slot][dslot] = true;
  }
  return cache[bm_slot][dslot];
}

id<MTLComputePipelineState> get_w4a16_gemm_pso(DType dt) {
  const int dslot = w4a16_dtype_slot(dt);
  static id<MTLComputePipelineState> cache[3] = {nil, nil, nil};
  if (cache[dslot] == nil) {
    id<MTLComputePipelineState> pso =
        lib().getPipelineStateForFunc("w4a16_gemm_" + scalarToMetalTypeString(dt));
    mpsRegisterPsoAccessMask((__bridge void*)pso, 0x1Fu, 0x20u);
    cache[dslot] = pso;
  }
  return cache[dslot];
}

// Dispatches W4A16 zero-shift prescaled-x GEMV (M <= 8), Metal 4 MPP prefill
// GEMM (M > 8 on Neural Accelerator GPUs), or Metal 3.2 tiled simdgroup_matrix
// GEMM (M > 8 fallback). Supports interleaved [G, N, 2] or split [G, N]/[N, G]
// scales & zeros, optional symmetric zeros, canonical (q - z) * sc, and fused
// output bias epilogue.
Tensor dispatch_w4a16_mm(const Tensor& A_in,
                         const Tensor& B_in,
                         const Tensor& S_in,
                         const Tensor& Z_in,
                         int64_t M,
                         int64_t K,
                         int64_t N,
                         int64_t qGroupSize,
                         bool split_sz,
                         bool scales_ng = false,
                         bool no_zeros = false,
                         bool canonical_zp = false,
                         const std::optional<Tensor>& out_bias_opt = std::nullopt) {
  const DType input_dt = A_in.dtype();
  const uint32_t gshift = group_size_to_shift(qGroupSize);
  const int64_t num_groups = ceil_div_i64(K, qGroupSize);

  Tensor output({M, N}, input_dt, A_in.device());
  if (M == 0 || N == 0 || K == 0) {
    if (K == 0 && output.numel() > 0) {
      output.zero_();
    }
    return output;
  }

  auto fast_contig = [](const Tensor& t) -> Tensor {
    return (t.is_contiguous() && t.storage_offset() == 0)
               ? t
               : materializeForGraph(t);
  };
  Tensor A = fast_contig(A_in);
  Tensor B = fast_contig(B_in);
  Tensor S = (S_in.dtype() == input_dt) ? fast_contig(S_in)
                                        : materializeForGraph(S_in.to(input_dt));
  Tensor Z = (split_sz && !no_zeros)
                 ? ((Z_in.dtype() == input_dt)
                        ? fast_contig(Z_in)
                        : materializeForGraph(Z_in.to(input_dt)))
                 : S;
  const bool has_out_bias = out_bias_opt.has_value() && out_bias_opt->defined();
  Tensor bias_c = has_out_bias
                      ? ((out_bias_opt->dtype() == input_dt)
                             ? fast_contig(*out_bias_opt)
                             : materializeForGraph(out_bias_opt->to(input_dt)))
                      : S;

  const uint64_t a_byte_off =
      static_cast<uint64_t>(A.storage_offset()) * static_cast<uint64_t>(A.itemsize());
  const uint64_t b_byte_off =
      static_cast<uint64_t>(B.storage_offset()) * static_cast<uint64_t>(B.itemsize());
  const uint64_t s_byte_off =
      static_cast<uint64_t>(S.storage_offset()) * static_cast<uint64_t>(S.itemsize());
  const uint64_t z_byte_off =
      static_cast<uint64_t>(Z.storage_offset()) * static_cast<uint64_t>(Z.itemsize());
  const uint64_t a_row_bytes =
      static_cast<uint64_t>(K) * static_cast<uint64_t>(A.itemsize());
  const uint64_t b_row_bytes = static_cast<uint64_t>(K / 2);

  uint32_t flags = 0u;
  if (((b_byte_off & 7ull) == 0ull) && ((b_row_bytes & 7ull) == 0ull)) {
    flags |= 1u; // B 8-byte aligned per row
  }
  if (((b_byte_off & 15ull) == 0ull) && ((b_row_bytes & 15ull) == 0ull)) {
    flags |= 2u; // B 16-byte aligned per row
  }
  if (((a_byte_off & 15ull) == 0ull) && ((a_row_bytes & 15ull) == 0ull)) {
    flags |= 4u; // A 16-byte aligned per row
  }
  if (scales_ng) flags |= 8u;
  if (no_zeros) flags |= 16u;
  if (canonical_zp) flags |= 32u;
  if (has_out_bias) flags |= 64u;
  if (((s_byte_off & 15ull) == 0ull) && ((z_byte_off & 15ull) == 0ull) &&
      ((N & 3) == 0)) {
    flags |= 128u; // S & Z 4-element vector-aligned across [G, N] rows
  }

  W4A16Params params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      static_cast<uint32_t>(N),
      gshift,
      split_sz ? 1u : 0u,
      flags,
      static_cast<uint32_t>(num_groups),
      0u,
  };

  MPSStream* mpsStream = getCurrentMPSStream();
  const bool use_mpp = (M > 8) && has_mpp();

  id<MTLComputePipelineState> pso = nil;
  NSUInteger gx = 1;
  NSUInteger gy = 1;
  NSUInteger tg_threads = 64;

  if (M <= 8) {
    const bool use_fast =
        (M == 1) && (input_dt == DType::Float16 || input_dt == DType::BFloat16) &&
        ((N & 3) == 0) && ((K & 15) == 0) && ((flags & 5u) == 5u) &&
        split_sz && !no_zeros && !canonical_zp &&
        (scales_ng || ((flags & 128u) != 0u));
    bool is_fast32 = false;
    if (use_fast && ((K & 1023) == 0) && qGroupSize >= 32 &&
        ((flags & 6u) == 6u)) {
      pso = get_w4a16_gemv_fast32_pso(input_dt, scales_ng);
      is_fast32 = (pso != nil);
    }
    if (pso == nil && use_fast) {
      pso = get_w4a16_gemv_fast_pso(input_dt);
    }
    if (is_fast32) {
      gx = static_cast<NSUInteger>((N + 15) / 16);
      gy = 1;
      tg_threads = 128;
    } else if (pso != nil) {
      gx = static_cast<NSUInteger>((N + 7) / 8);
      gy = 1;
      tg_threads = 64;
    } else {
      const uint32_t m_tile = select_gemv_m_tile(M);
      pso = get_w4a16_gemv_pso(m_tile, input_dt);
      gx = static_cast<NSUInteger>((N + 7) / 8);
      gy = static_cast<NSUInteger>((M + static_cast<int64_t>(m_tile) - 1) /
                                   static_cast<int64_t>(m_tile));
      tg_threads = 64;
    }
  } else {
    id<MTLComputePipelineState> mpp_pso = nil;
    int64_t bm_mpp = 64;
    NSUInteger mpp_tg = 128;
    if (use_mpp) {
      if (!has_out_bias && M >= 64 && K >= 64 && ((K & 63) == 0) &&
          ((flags & 6u) == 6u) &&
          (input_dt == DType::Float16 || input_dt == DType::BFloat16)) {
        // Always prefer 128-thread BM=64, BN=64, BK=64 (16 KiB XOR-swizzled
        // Ws fits 2 concurrent TGs/core with zero register spill).
        mpp_pso = get_w4a16_gemm_nax_staged_pso(/*bm_slot=*/0, input_dt);
        if (mpp_pso != nil) {
          bm_mpp = 64;
          mpp_tg = 128;
        }
      }
      if (mpp_pso == nil && !has_out_bias && M >= 128 &&
          (input_dt == DType::Float16 || input_dt == DType::BFloat16)) {
        mpp_pso = get_w4a16_gemm_mpp_pso(/*bm_slot=*/2, input_dt);
        if (mpp_pso != nil) {
          bm_mpp = 128;
          mpp_tg = 256;
        }
      }
      if (mpp_pso == nil) {
        const int bm_slot = (M <= 32) ? 0 : 1;
        bm_mpp = (M <= 32) ? 32 : 64;
        mpp_tg = 128;
        mpp_pso = get_w4a16_gemm_mpp_pso(bm_slot, input_dt);
      }
    }
    if (mpp_pso != nil) {
      pso = mpp_pso;
      gx = static_cast<NSUInteger>((N + 63) / 64);
      gy = static_cast<NSUInteger>((M + bm_mpp - 1) / bm_mpp);
      tg_threads = mpp_tg;
    } else {
      pso = get_w4a16_gemm_pso(input_dt);
      gx = static_cast<NSUInteger>((N + 63) / 64);
      gy = static_cast<NSUInteger>((M + 63) / 64);
      tg_threads = 128;
    }
  }

  auto resolve_buf = [](const Tensor& t) -> id<MTLBuffer> {
    void* buf = getMTLBufferFromPointer(t.data_ptr());
    if (!buf) {
      TP_THROW(RuntimeError,
               "MPS tensor storage is not managed by the MPS allocator");
    }
    return (__bridge id<MTLBuffer>)buf;
  };
  id<MTLBuffer> a_buf = resolve_buf(A);
  id<MTLBuffer> b_buf = resolve_buf(B);
  id<MTLBuffer> s_buf = resolve_buf(S);
  id<MTLBuffer> z_buf = (split_sz && !no_zeros) ? resolve_buf(Z) : s_buf;
  id<MTLBuffer> bias_buf = has_out_bias ? resolve_buf(bias_c) : s_buf;
  id<MTLBuffer> out_buf = resolve_buf(output);

  {
    std::lock_guard<std::mutex> lock(mpsStream->mutex());
    id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_buf offset:0 atIndex:0];
    [enc setBuffer:b_buf offset:0 atIndex:1];
    [enc setBuffer:s_buf offset:0 atIndex:2];
    [enc setBuffer:z_buf offset:0 atIndex:3];
    [enc setBuffer:bias_buf offset:0 atIndex:4];
    [enc setBuffer:out_buf offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
  }
  return output;
}

// Validates and infers output feature count N across supported W4A16 weight
// layouts:
//   - 4-D Int32 packed layout [N/8, K/(16*innerKTiles), 32, innerKTiles/2]
//   - 2-D UInt8 packed layout [N, K/2]
//   - 2-D Int32 packed layout [N, K/8]
int64_t infer_w4a16_out_features(const Tensor& mat2, int64_t K, const char* op) {
  if (K % 2 != 0) {
    TP_THROW(ValueError, op, ": K must be even, got ", K);
  }
  if (mat2.dim() == 4 && mat2.dtype() == DType::Int32) {
    const int64_t N = mat2.size(0) * 8;
    const int64_t expected_bytes = N * (K / 2);
    if (mat2.numel() * 4 != expected_bytes) {
      TP_THROW(ValueError, op,
               ": 4-D int32 packed weight byte count does not match N*K/2");
    }
    return N;
  }
  if (mat2.dim() == 2 && mat2.dtype() == DType::UInt8) {
    if (mat2.size(1) != K / 2) {
      TP_THROW(ValueError, op,
               ": 2-D uint8 weight must have shape [N, K/2], got size(1)=",
               mat2.size(1), " for K=", K);
    }
    return mat2.size(0);
  }
  if (mat2.dim() == 2 && mat2.dtype() == DType::Int32) {
    if (K % 8 != 0 || mat2.size(1) != K / 8) {
      TP_THROW(ValueError, op,
               ": 2-D int32 weight requires K%8==0 and shape [N, K/8]");
    }
    return mat2.size(0);
  }
  TP_THROW(TypeError, op,
           ": expected packed weight as 4-D int32, 2-D [N, K/2] uint8, or "
           "2-D [N, K/8] int32");
}

} // namespace

// ---------------------------------------------------------------------------
// Weight-only INT8 packed matmul
// ---------------------------------------------------------------------------

Tensor weight_int8pack_mm_kernel(const Tensor& self, const Tensor& mat2,
                                  const Tensor& scales) {
  if (!self.device().is_mps() || !mat2.device().is_mps() ||
      !scales.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_weight_int8pack_mm(): tensors must be on the MPS device");
  }
  if (self.dim() != 2 || mat2.dim() != 2) {
    TP_THROW(RuntimeError,
             "_weight_int8pack_mm(): expected 2-D input and weight");
  }
  if (self.size(1) != mat2.size(1)) {
    TP_THROW(RuntimeError,
             "_weight_int8pack_mm(): weight size(1) must match input size(1)");
  }
  if (scales.dim() != 1 || scales.size(0) != mat2.size(0)) {
    TP_THROW(RuntimeError,
             "_weight_int8pack_mm(): scales must be 1-D with one entry per "
             "weight row");
  }
  const DType input_dt = self.dtype();
  if (input_dt != DType::Float32 && input_dt != DType::Float16 &&
      input_dt != DType::BFloat16) {
    TP_THROW(RuntimeError,
             "_weight_int8pack_mm(): input must be float16, bfloat16 or "
             "float32");
  }
  if (mat2.dtype() != DType::Int8 && mat2.dtype() != DType::QInt8) {
    TP_THROW(RuntimeError,
             "_weight_int8pack_mm(): weight must be an int8 tensor");
  }
  const int64_t M = self.size(0);
  const int64_t N = mat2.size(0);
  const int64_t K = self.size(1);
  Tensor output = Tensor({M, N}, input_dt, self.device());
  if (output.numel() == 0) {
    return output;
  }
  Tensor weight_raw =
      quantized::is_quantized(mat2) ? quantized::strip_quantizer(mat2) : mat2;
  if (N % 32 != 0 || K % 32 != 0) {
    Tensor B_f = weight_raw.to(input_dt).contiguous();
    Tensor B_t = B_f.transpose(0, 1);
    Tensor C = mm_kernel(self, B_t);
    Tensor S = scales.to(input_dt).view({1, N});
    return C * S;
  }
  Tensor A = materializeForGraph(self);
  Tensor B = materializeForGraph(weight_raw);
  Tensor S = (scales.dtype() == input_dt)
                 ? materializeForGraph(scales)
                 : materializeForGraph(scales.to(input_dt));

  MPSStream* mpsStream = getCurrentMPSStream();
  std::array<uint32_t, 3> sizes = {
      static_cast<uint32_t>(M), static_cast<uint32_t>(K),
      static_cast<uint32_t>(N)};
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      const std::string kernel = (M < 12)
          ? "int8pack_mv_" + scalarToMetalTypeString(input_dt)
          : "large_m_int8pack_mm_" + scalarToMetalTypeString(input_dt);
      id<MTLComputePipelineState> PSO =
          lib().getPipelineStateForFunc(kernel);
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, A, B, S, output, sizes);
      if (M < 12) {
        [computeEncoder setThreadgroupMemoryLength:32 atIndex:0];
        [computeEncoder dispatchThreadgroups:MTLSizeMake((N + 7) / 8, M, 1)
                       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else {
        [computeEncoder setThreadgroupMemoryLength:12288 atIndex:0];
        [computeEncoder dispatchThreadgroups:MTLSizeMake((M + 31) / 32,
                                                        (N + 63) / 64, 1)
                       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      mpsStream->endKernelCoalescing();
    }
  });
  return output;
}

// ---------------------------------------------------------------------------
// Weight-only INT4 (W4A16) packing and matmul
// ---------------------------------------------------------------------------

// Packs an int4 weight ([N, K/2] uint8 or [N, K] int32 codes in 0..15) into
// the 4-D int32 tensor consumed by _weight_int4pack_mm.
Tensor convert_weight_to_int4pack_kernel(const Tensor& in,
                                         int64_t innerKTiles) {
  if (in.dim() != 2) {
    TP_THROW(RuntimeError,
             "_convert_weight_to_int4pack(): expect weight to be 2D tensor");
  }
  if (innerKTiles != 2 && innerKTiles != 4 && innerKTiles != 8) {
    TP_THROW(RuntimeError,
             "_convert_weight_to_int4pack(): innerKTiles need to be 2, 4, or "
             "8, got ",
             innerKTiles);
  }
  if (!in.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_convert_weight_to_int4pack(): input must be on the MPS device");
  }
  const Tensor weight = materializeForGraph(in);
  const int64_t N = weight.size(0);

  if (weight.dtype() == DType::Int32) {
    const int64_t K = weight.size(1);
    if (K % (16 * innerKTiles) != 0 || N % 8 != 0) {
      TP_THROW(ValueError,
               "_convert_weight_to_int4pack(): N must be multiple of 8 and K "
               "must be multiple of 16 * innerKTiles");
    }
    Tensor weight_packed =
        Tensor::empty({N / 8, K / (16 * innerKTiles), 32, innerKTiles / 2},
                      DType::Int32, in.device());
    const uint64_t num_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K / 2);
    if (num_bytes == 0) return weight_packed;

    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso =
            lib().getPipelineStateForFunc("int32_codes_to_int4pack");
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, weight, weight_packed, num_bytes);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((num_bytes + 3) / 4));
        mpsStream->endKernelCoalescing();
      }
    });
    return weight_packed;
  }

  if (weight.dtype() != DType::UInt8) {
    TP_THROW(RuntimeError,
             "_convert_weight_to_int4pack(): expect weight to be uint8 or int32");
  }

  const int64_t Kdiv2 = weight.size(1);
  const int64_t K = Kdiv2 * 2;
  Tensor weight_packed =
      Tensor::empty({N / 8, K / (16 * innerKTiles), 32, innerKTiles / 2},
                    DType::Int32, in.device());
  if (weight_packed.numel() == 0) return weight_packed;

  MPSStream* mpsStream = getCurrentMPSStream();
  std::array<uint32_t, 2> sizes = {
      static_cast<uint32_t>(N), static_cast<uint32_t>(Kdiv2 / 4)};
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          lib().getPipelineStateForFunc("weight_to_int4pack");
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, weight, weight_packed, sizes);
      [computeEncoder dispatchThreads:MTLSizeMake(N, Kdiv2 / 4, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return weight_packed;
}

// Groupwise int4 packed matmul: C = A @ dequant(B)^T.
// Supports 4-D int32, 2-D [N, K/2] uint8, and 2-D [N, K/8] int32 weights.
// Uses multi-row SIMD-group GEMV for M <= 8 and tiled simdgroup_matrix GEMM
// for M > 8.
Tensor weight_int4pack_mm_kernel(const Tensor& self, const Tensor& mat2,
                                  int64_t qGroupSize,
                                  const Tensor& qScaleAndZeros) {
  if (!self.device().is_mps() || !mat2.device().is_mps() ||
      !qScaleAndZeros.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm(): tensors must be on the MPS device");
  }
  const DType input_dt = self.dtype();
  if (input_dt != DType::BFloat16 && input_dt != DType::Float16 &&
      input_dt != DType::Float32) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm(): expect A to be float16, bfloat16, or "
             "float32");
  }
  if (self.dim() != 2) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm(): expect A to be a 2D tensor");
  }
  if (qGroupSize != 32 && qGroupSize != 64 && qGroupSize != 128 &&
      qGroupSize != 256) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm(): expect qGroupSize to be 32, 64, 128 or "
             "256, got ",
             qGroupSize);
  }
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const int64_t N = infer_w4a16_out_features(mat2, K, "_weight_int4pack_mm()");
  const int64_t groups = ceil_div_i64(K, qGroupSize);
  if (qScaleAndZeros.dim() != 3 || qScaleAndZeros.size(0) != groups ||
      qScaleAndZeros.size(1) != N || qScaleAndZeros.size(2) != 2) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm(): expect qScaleAndZeros to be 3D tensor "
             "with shape [", groups, ", ", N, ", 2]");
  }
  return dispatch_w4a16_mm(
      self, mat2, qScaleAndZeros, qScaleAndZeros, M, K, N, qGroupSize,
      /*split_sz=*/false);
}

Tensor weight_int4pack_mm_with_scales_and_zeros_kernel(
    const Tensor& self,
    const Tensor& mat2,
    int64_t qGroupSize,
    const Tensor& qScale,
    const Tensor& qZeros) {
  if (!self.device().is_mps() || !mat2.device().is_mps() ||
      !qScale.device().is_mps() ||
      (qZeros.defined() && qZeros.numel() > 0 && !qZeros.device().is_mps())) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm_with_scales_and_zeros(): tensors must be on "
             "the MPS device");
  }
  const DType input_dt = self.dtype();
  if (input_dt != DType::BFloat16 && input_dt != DType::Float16 &&
      input_dt != DType::Float32) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm_with_scales_and_zeros(): expect A to be "
             "float16, bfloat16, or float32");
  }
  if (self.dim() != 2) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm_with_scales_and_zeros(): expect A to be 2D");
  }
  if (qGroupSize != 32 && qGroupSize != 64 && qGroupSize != 128 &&
      qGroupSize != 256) {
    TP_THROW(RuntimeError,
             "_weight_int4pack_mm_with_scales_and_zeros(): qGroupSize must be "
             "32, 64, 128 or 256, got ",
             qGroupSize);
  }
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const int64_t N = infer_w4a16_out_features(
      mat2, K, "_weight_int4pack_mm_with_scales_and_zeros()");
  const int64_t groups = ceil_div_i64(K, qGroupSize);
  const bool is_gn =
      qScale.dim() == 2 && qScale.size(0) == groups && qScale.size(1) == N;
  const bool is_ng =
      !is_gn && qScale.dim() == 2 && qScale.size(0) == N &&
      qScale.size(1) == groups;
  if (!is_gn && !is_ng) {
    TP_THROW(ValueError,
             "_weight_int4pack_mm_with_scales_and_zeros(): qScale must have "
             "shape [", groups, ", ", N, "] or [", N, ", ", groups, "]");
  }
  const bool no_zeros = !qZeros.defined() || qZeros.numel() == 0;
  if (!no_zeros) {
    if (qZeros.dim() != 2 || qZeros.size(0) != qScale.size(0) ||
        qZeros.size(1) != qScale.size(1)) {
      TP_THROW(ValueError,
               "_weight_int4pack_mm_with_scales_and_zeros(): qZeros shape must "
               "match qScale shape");
    }
  }
  const bool canonical_zp = !no_zeros && !isFloatingType(qZeros.dtype());
  return dispatch_w4a16_mm(
      self, mat2, qScale, qZeros, M, K, N, qGroupSize,
      /*split_sz=*/true,
      /*scales_ng=*/is_ng,
      /*no_zeros=*/no_zeros,
      /*canonical_zp=*/canonical_zp);
}

// ---------------------------------------------------------------------------
// Zero-sync per-tensor and per-channel affine quantize / dequantize
// ---------------------------------------------------------------------------

Tensor quantize_per_tensor_kernel(const Tensor& self, double scale,
                                   int64_t zero_point, DType dtype) {
  const DType in_dt = self.dtype();
  if (in_dt != DType::Float32 && in_dt != DType::Float16 &&
      in_dt != DType::BFloat16) {
    TP_THROW(TypeError,
             "quantize(): expected a float32/float16/bfloat16 tensor, got ",
             toString(in_dt));
  }
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "quantize(): input must be on the MPS device");
  }
  const std::vector<int64_t> shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const auto range = quantized_range(dtype);
  const DType storage_dt = underlying_storage(dtype);
  Tensor codes = Tensor::empty(shape, storage_dt, self.device());
  const int64_t numel = self.numel();

  if (numel > 0) {
    Tensor input = materializeForGraph(self);
    QuantPerTensorParams params{
        static_cast<uint64_t>(numel),
        zero_point,
        range.first,
        range.second,
        1.0f / static_cast<float>(scale),
        0u,
    };
    const std::string kname = "quantize_per_tensor_" +
        scalarToMetalTypeString(in_dt) + "_" +
        scalarToMetalTypeString(storage_dt);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, input, codes, params);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((numel + 3) / 4));
        mpsStream->endKernelCoalescing();
      }
    });
  }

  return quantized::make_qtensor(
      codes, make_per_tensor_affine_quantizer(scale, zero_point, dtype), dtype);
}

Tensor make_per_tensor_quantized_tensor_kernel(const Tensor& self,
                                               double scale,
                                               int64_t zero_point) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_make_per_tensor_quantized_tensor(): input must be on the MPS "
             "device");
  }
  const DType qdt = [&]() {
    switch (self.dtype()) {
      case DType::Int8:
        return DType::QInt8;
      case DType::UInt8:
        return DType::QUInt8;
      case DType::Int32:
        return DType::QInt32;
      default:
        TP_THROW(TypeError,
                 "_make_per_tensor_quantized_tensor(): expected an "
                 "Int8/UInt8/Int32 code tensor, got ",
                 toString(self.dtype()));
    }
  }();
  return quantized::make_qtensor(
      self.clone(), make_per_tensor_affine_quantizer(scale, zero_point, qdt),
      qdt);
}

Tensor quantize_per_channel_kernel(const Tensor& self, const Tensor& scales,
                                   const Tensor& zero_points, int64_t axis,
                                   DType dtype) {
  const DType in_dt = self.dtype();
  if (in_dt != DType::Float32 && in_dt != DType::Float16 &&
      in_dt != DType::BFloat16) {
    TP_THROW(TypeError,
             "quantize(): expected a float32/float16/bfloat16 tensor, got ",
             toString(in_dt));
  }
  if (!self.device().is_mps() || !scales.device().is_mps() ||
      !zero_points.device().is_mps()) {
    TP_THROW(RuntimeError,
             "quantize_per_channel(): tensors must be on the MPS device");
  }
  if (scales.dim() != 1 || zero_points.dim() != 1 ||
      scales.numel() != zero_points.numel()) {
    TP_THROW(ValueError,
             "quantize_per_channel(): scales and zero_points must be 1-D "
             "tensors with equal sizes");
  }
  if (axis < 0) axis += self.dim();
  if (axis < 0 || axis >= self.dim()) {
    TP_THROW(ValueError, "quantize_per_channel(): axis out of range");
  }
  const int64_t channels = scales.size(0);
  if (channels != self.size(axis)) {
    TP_THROW(ValueError,
             "quantize_per_channel(): scales size must match the quantized "
             "dimension");
  }

  const auto range = quantized_range(dtype);
  const DType storage_dt = underlying_storage(dtype);
  const std::vector<int64_t> shape =
      static_cast<std::vector<int64_t>>(self.shape());
  Tensor codes = Tensor::empty(shape, storage_dt, self.device());
  const int64_t numel = self.numel();

  if (numel > 0) {
    int64_t stride_on_axis = 1;
    for (int64_t d = axis + 1; d < self.dim(); ++d) {
      stride_on_axis *= self.size(d);
    }

    Tensor input = materializeForGraph(self);
    Tensor sc = (scales.dtype() == DType::Float32)
                    ? materializeForGraph(scales)
                    : materializeForGraph(scales.to(DType::Float32));
    const bool float_zp = isFloatingType(zero_points.dtype());
    Tensor zp = float_zp
                    ? ((zero_points.dtype() == DType::Float32)
                           ? materializeForGraph(zero_points)
                           : materializeForGraph(zero_points.to(DType::Float32)))
                    : ((zero_points.dtype() == DType::Int64)
                           ? materializeForGraph(zero_points)
                           : materializeForGraph(zero_points.to(DType::Int64)));

    QuantPerChannelParams params{
        static_cast<uint64_t>(numel),
        static_cast<uint64_t>(stride_on_axis),
        static_cast<uint64_t>(channels),
        range.first,
        range.second,
    };
    const std::string kname =
        std::string(float_zp ? "quantize_per_channel_fzp_"
                             : "quantize_per_channel_izp_") +
        scalarToMetalTypeString(in_dt) + "_" +
        scalarToMetalTypeString(storage_dt);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, input, sc, zp, codes, params);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((numel + 3) / 4));
        mpsStream->endKernelCoalescing();
      }
    });
  }

  return quantized::make_qtensor(
      codes, make_per_channel_affine_quantizer(scales, zero_points, axis, dtype),
      dtype);
}

Tensor make_per_channel_quantized_tensor_kernel(const Tensor& self,
                                                const Tensor& scale,
                                                const Tensor& zero_point,
                                                int64_t axis) {
  if (!self.device().is_mps() || !scale.device().is_mps() ||
      !zero_point.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_make_per_channel_quantized_tensor(): input must be on the MPS "
             "device");
  }
  if (scale.dim() != 1 || zero_point.shape() != scale.shape()) {
    TP_THROW(ValueError,
             "_make_per_channel_quantized_tensor(): scales/zero_points must "
             "be 1-D with equal sizes");
  }
  if (axis < 0) axis += self.dim();
  if (axis < 0 || axis >= self.dim()) {
    TP_THROW(ValueError,
             "_make_per_channel_quantized_tensor(): axis out of range");
  }
  if (scale.size(0) != self.size(axis)) {
    TP_THROW(ValueError,
             "_make_per_channel_quantized_tensor(): scales size must match "
             "the quantized dimension");
  }
  const DType qdt = [&]() {
    switch (self.dtype()) {
      case DType::Int8:
        return DType::QInt8;
      case DType::UInt8:
        return DType::QUInt8;
      case DType::Int32:
        return DType::QInt32;
      default:
        TP_THROW(TypeError,
                 "_make_per_channel_quantized_tensor(): expected an "
                 "Int8/UInt8/Int32 code tensor, got ",
                 toString(self.dtype()));
    }
  }();
  return quantized::make_qtensor(
      self.clone(),
      make_per_channel_affine_quantizer(scale, zero_point, axis, qdt), qdt);
}

// Zero-sync Metal dequantization for per-tensor and per-channel affine tensors.
Tensor dequantize_self_kernel(const Tensor& self) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "dequantize(): input must be on the MPS device");
  }
  if (!quantized::is_quantized(self)) {
    return self.to(DType::Float32);
  }
  const auto q = quantized::quantizer_of(self);
  const DType storage_dt = underlying_storage(self.dtype());
  const std::vector<int64_t> shape =
      static_cast<std::vector<int64_t>>(self.shape());
  Tensor out = Tensor::empty(shape, DType::Float32, self.device());
  const int64_t numel = self.numel();
  if (numel == 0) {
    return out;
  }

  Tensor input = materializeForGraph(quantized::strip_quantizer(self));
  MPSStream* mpsStream = getCurrentMPSStream();

  if (isPerTensorQScheme(q->qscheme())) {
    DequantPerTensorParams params{
        static_cast<uint64_t>(numel),
        q->zero_point(),
        static_cast<float>(q->scale()),
        0u,
    };
    const std::string kname = "dequantize_per_tensor_" +
        scalarToMetalTypeString(storage_dt) + "_float";
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, input, out, params);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((numel + 3) / 4));
        mpsStream->endKernelCoalescing();
      }
    });
    return out;
  }

  int64_t axis = q->axis();
  if (axis < 0) axis += self.dim();
  if (axis < 0 || axis >= self.dim()) {
    TP_THROW(ValueError, "dequantize(): quantized axis out of range");
  }
  int64_t stride_on_axis = 1;
  for (int64_t d = axis + 1; d < self.dim(); ++d) {
    stride_on_axis *= self.size(d);
  }
  const int64_t channels = self.size(axis);

  Tensor scales_src = q->scales();
  if (!scales_src.device().is_mps()) {
    scales_src = scales_src.to(self.device());
  }
  Tensor sc = (scales_src.dtype() == DType::Float32)
                  ? materializeForGraph(scales_src)
                  : materializeForGraph(scales_src.to(DType::Float32));

  Tensor zps_src = q->zero_points();
  if (!zps_src.device().is_mps()) {
    zps_src = zps_src.to(self.device());
  }
  const bool float_zp = isFloatingType(zps_src.dtype());
  Tensor zp = float_zp
                  ? ((zps_src.dtype() == DType::Float32)
                         ? materializeForGraph(zps_src)
                         : materializeForGraph(zps_src.to(DType::Float32)))
                  : ((zps_src.dtype() == DType::Int64)
                         ? materializeForGraph(zps_src)
                         : materializeForGraph(zps_src.to(DType::Int64)));

  DequantPerChannelParams params{
      static_cast<uint64_t>(numel),
      static_cast<uint64_t>(stride_on_axis),
      static_cast<uint64_t>(channels),
  };
  const std::string kname =
      std::string(float_zp ? "dequantize_per_channel_fzp_"
                           : "dequantize_per_channel_izp_") +
      scalarToMetalTypeString(storage_dt) + "_float";
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, input, sc, zp, out, params);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((numel + 3) / 4));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor int_repr_kernel(const Tensor& self) {
  quantized::require_quantized(self, "int_repr");
  return quantized::strip_quantizer(self).clone();
}

// ---------------------------------------------------------------------------
// Native Metal FP8 _scaled_mm / _scaled_mm.out
// ---------------------------------------------------------------------------

Tensor& scaled_mm_out_mps_kernel(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool use_fast_accum,
    Tensor& out) {
  // Native N-D x 2-D activation flattening (e.g. [B, S, K] @ [K, N] -> [B, S, N]).
  if (self.dim() >= 3 && mat2.dim() == 2) {
    const int64_t K = self.size(self.dim() - 1);
    const int64_t N = mat2.size(1);
    const int64_t M_total = (K == 0) ? 0 : (self.numel() / K);
    std::vector<int64_t> out_shape;
    out_shape.reserve(static_cast<size_t>(self.dim()));
    for (int64_t d = 0; d < self.dim() - 1; ++d) {
      out_shape.push_back(self.size(d));
    }
    out_shape.push_back(N);
    if (static_cast<std::vector<int64_t>>(out.shape()) != out_shape) {
      out.resize_(out_shape);
    }
    if (M_total == 0 || N == 0) {
      return out;
    }
    Tensor self_2d = (self.is_contiguous() ? self : materializeForGraph(self))
                         .view({M_total, K});
    Tensor sa_2d = scale_a;
    if (scale_a.numel() > 1 && scale_a.dim() == self.dim()) {
      const int64_t sa_last = scale_a.size(scale_a.dim() - 1);
      const int64_t sa_rows = (sa_last == 0) ? 0 : (scale_a.numel() / sa_last);
      sa_2d = (scale_a.is_contiguous() ? scale_a : materializeForGraph(scale_a))
                  .view({sa_rows, sa_last});
    }
    Tensor out_2d = out.is_contiguous()
                        ? out.view({M_total, N})
                        : Tensor::empty({M_total, N}, out.dtype(), out.device());
    scaled_mm_out_mps_kernel(self_2d, mat2, sa_2d, scale_b, bias, scale_result,
                             out_dtype, use_fast_accum, out_2d);
    if (!out.is_contiguous()) {
      out.copy_(out_2d.view(out_shape));
    }
    return out;
  }

  // Native batched 3-D x 3-D FP8 GEMM ([B, M, K] @ [B, K, N] -> [B, M, N]).
  if (self.dim() == 3 && mat2.dim() == 3) {
    const int64_t B1 = self.size(0);
    const int64_t B2 = mat2.size(0);
    TP_CHECK(B1 == B2 || B1 == 1 || B2 == 1,
             "_scaled_mm: 3-D batch dims must match or broadcast, got ", B1,
             " and ", B2);
    const int64_t B = std::max(B1, B2);
    const int64_t M = self.size(1);
    const int64_t N = mat2.size(2);
    const std::vector<int64_t> target_shape{B, M, N};
    if (static_cast<std::vector<int64_t>>(out.shape()) != target_shape) {
      out.resize_(target_shape);
    }
    if (B == 0 || M == 0 || N == 0) {
      return out;
    }
    for (int64_t b = 0; b < B; ++b) {
      Tensor a_b = self.select(0, (B1 == 1) ? 0 : b);
      Tensor b_b = mat2.select(0, (B2 == 1) ? 0 : b);
      Tensor sa_b = (scale_a.dim() == 3)
                        ? scale_a.select(0, (scale_a.size(0) == 1) ? 0 : b)
                        : scale_a;
      Tensor sb_b = (scale_b.dim() == 3)
                        ? scale_b.select(0, (scale_b.size(0) == 1) ? 0 : b)
                        : scale_b;
      Tensor out_b = out.select(0, b);
      scaled_mm_out_mps_kernel(a_b, b_b, sa_b, sb_b, bias, scale_result,
                               out_dtype, use_fast_accum, out_b);
    }
    return out;
  }

  TP_CHECK(self.dim() == 2, "_scaled_mm: mat1 must be a 2-D matrix, got ",
           self.dim(), "-D");
  TP_CHECK(mat2.dim() == 2, "_scaled_mm: mat2 must be a 2-D matrix, got ",
           mat2.dim(), "-D");
  TP_CHECK(self.size(1) == mat2.size(0),
           "_scaled_mm: mat1 and mat2 shapes cannot be multiplied (",
           self.size(0), "x", self.size(1), " and ",
           mat2.size(0), "x", mat2.size(1), ")");
  TP_CHECK_VALUE(
      isFloat8Type(self.dtype()) && isFloat8Type(mat2.dtype()),
      "_scaled_mm: mat1 and mat2 must be float8 types, got ",
      toString(self.dtype()), " and ", toString(mat2.dtype()));
  TP_CHECK_VALUE(
      !out_dtype.has_value() || *out_dtype == out.dtype(),
      "_scaled_mm: out_dtype must match output matrix dtype");
  TP_CHECK(
      !scale_result.has_value() ||
          (scale_result->numel() == 1 &&
           scale_result->dtype() == DType::Float32),
      "_scaled_mm: scale_result must be a single float32 element");
  TP_CHECK(
      !bias.has_value() || bias->numel() == mat2.size(1),
      "_scaled_mm: bias must have ", mat2.size(1), " elements");
  TP_CHECK(self.device().is_mps() && mat2.device().is_mps() &&
               scale_a.device().is_mps() && scale_b.device().is_mps() &&
               out.device().is_mps() &&
               (!bias.has_value() || bias->device().is_mps()) &&
               (!scale_result.has_value() || scale_result->device().is_mps()),
           "_scaled_mm: all tensors must reside on the MPS device");

  const ResolvedFp8Scaling sc =
      resolve_fp8_scaling_modes(self, mat2, scale_a, scale_b);

  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const int64_t N = mat2.size(1);
  const std::vector<int64_t> target_shape{M, N};
  if (static_cast<std::vector<int64_t>>(out.shape()) != target_shape) {
    out.resize_(target_shape);
  }
  if (M == 0 || N == 0) {
    return out;
  }

  Tensor bias_buf;
  const bool has_bias = bias.has_value() && bias->defined();
  if (has_bias) {
    bias_buf = (bias->dtype() == DType::Float32)
                   ? materializeForGraph(*bias)
                   : materializeForGraph(bias->to(DType::Float32));
  }
  Tensor sres_buf;
  const bool has_sres = isFloat8Type(out.dtype()) && scale_result.has_value() &&
                        scale_result->defined();
  if (has_sres) {
    sres_buf = materializeForGraph(*scale_result);
  }

  const Tensor& bias_bind = has_bias ? bias_buf : scale_a;
  const Tensor& sres_bind = has_sres ? sres_buf : scale_a;

  const uint64_t a_off = static_cast<uint64_t>(self.storage_offset());
  const uint64_t b_off = static_cast<uint64_t>(mat2.storage_offset());
  const uint64_t sa0 = static_cast<uint64_t>(self.stride(0));
  const uint64_t sa1 = static_cast<uint64_t>(self.stride(1));
  const uint64_t sb0 = static_cast<uint64_t>(mat2.stride(0));
  const uint64_t sb1 = static_cast<uint64_t>(mat2.stride(1));

  uint32_t fp8_flags = 0u;
  if (sa1 == 1ull) {
    if (((a_off & 3ull) == 0ull) && ((sa0 & 3ull) == 0ull)) fp8_flags |= 1u;
    if (((a_off & 15ull) == 0ull) && ((sa0 & 15ull) == 0ull)) fp8_flags |= 2u;
  }
  if (sb1 == 1ull) {
    if (((b_off & 3ull) == 0ull) && ((sb0 & 3ull) == 0ull)) fp8_flags |= 4u;
    if (((b_off & 7ull) == 0ull) && ((sb0 & 7ull) == 0ull)) fp8_flags |= 8u;
    if (((b_off & 15ull) == 0ull) && ((sb0 & 15ull) == 0ull)) fp8_flags |= 16u;
  } else if (sb0 == 1ull) {
    if (((b_off & 3ull) == 0ull) && ((sb1 & 3ull) == 0ull)) fp8_flags |= 4u;
    if (((b_off & 7ull) == 0ull) && ((sb1 & 7ull) == 0ull)) fp8_flags |= 8u;
    if (((b_off & 15ull) == 0ull) && ((sb1 & 15ull) == 0ull)) fp8_flags |= 16u;
  }

  Fp8ScaledMmParams params{
      sa0,
      sa1,
      sb0,
      sb1,
      static_cast<uint64_t>(scale_a.dim() >= 1 ? scale_a.stride(0) : 0),
      static_cast<uint64_t>(scale_a.dim() >= 2 ? scale_a.stride(1) : 0),
      static_cast<uint64_t>(scale_b.dim() >= 1 ? scale_b.stride(0) : 0),
      static_cast<uint64_t>(scale_b.dim() >= 2 ? scale_b.stride(1) : 0),
      static_cast<uint64_t>(out.stride(0)),
      static_cast<uint64_t>(out.stride(1)),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      static_cast<uint32_t>(N),
      fp8_format_code(self.dtype()),
      fp8_format_code(mat2.dtype()),
      sc.mode_a,
      sc.mode_b,
      sc.block_k,
      sc.block_mn,
      has_bias ? 1u : 0u,
      has_sres ? 1u : 0u,
      fp8_flags,
  };

  const std::string out_suffix = fp8_mm_out_suffix(out.dtype());
  const bool is_blockwise = (sc.mode_a >= 2u || sc.mode_b >= 2u);
  const bool use_gemv = (M <= 4);
  const bool b_row_major = (sb1 == 1ull);
  const bool b_col_major = (sb0 == 1ull && sb1 > 1ull);
  const bool use_mpp = (!use_gemv && !is_blockwise && has_mpp());

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      if (use_gemv) {
        if (b_row_major) {
          const uint32_t m_tile = (M <= 1) ? 1u : 4u;
          const std::string kname = "fp8_scaled_gemv_nn_" +
                                    std::to_string(m_tile) + "_" + out_suffix;
          id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
          [enc setComputePipelineState:pso];
          bind_raw_buffer(enc, self, 0);
          bind_raw_buffer(enc, mat2, 1);
          bind_raw_buffer(enc, scale_a, 2);
          bind_raw_buffer(enc, scale_b, 3);
          bind_raw_buffer(enc, bias_bind, 4);
          bind_raw_buffer(enc, sres_bind, 5);
          bind_raw_buffer(enc, out, 6);
          [enc setBytes:&params length:sizeof(params) atIndex:7];
          const NSUInteger gx = static_cast<NSUInteger>((N + 63) / 64);
          const NSUInteger gy =
              static_cast<NSUInteger>((M + static_cast<int64_t>(m_tile) - 1) /
                                      static_cast<int64_t>(m_tile));
          [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          const std::string kname = "fp8_scaled_gemv_nt_" + out_suffix;
          id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
          [enc setComputePipelineState:pso];
          bind_raw_buffer(enc, self, 0);
          bind_raw_buffer(enc, mat2, 1);
          bind_raw_buffer(enc, scale_a, 2);
          bind_raw_buffer(enc, scale_b, 3);
          bind_raw_buffer(enc, bias_bind, 4);
          bind_raw_buffer(enc, sres_bind, 5);
          bind_raw_buffer(enc, out, 6);
          [enc setBytes:&params length:sizeof(params) atIndex:7];
          const NSUInteger gx = static_cast<NSUInteger>((N + 15) / 16);
          const NSUInteger gy = static_cast<NSUInteger>((M + 3) / 4);
          [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else if (is_blockwise) {
        const std::string kname = "fp8_scaled_mm_blk_" + out_suffix;
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, self, 0);
        bind_raw_buffer(enc, mat2, 1);
        bind_raw_buffer(enc, scale_a, 2);
        bind_raw_buffer(enc, scale_b, 3);
        bind_raw_buffer(enc, bias_bind, 4);
        bind_raw_buffer(enc, sres_bind, 5);
        bind_raw_buffer(enc, out, 6);
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc setThreadgroupMemoryLength:16384 atIndex:0];
        const NSUInteger gx = static_cast<NSUInteger>((N + 63) / 64);
        const NSUInteger gy = static_cast<NSUInteger>((M + 31) / 32);
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        const std::string mpp_kname =
            std::string(b_col_major ? "fp8_scaled_mm_tr_mpp_nt_"
                                    : "fp8_scaled_mm_tr_mpp_nn_") +
            out_suffix;
        if (use_mpp && lib().hasFunction(mpp_kname)) {
          id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(mpp_kname);
          [enc setComputePipelineState:pso];
          bind_raw_buffer(enc, self, 0);
          bind_raw_buffer(enc, mat2, 1);
          bind_raw_buffer(enc, scale_a, 2);
          bind_raw_buffer(enc, scale_b, 3);
          bind_raw_buffer(enc, bias_bind, 4);
          bind_raw_buffer(enc, sres_bind, 5);
          bind_raw_buffer(enc, out, 6);
          [enc setBytes:&params length:sizeof(params) atIndex:7];
          [enc setThreadgroupMemoryLength:20480 atIndex:0];
          const NSUInteger gx = static_cast<NSUInteger>((N + 63) / 64);
          const NSUInteger gy = static_cast<NSUInteger>((M + 63) / 64);
          [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          const std::string kname = "fp8_scaled_mm_tr_" + out_suffix;
          id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
          [enc setComputePipelineState:pso];
          bind_raw_buffer(enc, self, 0);
          bind_raw_buffer(enc, mat2, 1);
          bind_raw_buffer(enc, scale_a, 2);
          bind_raw_buffer(enc, scale_b, 3);
          bind_raw_buffer(enc, bias_bind, 4);
          bind_raw_buffer(enc, sres_bind, 5);
          bind_raw_buffer(enc, out, 6);
          [enc setBytes:&params length:sizeof(params) atIndex:7];
          [enc setThreadgroupMemoryLength:16384 atIndex:0];
          const NSUInteger gx = static_cast<NSUInteger>((N + 63) / 64);
          const NSUInteger gy = static_cast<NSUInteger>((M + 63) / 64);
          [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      }
      mpsStream->endKernelCoalescing();
    }
  });

  return out;
}

Tensor scaled_mm_mps_kernel(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool use_fast_accum) {
  const DType resolved_out_dtype = out_dtype.value_or(self.dtype());
  std::vector<int64_t> out_shape;
  if (self.dim() >= 2 && mat2.dim() == 2) {
    out_shape.reserve(static_cast<size_t>(self.dim()));
    for (int64_t d = 0; d < self.dim() - 1; ++d) {
      out_shape.push_back(self.size(d));
    }
    out_shape.push_back(mat2.size(1));
  } else if (self.dim() == 3 && mat2.dim() == 3) {
    out_shape = {std::max(self.size(0), mat2.size(0)), self.size(1),
                 mat2.size(2)};
  } else {
    out_shape = {0};
  }
  Tensor out = Tensor::empty(out_shape, resolved_out_dtype, self.device());
  return scaled_mm_out_mps_kernel(
      self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
      use_fast_accum, out);
}

// ---------------------------------------------------------------------------
// Native Metal MXFP4 (_mxfp4_pack, _mxfp4_dequant, _mxfp4_gemv)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> mxfp4_pack_mps_kernel(const Tensor& weight,
                                                 int64_t block_size) {
  TP_CHECK(weight.dim() == 2 && weight.device().is_mps(),
           "_mxfp4_pack: expected 2-D MPS weight");
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
           "_mxfp4_pack: K must be a multiple of even block_size");

  const DType dt = (weight.dtype() == DType::Float16 ||
                    weight.dtype() == DType::BFloat16 ||
                    weight.dtype() == DType::Float32)
                       ? weight.dtype()
                       : DType::Float32;
  Tensor w = (weight.dtype() == dt)
                 ? materializeForGraph(weight)
                 : materializeForGraph(weight.to(dt));
  Tensor packed = Tensor::empty({N, K / 2}, DType::UInt8, w.device());
  Tensor e8m0 = Tensor::empty({N, K / block_size}, DType::UInt8, w.device());
  const int64_t num_blocks = N * (K / block_size);
  if (num_blocks == 0) {
    return {packed, e8m0};
  }

  Fp4PackParams params{
      static_cast<uint64_t>(num_blocks),
      static_cast<uint32_t>(block_size),
      0u,
  };
  const std::string kname = "mxfp4_pack_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, w, packed, e8m0, params);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_blocks));
      mpsStream->endKernelCoalescing();
    }
  });
  return {packed, e8m0};
}

Tensor mxfp4_dequant_mps_kernel(const Tensor& packed, const Tensor& e8m0,
                                int64_t block_size, int64_t out_dtype_code) {
  TP_CHECK(packed.dim() == 2 && e8m0.dim() == 2 &&
               packed.device().is_mps() && e8m0.device().is_mps(),
           "_mxfp4_dequant: expected 2-D MPS tensors");
  const int64_t N = packed.size(0);
  const int64_t K = packed.size(1) * 2;
  TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
           "_mxfp4_dequant: invalid block_size");

  const DType out_dt = fp4_out_dtype_from_code(out_dtype_code);
  Tensor out = Tensor::empty({N, K}, out_dt, packed.device());
  const int64_t num_bytes = N * (K / 2);
  if (num_bytes == 0) return out;

  Tensor pc = materializeForGraph(packed);
  Tensor sc = materializeForGraph(e8m0);
  Fp4DequantParams params{
      static_cast<uint64_t>(num_bytes),
      static_cast<uint64_t>(K / 2),
      static_cast<uint64_t>(K / block_size),
      static_cast<uint32_t>(block_size >> 1),
      0u,
  };
  const std::string kname = "mxfp4_dequant_" + scalarToMetalTypeString(out_dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, pc, sc, out, params);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((num_bytes + 3) / 4));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor mxfp4_gemv_mps_kernel(const Tensor& x, const Tensor& packed,
                             const Tensor& e8m0, int64_t block_size) {
  TP_CHECK(x.dim() == 2 && packed.dim() == 2 && e8m0.dim() == 2,
           "_mxfp4_gemv: expected 2-D tensors");
  TP_CHECK(x.device().is_mps() && packed.device().is_mps() &&
               e8m0.device().is_mps(),
           "_mxfp4_gemv: expected MPS tensors");
  const DType dt = x.dtype();
  TP_CHECK(dt == DType::BFloat16 || dt == DType::Float16 ||
               dt == DType::Float32,
           "_mxfp4_gemv: activation must be bfloat16, float16, or float32");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = packed.size(0);
  TP_CHECK(K == packed.size(1) * 2,
           "_mxfp4_gemv: K must match packed weight");
  TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
           "_mxfp4_gemv: block_size must be even and divide K");

  Tensor out = Tensor::empty({M, N}, dt, x.device());
  if (M == 0 || N == 0 || K == 0) {
    if (K == 0 && out.numel() > 0) out.zero_();
    return out;
  }

  Tensor xc = materializeForGraph(x);
  Tensor pc = materializeForGraph(packed);
  Tensor sc = materializeForGraph(e8m0);
  Fp4GemvParams params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(block_size),
  };
  const uint32_t m_tile = select_gemv_m_tile(M);
  const std::string kname = "mxfp4_gemv_" + std::to_string(m_tile) + "_" +
                            scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, xc, pc, sc, out, params);
      const NSUInteger gx = static_cast<NSUInteger>((N + 15) / 16);
      const NSUInteger gy =
          static_cast<NSUInteger>((M + static_cast<int64_t>(m_tile) - 1) /
                                  static_cast<int64_t>(m_tile));
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// Native Metal NF4 (_nf4_pack, _nf4_dequant, _nf4_gemv)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> nf4_pack_mps_kernel(const Tensor& weight,
                                                       int64_t block_size,
                                                       bool double_quant) {
  TP_CHECK(weight.dim() == 2 && weight.device().is_mps(),
           "_nf4_pack: expected 2-D MPS weight");
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
           "_nf4_pack: K must be a multiple of even block_size");

  const DType dt = (weight.dtype() == DType::Float16 ||
                    weight.dtype() == DType::BFloat16 ||
                    weight.dtype() == DType::Float32)
                       ? weight.dtype()
                       : DType::Float32;
  Tensor w = (weight.dtype() == dt)
                 ? materializeForGraph(weight)
                 : materializeForGraph(weight.to(dt));
  const int64_t blocks_per_row = K / block_size;
  const int64_t num_blocks = N * blocks_per_row;
  Tensor packed = Tensor::empty({N, K / 2}, DType::UInt8, w.device());
  Tensor raw_absmax = Tensor::empty({N, blocks_per_row}, DType::Float32, w.device());

  MPSStream* mpsStream = getCurrentMPSStream();
  if (num_blocks > 0) {
    Fp4PackParams params{
        static_cast<uint64_t>(num_blocks),
        static_cast<uint32_t>(block_size),
        0u,
    };
    const std::string kname = "nf4_pack_pass1_" + scalarToMetalTypeString(dt);
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, w, packed, raw_absmax, params);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_blocks));
        mpsStream->endKernelCoalescing();
      }
    });
  }

  if (double_quant) {
    Tensor s1_u8 = Tensor::empty({N, blocks_per_row}, DType::UInt8, w.device());
    Tensor s2 = Tensor::empty({N, 1}, DType::Float32, w.device());
    if (N > 0 && blocks_per_row > 0) {
      std::array<uint32_t, 2> dims = {
          static_cast<uint32_t>(N), static_cast<uint32_t>(blocks_per_row)};
      run_serialized(mpsStream->queue(), ^{
        @autoreleasepool {
          id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
          id<MTLComputePipelineState> pso =
              lib().getPipelineStateForFunc("nf4_double_quant_row_kernel");
          [enc setComputePipelineState:pso];
          mtl_setArgs(enc, raw_absmax, s1_u8, s2, dims);
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          mpsStream->endKernelCoalescing();
        }
      });
    }
    return {packed, s1_u8, s2};
  }

  Tensor empty_s2 = Tensor::empty({0}, DType::Float32, w.device());
  return {packed, raw_absmax, empty_s2};
}

Tensor nf4_dequant_mps_kernel(const Tensor& packed, const Tensor& scale,
                              const std::optional<Tensor>& zero_opt,
                              int64_t block_size, int64_t out_dtype_code) {
  TP_CHECK(packed.dim() == 2 && scale.dim() == 2 &&
               packed.device().is_mps() && scale.device().is_mps(),
           "_nf4_dequant: expected 2-D MPS tensors");
  const int64_t N = packed.size(0);
  const int64_t K = packed.size(1) * 2;
  TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
           "_nf4_dequant: invalid block_size");

  const DType out_dt = fp4_out_dtype_from_code(out_dtype_code);
  Tensor out = Tensor::empty({N, K}, out_dt, packed.device());
  const int64_t num_bytes = N * (K / 2);
  if (num_bytes == 0) return out;

  const bool is_dq =
      zero_opt.has_value() && zero_opt->defined() && zero_opt->numel() > 0;
  // Support canonical int8 double-quant (scale [N, n_blocks] int8 + qfactor
  // [N, n_scaler_blocks] float32) directly in nf4_dequant_mega_<dt>.
  if (scale.dtype() == DType::Int8) {
    const int64_t blocks_per_row = K / block_size;
    Tensor pc = materializeForGraph(packed);
    Tensor sc = materializeForGraph(scale);
    Tensor qf_c;
    int64_t scaler_blocks_per_row = blocks_per_row;
    int64_t scaler_block_size = 1;
    uint32_t mega_flags = 4u; // high_nibble_first
    if (is_dq) {
      TP_CHECK(zero_opt->device().is_mps() && zero_opt->dim() == 2 &&
                   zero_opt->size(0) == N && zero_opt->size(1) > 0 &&
                   (blocks_per_row % zero_opt->size(1)) == 0,
               "_nf4_dequant: invalid int8 double-quant factor shape");
      qf_c = (zero_opt->dtype() == DType::Float32)
                 ? materializeForGraph(*zero_opt)
                 : materializeForGraph(zero_opt->to(DType::Float32));
      scaler_blocks_per_row = qf_c.size(1);
      scaler_block_size = blocks_per_row / scaler_blocks_per_row;
      mega_flags |= 1u; // double_quant
    }
    Tensor zero_mean = Tensor::zeros({1}, DType::Float32, packed.device());
    const Tensor& qf_bind = is_dq ? qf_c : zero_mean;
    Nf4MegaDequantParams mparams{
        static_cast<uint64_t>(num_bytes),
        static_cast<uint64_t>(K / 2),
        static_cast<uint64_t>(blocks_per_row),
        static_cast<uint64_t>(scaler_blocks_per_row),
        static_cast<uint32_t>(block_size >> 1),
        static_cast<uint32_t>(scaler_block_size),
        mega_flags,
        0u,
    };
    const std::string kname =
        "nf4_dequant_mega_" + scalarToMetalTypeString(out_dt);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, pc, sc, qf_bind, zero_mean, zero_mean, out, mparams);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((num_bytes + 3) / 4));
      }
    });
    return out;
  }

  Tensor pc = materializeForGraph(packed);
  Tensor sc = is_dq
                  ? materializeForGraph(scale)
                  : ((scale.dtype() == DType::Float32)
                         ? materializeForGraph(scale)
                         : materializeForGraph(scale.to(DType::Float32)));
  Tensor s2_c;
  if (is_dq) {
    TP_CHECK(zero_opt->device().is_mps(),
             "_nf4_dequant: second-level scale must be on MPS");
    s2_c = (zero_opt->dtype() == DType::Float32)
               ? materializeForGraph(*zero_opt)
               : materializeForGraph(zero_opt->to(DType::Float32));
  }
  const Tensor& s2_bind = is_dq ? s2_c : sc;

  Fp4DequantParams params{
      static_cast<uint64_t>(num_bytes),
      static_cast<uint64_t>(K / 2),
      static_cast<uint64_t>(K / block_size),
      static_cast<uint32_t>(block_size >> 1),
      0u,
  };
  const std::string kname =
      std::string(is_dq ? "nf4_dequant_dq_" : "nf4_dequant_sq_") +
      scalarToMetalTypeString(out_dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, pc, sc, s2_bind, out, params);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>((num_bytes + 3) / 4));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor nf4_gemv_mps_kernel(const Tensor& x, const Tensor& packed,
                           const Tensor& scale,
                           const std::optional<Tensor>& zero_opt,
                           int64_t block_size) {
  TP_CHECK(x.dim() == 2 && packed.dim() == 2 && scale.dim() == 2,
           "_nf4_gemv: expected 2-D tensors");
  TP_CHECK(x.device().is_mps() && packed.device().is_mps() &&
               scale.device().is_mps(),
           "_nf4_gemv: expected MPS tensors");
  const DType dt = x.dtype();
  TP_CHECK(dt == DType::BFloat16 || dt == DType::Float16 ||
               dt == DType::Float32,
           "_nf4_gemv: activation must be bfloat16, float16, or float32");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = packed.size(0);
  TP_CHECK(K == packed.size(1) * 2,
           "_nf4_gemv: K must match packed weight");
  TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
           "_nf4_gemv: block_size must be even and divide K");

  Tensor out = Tensor::empty({M, N}, dt, x.device());
  if (M == 0 || N == 0 || K == 0) {
    if (K == 0 && out.numel() > 0) out.zero_();
    return out;
  }

  const bool is_dq =
      zero_opt.has_value() && zero_opt->defined() && zero_opt->numel() > 0;
  Tensor xc = materializeForGraph(x);
  Tensor pc = materializeForGraph(packed);
  Tensor sc = is_dq
                  ? materializeForGraph(scale)
                  : ((scale.dtype() == DType::Float32)
                         ? materializeForGraph(scale)
                         : materializeForGraph(scale.to(DType::Float32)));
  Tensor s2_c;
  if (is_dq) {
    TP_CHECK(zero_opt->device().is_mps(),
             "_nf4_gemv: second-level scale must be on MPS");
    s2_c = (zero_opt->dtype() == DType::Float32)
               ? materializeForGraph(*zero_opt)
               : materializeForGraph(zero_opt->to(DType::Float32));
  }
  const Tensor& s2_bind = is_dq ? s2_c : sc;

  Fp4GemvParams params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(block_size),
  };
  const uint32_t m_tile = select_gemv_m_tile(M);
  const std::string kname =
      std::string(is_dq ? "nf4_gemv_dq_" : "nf4_gemv_sq_") +
      std::to_string(m_tile) + "_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, xc, pc, sc, s2_bind, out, params);
      const NSUInteger gx = static_cast<NSUInteger>((N + 15) / 16);
      const NSUInteger gy =
          static_cast<NSUInteger>((M + static_cast<int64_t>(m_tile) - 1) /
                                  static_cast<int64_t>(m_tile));
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

bool is_quantized_kernel(const Tensor& self) {
  return quantized::is_quantized(self);
}

// ===========================================================================
// Extended Native Metal Quantization Suite
// ===========================================================================

namespace {

namespace qops = tensorplay::tpx::ops;

struct FakeQuantPerTensorParamsHost {
  uint64_t numel;
  int64_t zero_point;
  int64_t quant_min;
  int64_t quant_max;
  float scale;
  float inv_scale;
};

struct FakeQuantTensorParamsHost {
  uint64_t numel;
  int64_t quant_min;
  int64_t quant_max;
  uint32_t zp_is_float;
  uint32_t pad0;
};

struct FakeQuantPerChannelParamsHost {
  uint64_t numel;
  uint64_t stride_on_axis;
  uint64_t channels;
  int64_t quant_min;
  int64_t quant_max;
  uint32_t zp_is_float;
  uint32_t pad0;
};

struct FakeQuantLearnableBwdParamsHost {
  uint64_t numel;
  uint64_t stride_on_axis;
  uint64_t channels;
  int64_t quant_min;
  int64_t quant_max;
  float scale;
  float zero_point;
  float grad_factor;
  uint32_t pad0;
};

struct MovingAvgParamsHost {
  uint64_t size;
  float avg_const;
  uint32_t pad0;
};

struct ChooseQParamsParamsHost {
  uint64_t size;
  int64_t qmin;
  int64_t qmax;
  uint32_t preserve_sparsity;
  uint32_t pad0;
};

struct AffineGridParamsHost {
  uint32_t dim;
  uint32_t has_zero;
  uint32_t scale_stride;
  uint32_t zero_stride;
  uint32_t bits_or_fmt;
  float max_value;
  float lb;
  float ub;
  uint64_t numel;
  uint64_t num_blocks;
  int64_t quant_min;
  int64_t quant_max;
  int64_t sizes[16];
  int64_t blocks[16];
  int64_t block_stride[16];
  int64_t size_stride[16];
};

struct RowwiseQuantParamsHost {
  uint32_t M;
  uint32_t K;
  int32_t quant_min;
  int32_t quant_max;
  float eps;
  float scale_divisor;
  uint32_t mode;
  uint32_t pad0;
};

struct Int8RescaleParamsHost {
  uint32_t M;
  uint32_t N;
  uint32_t has_bias;
  uint32_t pad0;
};

struct Mxfp8DequantParamsHost {
  uint64_t num_elems;
  uint32_t block_size;
  uint32_t pad0;
};

struct WeightFp8DequantParamsHost {
  uint32_t N;
  uint32_t K;
  uint32_t per_row;
  uint32_t fmt;
};

struct DynQuant4BitParamsHost {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t block_size;
  uint32_t has_bias;
  uint32_t pad0;
};

struct QuantBinaryParamsHost {
  uint64_t numel;
  uint32_t rank;
  uint32_t op;
  uint32_t relu;
  float a_scale;
  float b_scale;
  float inv_out_scale;
  int64_t a_zp;
  int64_t b_zp;
  int64_t out_zp;
  int64_t dims[16];
  int64_t a_strides[16];
  int64_t b_strides[16];
};

struct QuantActivationParamsHost {
  uint64_t numel;
  int64_t in_zp;
  int64_t out_zp;
  int64_t code_lo;
  int64_t code_hi;
  float in_scale;
  float inv_out_scale;
  int32_t op;
  float slope;
  float alpha;
  float coeff;
  float in_coeff;
};

struct QuantScalarParamsHost {
  uint64_t numel;
  int64_t delta;
  int64_t xz;
  int64_t yz;
  int64_t sum_bounds;
  float multiplier;
  int32_t mode;
  uint32_t relu;
  uint32_t pad0;
};

struct QuantCatParamsHost {
  uint64_t total;
  uint64_t seg_inner;
  uint64_t concat_inner;
  uint64_t offset_inner;
  int64_t in_zp;
  int64_t out_zp;
  float in_scale;
  float inv_out_scale;
  uint32_t same_qparams;
  uint32_t relu;
};

struct QuantLinearParamsHost {
  uint64_t total;
  uint64_t K;
  uint64_t N;
  int64_t input_zp;
  int64_t out_zp;
  float input_scale;
  float inv_out_scale;
};

struct QuantDynRowParamsHost {
  uint64_t M;
  uint64_t K;
};

struct QuantConvParamsHost {
  uint64_t total;
  uint32_t C;
  uint32_t D;
  uint32_t H;
  uint32_t W;
  uint32_t M;
  uint32_t Cg;
  uint32_t kD;
  uint32_t kH;
  uint32_t kW;
  uint32_t OD;
  uint32_t OH;
  uint32_t OW;
  uint32_t groups;
  int32_t sD;
  int32_t sH;
  int32_t sW;
  int32_t pD;
  int32_t pH;
  int32_t pW;
  int32_t dD;
  int32_t dH;
  int32_t dW;
  uint32_t has_bias;
  int64_t in_zp;
  int64_t w_zp;
  int64_t out_zp;
  float prod_scale;
  float inv_out_scale;
};

struct QuantPoolNDParamsHost {
  uint64_t total;
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t kD;
  uint32_t kH;
  uint32_t kW;
  uint32_t sD;
  uint32_t sH;
  uint32_t sW;
  uint32_t pD;
  uint32_t pH;
  uint32_t pW;
  uint32_t dD;
  uint32_t dH;
  uint32_t dW;
  uint32_t mode;
  uint32_t include_pad;
  int32_t divisor_override;
  int64_t zp;
};

struct QuantBatchNormParamsHost {
  uint64_t total;
  uint64_t channels;
  uint64_t spatial;
  int64_t in_zp;
  int64_t out_zp;
  float in_scale;
  float out_scale;
  float eps;
  uint32_t relu;
  uint32_t pad0;
};

struct QuantNormGroupParamsHost {
  uint64_t groups;
  uint64_t elements;
  uint64_t channels;
  uint64_t channel_groups;
  uint32_t affine_per_channel;
  uint32_t has_weight;
  uint32_t has_bias;
  float eps;
  float x_scale;
  float inv_y_scale;
  int64_t x_zp;
  int64_t y_zp;
};

struct QuantSoftmaxParamsHost {
  uint64_t num_rows;
  uint64_t width;
  uint64_t inner;
  int64_t out_zp;
  float in_scale;
  float inv_out_scale;
};

struct QuantMatmulParamsHost {
  uint64_t total;
  uint64_t M;
  uint64_t N;
  uint64_t K;
  int64_t az;
  int64_t bz;
  int64_t yz;
  float factor;
  uint32_t batch_rank;
  int64_t batch_dims[16];
  int64_t a_bstrides[16];
  int64_t b_bstrides[16];
};

struct QuantPackWeightParamsHost {
  uint64_t N;
  uint64_t K;
  uint64_t padded_K;
};

struct QuantPackedRunParamsHost {
  uint64_t groups;
  uint64_t channels;
  uint64_t outputs;
  uint64_t rows;
  uint64_t spatial;
  uint64_t input_spatial;
  uint64_t kernel_elements;
  uint64_t K;
  uint64_t padded_K;
  uint32_t rank;
  uint32_t linear;
  int32_t in_sz[3];
  int32_t out_sz[3];
  int32_t k_sz[3];
  int32_t stride[3];
  int32_t padding[3];
  int32_t dilation[3];
  int64_t xz;
  int64_t yz;
  float xs;
  float inv_ys;
  uint32_t has_bias;
  uint32_t relu;
  uint32_t activation;
  float neg_slope;
  uint32_t has_residual;
  uint32_t residual_unsigned;
  int64_t residual_zp;
  float residual_scale;
  int32_t shift;
  uint32_t output_float;
};

static_assert(sizeof(FakeQuantPerTensorParamsHost) == 40, "ABI mismatch");
static_assert(sizeof(FakeQuantTensorParamsHost) == 32, "ABI mismatch");
static_assert(sizeof(FakeQuantPerChannelParamsHost) == 48, "ABI mismatch");
static_assert(sizeof(FakeQuantLearnableBwdParamsHost) == 56, "ABI mismatch");
static_assert(sizeof(MovingAvgParamsHost) == 16, "ABI mismatch");
static_assert(sizeof(ChooseQParamsParamsHost) == 32, "ABI mismatch");
static_assert(sizeof(RowwiseQuantParamsHost) == 32, "ABI mismatch");
static_assert(sizeof(Int8RescaleParamsHost) == 16, "ABI mismatch");
static_assert(sizeof(Mxfp8DequantParamsHost) == 16, "ABI mismatch");
static_assert(sizeof(WeightFp8DequantParamsHost) == 16, "ABI mismatch");
static_assert(sizeof(DynQuant4BitParamsHost) == 24, "ABI mismatch");
static_assert(sizeof(QuantLinearParamsHost) == 48, "ABI mismatch");
static_assert(sizeof(QuantDynRowParamsHost) == 16, "ABI mismatch");
static_assert(sizeof(QuantBatchNormParamsHost) == 64, "ABI mismatch");
static_assert(sizeof(QuantSoftmaxParamsHost) == 40, "ABI mismatch");
static_assert(sizeof(QuantPackWeightParamsHost) == 24, "ABI mismatch");

inline std::string qstorage_metal_suffix(DType qdt) {
  switch (qdt) {
    case DType::QInt8:
      return "char";
    case DType::QUInt8:
      return "uchar";
    case DType::QInt32:
      return "int";
    default:
      TP_THROW(TypeError, "unsupported quantized storage dtype ", toString(qdt));
  }
}

inline std::pair<int64_t, int64_t> quantized_bounds_ext(DType dtype) {
  switch (dtype) {
    case DType::QInt8:
      return {-128, 127};
    case DType::QUInt8:
      return {0, 255};
    case DType::QInt32:
      return {std::numeric_limits<int32_t>::min(),
              std::numeric_limits<int32_t>::max()};
    case DType::QUInt2x4:
      return {0, 3};
    case DType::QUInt4x2:
      return {0, 15};
    case DType::QUInt1x8:
      return {0, 1};
    default:
      TP_THROW(TypeError, "unsupported quantized dtype ", toString(dtype));
  }
}

inline double read_unified_scalar_f64(const Tensor& t) {
  Tensor c = (t.dtype() == DType::Float32)
                 ? materializeForGraph(t)
                 : materializeForGraph(t.to(DType::Float32));
  synchronizeHostAccess();
  void* buf = getMTLBufferFromPointer(c.impl()->storage().data());
  TP_CHECK(buf != nullptr, "MPS tensor storage not backed by MTLBuffer");
  const auto* ptr =
      static_cast<const float*>([(__bridge id<MTLBuffer>)buf contents]) +
      c.storage_offset();
  return static_cast<double>(ptr[0]);
}

inline int64_t read_unified_scalar_i64(const Tensor& t) {
  Tensor c = (t.dtype() == DType::Int64)
                 ? materializeForGraph(t)
                 : materializeForGraph(t.to(DType::Int64));
  synchronizeHostAccess();
  void* buf = getMTLBufferFromPointer(c.impl()->storage().data());
  TP_CHECK(buf != nullptr, "MPS tensor storage not backed by MTLBuffer");
  const auto* ptr =
      static_cast<const int64_t*>([(__bridge id<MTLBuffer>)buf contents]) +
      c.storage_offset();
  return ptr[0];
}

inline Tensor& write_qout(Tensor& out, const Tensor& val) {
  if (quantized::is_quantized(val)) {
    const auto shape = static_cast<std::vector<int64_t>>(val.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != shape) {
      qops::resize_(out, shape);
    }
    if (val.numel() > 0) {
      quantized::strip_quantizer(out).copy_(quantized::strip_quantizer(val));
    }
    out.impl()->set_quantizer(val.impl()->quantizer());
    return out;
  }
  return write_out(out, val);
}

inline Tensor empty_quantized_codes_mps(
    const std::vector<int64_t>& size,
    DType dtype,
    const Device& device,
    std::optional<int64_t> memory_format) {
  Tensor allocation(size, dtype, device);
  Tensor codes(allocation.impl()->storage(), size, allocation.strides(),
               underlying_storage_type(dtype), 0);
  const MemoryFormat format = static_cast<MemoryFormat>(
      memory_format.value_or(static_cast<int64_t>(MemoryFormat::Contiguous)));
  if (format == MemoryFormat::ChannelsLast ||
      format == MemoryFormat::ChannelsLast3d) {
    return codes.as_strided(size, get_channels_last_strides(size), 0);
  }
  return codes;
}

inline void check_mps_float_input(const Tensor& self, const char* op) {
  if (!isFloatingType(self.dtype())) {
    TP_THROW(TypeError, std::string(op) +
                            ": expected a floating point tensor, got " +
                            toString(self.dtype()));
  }
}

struct HostQParams {
  double scale;
  int64_t zero_point;
};

constexpr double kSmallScaleThresholdMps = 6.1e-5;

inline HostQParams choose_qparams_host_mps(double min_val,
                                           double max_val,
                                           int64_t qmin,
                                           int64_t qmax,
                                           bool preserve_sparsity) {
  TP_CHECK(min_val <= max_val, "choose qparams: min must be <= max");
  if (min_val < 0.0 && max_val > 0.0 && preserve_sparsity) {
    const int64_t sym_qmin = -((qmax - qmin) / 2 + 1);
    const int64_t sym_qmax = (qmax - qmin) / 2;
    const double max_scale = std::max(
        std::fabs(min_val / static_cast<double>(sym_qmin)),
        std::fabs(max_val / static_cast<double>(sym_qmax)));
    min_val = max_scale * static_cast<double>(sym_qmin);
    max_val = max_scale * static_cast<double>(sym_qmax);
  }
  min_val = std::min<double>(min_val, 0.0);
  max_val = std::max<double>(max_val, 0.0);
  TP_CHECK(qmin < qmax, "choose qparams: qmin must be < qmax");
  double scale = (max_val - min_val) / static_cast<double>(qmax - qmin);
  if (static_cast<float>(scale) == 0.0f ||
      std::isinf(1.0f / static_cast<float>(scale))) {
    scale = 0.1;
  }
  if (scale < kSmallScaleThresholdMps) {
    const double org_scale = scale;
    scale = kSmallScaleThresholdMps;
    if (min_val == 0.0) {
      max_val = kSmallScaleThresholdMps * static_cast<double>(qmax - qmin);
    } else if (max_val == 0.0) {
      min_val = -kSmallScaleThresholdMps * static_cast<double>(qmax - qmin);
    } else {
      const double amplifier = kSmallScaleThresholdMps / org_scale;
      min_val *= amplifier;
      max_val *= amplifier;
    }
  }
  const double zp_from_min = static_cast<double>(qmin) - min_val / scale;
  const double zp_from_max = static_cast<double>(qmax) - max_val / scale;
  const double err_min =
      std::abs(static_cast<double>(qmin)) - std::abs(min_val / scale);
  const double err_max =
      std::abs(static_cast<double>(qmax)) - std::abs(max_val / scale);
  double initial_zp = (err_min < err_max) ? zp_from_min : zp_from_max;
  if (min_val < 0.0 && max_val > 0.0 && preserve_sparsity) {
    initial_zp = static_cast<double>(qmin + qmax) / 2.0;
  }
  int64_t nudged = 0;
  if (initial_zp < static_cast<double>(qmin)) {
    nudged = qmin;
  } else if (initial_zp > static_cast<double>(qmax)) {
    nudged = qmax;
  } else {
    nudged = static_cast<int64_t>(std::nearbyint(initial_zp));
  }
  return {scale, nudged};
}

inline std::vector<int64_t> quant_broadcast_shape(
    const std::vector<int64_t>& a,
    const std::vector<int64_t>& b) {
  std::vector<int64_t> out(std::max(a.size(), b.size()), 1);
  TP_CHECK(out.size() <= 16, "quantized broadcast rank exceeds 16");
  for (size_t i = 0; i < out.size(); ++i) {
    const int64_t av = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int64_t bv = i < b.size() ? b[b.size() - 1 - i] : 1;
    TP_CHECK(av == bv || av == 1 || bv == 1,
             "quantized operands cannot broadcast");
    out[out.size() - 1 - i] = (av == 1) ? bv : av;
  }
  return out;
}

inline float fp8_max_value_mps(DType dt) {
  switch (dt) {
    case DType::Float8_e4m3fn:
      return 448.0f;
    case DType::Float8_e4m3fnuz:
      return 240.0f;
    case DType::Float8_e5m2:
      return 57344.0f;
    case DType::Float8_e5m2fnuz:
      return 57344.0f;
    default:
      TP_THROW(TypeError, "expected float8 dtype, got ", toString(dt));
  }
}

inline AffineGridParamsHost build_affine_grid_params(
    const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& block_size,
    std::vector<int64_t>& blocks_per_dim_out) {
  const int64_t dim = static_cast<int64_t>(sizes.size());
  TP_CHECK(dim <= 16, "quantize_affine on MPS supports rank <= 16");
  AffineGridParamsHost p{};
  p.dim = static_cast<uint32_t>(dim);
  blocks_per_dim_out.resize(static_cast<size_t>(dim));
  int64_t stride = 1;
  for (int64_t d = dim - 1; d >= 0; --d) {
    p.sizes[d] = sizes[static_cast<size_t>(d)];
    p.size_stride[d] = stride;
    stride *= sizes[static_cast<size_t>(d)];
  }
  int64_t blocks_after = 1;
  int64_t num_blocks = 1;
  for (int64_t d = dim - 1; d >= 0; --d) {
    const int64_t b = std::min<int64_t>(
        block_size[static_cast<size_t>(d)], sizes[static_cast<size_t>(d)]);
    p.blocks[d] = (b > 0) ? b : 1;
    const int64_t bpd = (sizes[static_cast<size_t>(d)] + p.blocks[d] - 1) / p.blocks[d];
    blocks_per_dim_out[static_cast<size_t>(d)] = bpd;
    p.block_stride[d] = blocks_after;
    blocks_after *= bpd;
    num_blocks *= bpd;
  }
  p.numel = static_cast<uint64_t>(stride);
  p.num_blocks = static_cast<uint64_t>(num_blocks);
  return p;
}

inline std::vector<int64_t> fp8_scale_block_size_mps(
    const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& scale_sizes,
    const char* op) {
  std::vector<int64_t> bs(sizes.size());
  for (size_t d = 0; d < sizes.size(); ++d) {
    if (scale_sizes[d] == 1) {
      bs[d] = sizes[d];
    } else {
      if (sizes[d] % scale_sizes[d] != 0) {
        TP_THROW(ValueError, op,
                 ": input size must be divisible by scale size");
      }
      bs[d] = sizes[d] / scale_sizes[d];
    }
  }
  return bs;
}

inline std::vector<int64_t> qpool_expand_param(
    const std::vector<int64_t>& v, int rank, int64_t fallback) {
  if (v.empty()) return std::vector<int64_t>(static_cast<size_t>(rank), fallback);
  if (v.size() == 1) return std::vector<int64_t>(static_cast<size_t>(rank), v[0]);
  TP_CHECK(static_cast<int>(v.size()) == rank,
           "quantized pooling spatial parameter rank mismatch");
  return v;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Metadata, Empty Quantized & .out Variants
// ---------------------------------------------------------------------------

int64_t qscheme_mps_kernel(const Tensor& self) {
  quantized::require_quantized(self, "qscheme");
  return static_cast<int64_t>(quantized::quantizer_of(self)->qscheme());
}

double q_scale_mps_kernel(const Tensor& self) {
  return quantized::q_scale(self);
}

int64_t q_zero_point_mps_kernel(const Tensor& self) {
  return quantized::q_zero_point(self);
}

Tensor q_per_channel_scales_mps_kernel(const Tensor& self) {
  return quantized::q_per_channel_scales(self);
}

Tensor& q_per_channel_scales_out_mps_kernel(const Tensor& self, Tensor& out) {
  return write_out(out, quantized::q_per_channel_scales(self));
}

Tensor q_per_channel_zero_points_mps_kernel(const Tensor& self) {
  return quantized::q_per_channel_zero_points(self);
}

Tensor& q_per_channel_zero_points_out_mps_kernel(const Tensor& self,
                                                 Tensor& out) {
  return write_out(out, quantized::q_per_channel_zero_points(self));
}

int64_t q_per_channel_axis_mps_kernel(const Tensor& self) {
  return quantized::q_per_channel_axis(self);
}

Tensor empty_affine_quantized_mps_kernel(
    const std::vector<int64_t>& size,
    std::optional<DType> dtype,
    std::optional<int64_t> layout,
    std::optional<Device> device,
    std::optional<bool> pin_memory,
    double scale,
    int64_t zero_point,
    std::optional<int64_t> memory_format) {
  if (layout.has_value() && *layout != 5) {
    TP_THROW(NotImplementedError,
             "_empty_affine_quantized supports strided layout only");
  }
  if (pin_memory.value_or(false)) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  if (!dtype.has_value() || *dtype == DType::Undefined) {
    TP_THROW(RuntimeError, "Must provide dtype for _empty_affine_quantized");
  }
  const DType dt = *dtype;
  if (!isQuantizedType(dt)) {
    TP_THROW(TypeError, "_empty_affine_quantized: dtype must be quantized, got ",
             toString(dt));
  }
  const Device target = device.value_or(Device(DeviceType::MPS));
  Tensor codes = empty_quantized_codes_mps(size, dt, target, memory_format);
  return quantized::make_qtensor(
      codes, make_per_tensor_affine_quantizer(scale, zero_point, dt), dt);
}

Tensor& empty_affine_quantized_out_mps_kernel(
    const std::vector<int64_t>& size,
    std::optional<DType> dtype,
    std::optional<int64_t> layout,
    std::optional<Device> device,
    std::optional<bool> pin_memory,
    double scale,
    int64_t zero_point,
    std::optional<int64_t> memory_format,
    Tensor& out) {
  return write_qout(
      out, empty_affine_quantized_mps_kernel(size, dtype, layout, device,
                                             pin_memory, scale, zero_point,
                                             memory_format));
}

Tensor empty_per_channel_affine_quantized_mps_kernel(
    const std::vector<int64_t>& size,
    const Tensor& scales,
    const Tensor& zero_points,
    int64_t axis,
    std::optional<DType> dtype,
    std::optional<int64_t> layout,
    std::optional<Device> device,
    std::optional<bool> pin_memory,
    std::optional<int64_t> memory_format) {
  if (layout.has_value() && *layout != 5) {
    TP_THROW(NotImplementedError,
             "_empty_per_channel_affine_quantized supports strided layout only");
  }
  if (pin_memory.value_or(false)) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  if (!dtype.has_value() || *dtype == DType::Undefined) {
    TP_THROW(RuntimeError,
             "Must provide dtype for _empty_per_channel_affine_quantized");
  }
  const DType dt = *dtype;
  if (!isQuantizedType(dt)) {
    TP_THROW(TypeError,
             "_empty_per_channel_affine_quantized: dtype must be quantized");
  }
  const Device target = device.value_or(Device(DeviceType::MPS));
  Tensor t_scales = scales.device() == target ? scales : scales.to(target);
  Tensor t_zps =
      zero_points.device() == target ? zero_points : zero_points.to(target);
  Tensor codes = empty_quantized_codes_mps(size, dt, target, memory_format);
  return quantized::make_qtensor(
      codes, make_per_channel_affine_quantizer(t_scales, t_zps, axis, dt), dt);
}

Tensor& empty_per_channel_affine_quantized_out_mps_kernel(
    const std::vector<int64_t>& size,
    const Tensor& scales,
    const Tensor& zero_points,
    int64_t axis,
    std::optional<DType> dtype,
    std::optional<int64_t> layout,
    std::optional<Device> device,
    std::optional<bool> pin_memory,
    std::optional<int64_t> memory_format,
    Tensor& out) {
  return write_qout(
      out, empty_per_channel_affine_quantized_mps_kernel(
               size, scales, zero_points, axis, dtype, layout, device,
               pin_memory, memory_format));
}

Tensor empty_quantized_mps_kernel(
    const std::vector<int64_t>& size,
    const Tensor& qtensor,
    std::optional<DType> dtype,
    std::optional<int64_t> layout,
    std::optional<Device> device,
    std::optional<bool> pin_memory,
    std::optional<int64_t> memory_format) {
  if (layout.has_value() && *layout != 5) {
    TP_THROW(NotImplementedError,
             "empty_quantized supports strided layout only");
  }
  if (pin_memory.value_or(false)) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  quantized::require_quantized(qtensor, "empty_quantized");
  const DType dt = (dtype.has_value() && *dtype != DType::Undefined)
                       ? *dtype
                       : qtensor.dtype();
  if (dt != qtensor.dtype()) {
    TP_THROW(RuntimeError,
             "empty_quantized: dtype must match source quantized tensor");
  }
  const Device target = device.value_or(qtensor.device());
  Tensor codes = empty_quantized_codes_mps(size, dt, target, memory_format);
  const QuantizerPtr src_q = quantized::quantizer_of(qtensor);
  QuantizerPtr out_q;
  switch (src_q->qscheme()) {
    case kPerTensorAffine:
      out_q = make_per_tensor_affine_quantizer(src_q->scale(),
                                                src_q->zero_point(), dt);
      break;
    case kPerChannelAffine:
    case kPerChannelAffineFloatQParams: {
      Tensor sc = src_q->scales();
      Tensor zp = src_q->zero_points();
      if (sc.device() != target) sc = sc.to(target);
      if (zp.device() != target) zp = zp.to(target);
      out_q = make_per_channel_affine_quantizer(sc, zp, src_q->axis(), dt);
      break;
    }
    default:
      TP_THROW(ValueError, "empty_quantized: unsupported quantization scheme");
  }
  return quantized::make_qtensor(codes, std::move(out_q), dt);
}

Tensor& empty_quantized_out_mps_kernel(
    const std::vector<int64_t>& size,
    const Tensor& qtensor,
    std::optional<DType> dtype,
    std::optional<int64_t> layout,
    std::optional<Device> device,
    std::optional<bool> pin_memory,
    std::optional<int64_t> memory_format,
    Tensor& out) {
  return write_qout(out, empty_quantized_mps_kernel(size, qtensor, dtype,
                                                    layout, device, pin_memory,
                                                    memory_format));
}

Tensor& int_repr_out_mps_kernel(const Tensor& self, Tensor& out) {
  return write_out(out, int_repr_kernel(self));
}

Tensor& dequantize_self_out_mps_kernel(const Tensor& self, Tensor& out) {
  return write_out(out, dequantize_self_kernel(self));
}

std::vector<Tensor> dequantize_tensors_mps_kernel(
    const std::vector<Tensor>& tensors) {
  std::vector<Tensor> out;
  out.reserve(tensors.size());
  for (const Tensor& t : tensors) {
    out.push_back(dequantize_self_kernel(t));
  }
  return out;
}

Tensor& quantize_per_tensor_out_mps_kernel(
    const Tensor& self, double scale, int64_t zero_point, DType dtype,
    Tensor& out) {
  return write_qout(out, quantize_per_tensor_kernel(self, scale, zero_point, dtype));
}

Tensor quantize_per_tensor_tensor_qparams_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    DType dtype) {
  TP_CHECK(scale.numel() == 1 && zero_point.numel() == 1,
           "quantize_per_tensor: scale and zero_point must be 1-element tensors");
  const double sc = read_unified_scalar_f64(scale);
  const int64_t zp = read_unified_scalar_i64(zero_point);
  return quantize_per_tensor_kernel(self, sc, zp, dtype);
}

std::vector<Tensor> quantize_per_tensor_tensors_mps_kernel(
    const std::vector<Tensor>& tensors,
    const Tensor& scales,
    const Tensor& zero_points,
    DType dtype) {
  const int64_t n = static_cast<int64_t>(tensors.size());
  TP_CHECK(scales.numel() == n && zero_points.numel() == n,
           "quantize_per_tensor.tensors: scales/zero_points length mismatch");
  Tensor sc_c = (scales.dtype() == DType::Float32)
                    ? materializeForGraph(scales)
                    : materializeForGraph(scales.to(DType::Float32));
  Tensor zp_c = (zero_points.dtype() == DType::Int64)
                    ? materializeForGraph(zero_points)
                    : materializeForGraph(zero_points.to(DType::Int64));
  synchronizeHostAccess();
  void* sbuf = getMTLBufferFromPointer(sc_c.impl()->storage().data());
  void* zbuf = getMTLBufferFromPointer(zp_c.impl()->storage().data());
  const auto* sp =
      static_cast<const float*>([(__bridge id<MTLBuffer>)sbuf contents]) +
      sc_c.storage_offset();
  const auto* zp =
      static_cast<const int64_t*>([(__bridge id<MTLBuffer>)zbuf contents]) +
      zp_c.storage_offset();
  std::vector<Tensor> out;
  out.reserve(tensors.size());
  for (int64_t i = 0; i < n; ++i) {
    out.push_back(quantize_per_tensor_kernel(
        tensors[static_cast<size_t>(i)], static_cast<double>(sp[i]), zp[i],
        dtype));
  }
  return out;
}

Tensor& quantize_per_channel_out_mps_kernel(
    const Tensor& self, const Tensor& scales, const Tensor& zero_points,
    int64_t axis, DType dtype, Tensor& out) {
  return write_qout(
      out, quantize_per_channel_kernel(self, scales, zero_points, axis, dtype));
}

Tensor& make_per_tensor_quantized_tensor_out_mps_kernel(
    const Tensor& self, double scale, int64_t zero_point, Tensor& out) {
  return write_qout(
      out, make_per_tensor_quantized_tensor_kernel(self, scale, zero_point));
}

Tensor& make_per_channel_quantized_tensor_out_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t axis, Tensor& out) {
  return write_qout(
      out, make_per_channel_quantized_tensor_kernel(self, scale, zero_point, axis));
}

// ---------------------------------------------------------------------------
// 2. Fake Quantization, Dynamic Quantization & Moving Average Observer
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> fake_quantize_per_tensor_affine_cachemask_mps_kernel(
    const Tensor& self, double scale, int64_t zero_point, int64_t quant_min,
    int64_t quant_max) {
  check_mps_float_input(self, "fake_quantize_per_tensor_affine");
  if (quant_min > quant_max) {
    TP_THROW(ValueError, "fake_quantize: quant_min must be <= quant_max");
  }
  if (zero_point < quant_min || zero_point > quant_max) {
    TP_THROW(ValueError,
             "fake_quantize: zero_point must be between quant_min and quant_max");
  }
  const DType dt = self.dtype();
  const DType compute_dt =
      (dt == DType::Float16 || dt == DType::BFloat16 || dt == DType::Float32)
          ? dt
          : DType::Float32;
  Tensor in_c = (dt == compute_dt)
                    ? materializeForGraph(self)
                    : materializeForGraph(self.to(compute_dt));
  Tensor out = Tensor::empty(
      static_cast<std::vector<int64_t>>(self.shape()), compute_dt, self.device());
  Tensor mask = Tensor::empty(
      static_cast<std::vector<int64_t>>(self.shape()), DType::Bool, self.device());
  const int64_t numel = in_c.numel();
  if (numel > 0) {
    FakeQuantPerTensorParamsHost params{
        static_cast<uint64_t>(numel),
        zero_point,
        quant_min,
        quant_max,
        static_cast<float>(scale),
        1.0f / static_cast<float>(scale),
    };
    const std::string kname =
        "fake_quant_per_tensor_" + scalarToMetalTypeString(compute_dt);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, in_c, 0);
        bind_raw_buffer(enc, out, 1);
        bind_raw_buffer(enc, mask, 2);
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(numel));
        mpsStream->endKernelCoalescing();
      }
    });
  }
  if (compute_dt != dt) {
    out = out.to(dt);
  }
  return {std::move(out), std::move(mask)};
}

std::tuple<Tensor, Tensor>
fake_quantize_per_tensor_affine_cachemask_out_mps_kernel(
    const Tensor& self, double scale, int64_t zero_point, int64_t quant_min,
    int64_t quant_max, Tensor& out0, Tensor& out1) {
  auto res = fake_quantize_per_tensor_affine_cachemask_mps_kernel(
      self, scale, zero_point, quant_min, quant_max);
  write_out(out0, std::get<0>(res));
  write_out(out1, std::get<1>(res));
  return {out0, out1};
}

Tensor fake_quantize_per_tensor_affine_mps_kernel(
    const Tensor& self, double scale, int64_t zero_point, int64_t quant_min,
    int64_t quant_max) {
  return std::get<0>(fake_quantize_per_tensor_affine_cachemask_mps_kernel(
      self, scale, zero_point, quant_min, quant_max));
}

std::tuple<Tensor, Tensor>
fake_quantize_per_tensor_affine_cachemask_tensor_qparams_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    const Tensor& fake_quant_enabled, int64_t quant_min, int64_t quant_max) {
  check_mps_float_input(self, "fake_quantize_per_tensor_affine");
  if (quant_min > quant_max) {
    TP_THROW(ValueError, "fake_quantize: quant_min must be <= quant_max");
  }
  TP_CHECK(scale.numel() == 1 && zero_point.numel() == 1 &&
               fake_quant_enabled.numel() == 1,
           "fake_quantize: scale, zero_point, enabled must be 1-element tensors");
  const DType dt = self.dtype();
  const DType compute_dt =
      (dt == DType::Float16 || dt == DType::BFloat16 || dt == DType::Float32)
          ? dt
          : DType::Float32;
  Tensor in_c = (dt == compute_dt)
                    ? materializeForGraph(self)
                    : materializeForGraph(self.to(compute_dt));
  Tensor out = Tensor::empty(
      static_cast<std::vector<int64_t>>(self.shape()), compute_dt, self.device());
  Tensor mask = Tensor::empty(
      static_cast<std::vector<int64_t>>(self.shape()), DType::Bool, self.device());
  const int64_t numel = in_c.numel();
  if (numel > 0) {
    Tensor sc = (scale.dtype() == DType::Float32)
                    ? materializeForGraph(scale)
                    : materializeForGraph(scale.to(DType::Float32));
    const bool zp_float = !isIntegralType(zero_point.dtype());
    Tensor zp_i = zp_float ? Tensor::zeros({1}, DType::Int32, self.device())
                           : materializeForGraph(zero_point.to(DType::Int32));
    Tensor zp_f = zp_float ? materializeForGraph(zero_point.to(DType::Float32))
                           : Tensor::zeros({1}, DType::Float32, self.device());
    Tensor fq = (fake_quant_enabled.dtype() == DType::Int64)
                    ? materializeForGraph(fake_quant_enabled)
                    : materializeForGraph(fake_quant_enabled.to(DType::Int64));
    FakeQuantTensorParamsHost params{
        static_cast<uint64_t>(numel),
        quant_min,
        quant_max,
        zp_float ? 1u : 0u,
        0u,
    };
    const std::string kname =
        "fake_quant_tensor_qparams_" + scalarToMetalTypeString(compute_dt);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, in_c, 0);
        bind_raw_buffer(enc, sc, 1);
        bind_raw_buffer(enc, zp_i, 2);
        bind_raw_buffer(enc, zp_f, 3);
        bind_raw_buffer(enc, fq, 4);
        bind_raw_buffer(enc, out, 5);
        bind_raw_buffer(enc, mask, 6);
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(numel));
        mpsStream->endKernelCoalescing();
      }
    });
  }
  if (compute_dt != dt) {
    out = out.to(dt);
  }
  return {std::move(out), std::move(mask)};
}

std::tuple<Tensor, Tensor>
fake_quantize_per_tensor_affine_cachemask_tensor_qparams_out_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    const Tensor& fake_quant_enabled, int64_t quant_min, int64_t quant_max,
    Tensor& out0, Tensor& out1) {
  auto res = fake_quantize_per_tensor_affine_cachemask_tensor_qparams_mps_kernel(
      self, scale, zero_point, fake_quant_enabled, quant_min, quant_max);
  write_out(out0, std::get<0>(res));
  write_out(out1, std::get<1>(res));
  return {out0, out1};
}

Tensor fake_quantize_per_tensor_affine_tensor_qparams_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t quant_min, int64_t quant_max) {
  Tensor enabled = Tensor::full({1}, Scalar(static_cast<int64_t>(1)),
                                DType::Int64, self.device());
  return std::get<0>(
      fake_quantize_per_tensor_affine_cachemask_tensor_qparams_mps_kernel(
          self, scale, zero_point, enabled, quant_min, quant_max));
}

Tensor fake_quantize_cachemask_backward_mps_kernel(const Tensor& grad,
                                                   const Tensor& mask) {
  if (mask.dtype() != DType::Bool) {
    TP_THROW(TypeError, "fake_quantize backward: mask must be Bool");
  }
  if (mask.numel() != grad.numel()) {
    TP_THROW(ValueError,
             "fake_quantize backward: mask and grad must have same numel");
  }
  if (grad.numel() == 0) {
    return grad.clone();
  }
  const DType dt = grad.dtype();
  const DType compute_dt =
      (dt == DType::Float16 || dt == DType::BFloat16 || dt == DType::Float32)
          ? dt
          : DType::Float32;
  Tensor gc = (dt == compute_dt)
                  ? materializeForGraph(grad)
                  : materializeForGraph(grad.to(compute_dt));
  Tensor mc = materializeForGraph(mask);
  Tensor out = Tensor::empty(
      static_cast<std::vector<int64_t>>(grad.shape()), compute_dt, grad.device());
  const uint64_t numel = static_cast<uint64_t>(gc.numel());
  const std::string kname =
      "fake_quant_masked_grad_" + scalarToMetalTypeString(compute_dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, gc, 0);
      bind_raw_buffer(enc, mc, 1);
      bind_raw_buffer(enc, out, 2);
      [enc setBytes:&numel length:sizeof(numel) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(numel));
      mpsStream->endKernelCoalescing();
    }
  });
  return (compute_dt == dt) ? out : out.to(dt);
}

Tensor fake_quantize_learnable_per_tensor_affine_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t quant_min, int64_t quant_max, double grad_factor) {
  (void)grad_factor;
  check_mps_float_input(self, "fake_quantize_per_tensor_affine");
  TP_CHECK(scale.numel() == 1 && zero_point.numel() == 1,
           "fake_quantize: scale and zero_point must be 1-element tensors");
  const double scale_val = read_unified_scalar_f64(scale);
  double zp_fp = std::nearbyint(read_unified_scalar_f64(zero_point));
  zp_fp = std::min(static_cast<double>(quant_max),
                   std::max(static_cast<double>(quant_min), zp_fp));
  return fake_quantize_per_tensor_affine_mps_kernel(
      self, scale_val, static_cast<int64_t>(zp_fp), quant_min, quant_max);
}

Tensor& fake_quantize_learnable_per_tensor_affine_out_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t quant_min, int64_t quant_max, double grad_factor, Tensor& out) {
  return write_out(
      out, fake_quantize_learnable_per_tensor_affine_mps_kernel(
               self, scale, zero_point, quant_min, quant_max, grad_factor));
}

std::tuple<Tensor, Tensor, Tensor>
fake_quantize_learnable_per_tensor_affine_backward_mps_kernel(
    const Tensor& grad, const Tensor& self, const Tensor& scale,
    const Tensor& zero_point, int64_t quant_min, int64_t quant_max,
    double grad_factor) {
  TP_CHECK(scale.numel() == 1 && zero_point.numel() == 1,
           "fake_quantize backward: scale and zero_point must be 1-element");
  if (quant_min > 0 || quant_max < 0) {
    TP_THROW(ValueError,
             "fake_quantize backward: quantization range must include 0");
  }
  double zp_fp = read_unified_scalar_f64(zero_point) + 0.5;
  zp_fp = std::min(static_cast<double>(quant_max),
                   std::max(static_cast<double>(quant_min), zp_fp));
  const int64_t zp_val = static_cast<int64_t>(zp_fp);
  if (self.numel() == 0) {
    return {self.clone(), scale.clone(), zero_point.clone()};
  }
  const double sc_val = read_unified_scalar_f64(scale);
  Tensor xc = (self.dtype() == DType::Float32)
                  ? materializeForGraph(self)
                  : materializeForGraph(self.to(DType::Float32));
  Tensor gc = (grad.dtype() == DType::Float32)
                  ? materializeForGraph(grad)
                  : materializeForGraph(grad.to(DType::Float32));
  TP_CHECK(xc.numel() == gc.numel(),
           "fake_quantize backward: X and dY numel mismatch");
  const auto shape = static_cast<std::vector<int64_t>>(xc.shape());
  Tensor dx = Tensor::empty(shape, DType::Float32, self.device());
  Tensor dscale_vec = Tensor::empty(shape, DType::Float32, self.device());
  Tensor dzp_vec = Tensor::empty(shape, DType::Float32, self.device());
  Tensor dummy = Tensor::zeros({1}, DType::Float32, self.device());
  FakeQuantLearnableBwdParamsHost params{
      static_cast<uint64_t>(xc.numel()),
      1ul,
      0ul,
      quant_min,
      quant_max,
      static_cast<float>(sc_val),
      static_cast<float>(zp_val),
      static_cast<float>(grad_factor),
      0u,
  };
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso =
          lib().getPipelineStateForFunc("fake_quant_learnable_bwd_f32");
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, xc, 0);
      bind_raw_buffer(enc, gc, 1);
      bind_raw_buffer(enc, dummy, 2);
      bind_raw_buffer(enc, dummy, 3);
      bind_raw_buffer(enc, dx, 4);
      bind_raw_buffer(enc, dscale_vec, 5);
      bind_raw_buffer(enc, dzp_vec, 6);
      [enc setBytes:&params length:sizeof(params) atIndex:7];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.numel));
      mpsStream->endKernelCoalescing();
    }
  });
  Tensor dscale = qops::sum(dscale_vec).reshape({1});
  Tensor dzp = qops::sum(dzp_vec).reshape({1});
  return {std::move(dx), std::move(dscale), std::move(dzp)};
}

std::tuple<Tensor, Tensor>
fake_quantize_per_channel_affine_cachemask_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t axis, int64_t quant_min, int64_t quant_max) {
  check_mps_float_input(self, "fake_quantize_per_channel_affine");
  TP_CHECK(scale.dim() == 1 && zero_point.dim() == 1 &&
               scale.numel() == zero_point.numel(),
           "fake_quantize: scale and zero_point must be equal-size 1-D tensors");
  if (axis < 0) axis += self.dim();
  if (axis < 0 || axis >= self.dim()) {
    TP_THROW(ValueError, "fake_quantize: axis out of range");
  }
  TP_CHECK(scale.numel() == self.size(axis),
           "fake_quantize: scale size must match quantized dimension");
  if (quant_min > quant_max) {
    TP_THROW(ValueError, "fake_quantize: quant_min must be <= quant_max");
  }
  const bool zp_float = !isIntegralType(zero_point.dtype());
  if (!zp_float && zero_point.numel() > 0) {
    Tensor zpc = (zero_point.dtype() == DType::Int64)
                     ? materializeForGraph(zero_point)
                     : materializeForGraph(zero_point.to(DType::Int64));
    synchronizeHostAccess();
    void* zbuf = getMTLBufferFromPointer(zpc.impl()->storage().data());
    const auto* zp_ptr =
        static_cast<const int64_t*>([(__bridge id<MTLBuffer>)zbuf contents]) +
        zpc.storage_offset();
    for (int64_t c = 0; c < zpc.numel(); ++c) {
      if (zp_ptr[c] < quant_min || zp_ptr[c] > quant_max) {
        TP_THROW(ValueError, "fake_quantize: zero_point out of quantized range");
      }
    }
  }
  const DType dt = self.dtype();
  const DType compute_dt =
      (dt == DType::Float16 || dt == DType::BFloat16 || dt == DType::Float32)
          ? dt
          : DType::Float32;
  Tensor in_c = (dt == compute_dt)
                    ? materializeForGraph(self)
                    : materializeForGraph(self.to(compute_dt));
  Tensor out = Tensor::empty(
      static_cast<std::vector<int64_t>>(self.shape()), compute_dt, self.device());
  Tensor mask = Tensor::empty(
      static_cast<std::vector<int64_t>>(self.shape()), DType::Bool, self.device());
  const int64_t numel = in_c.numel();
  if (numel > 0) {
    int64_t stride_on_axis = 1;
    for (int64_t d = axis + 1; d < in_c.dim(); ++d) {
      stride_on_axis *= in_c.size(d);
    }
    Tensor sc = (scale.dtype() == DType::Float32)
                    ? materializeForGraph(scale)
                    : materializeForGraph(scale.to(DType::Float32));
    Tensor zp_i = zp_float ? Tensor::zeros({1}, DType::Int64, self.device())
                           : materializeForGraph(zero_point.to(DType::Int64));
    Tensor zp_f = zp_float ? materializeForGraph(zero_point.to(DType::Float32))
                           : Tensor::zeros({1}, DType::Float32, self.device());
    FakeQuantPerChannelParamsHost params{
        static_cast<uint64_t>(numel),
        static_cast<uint64_t>(stride_on_axis),
        static_cast<uint64_t>(scale.numel()),
        quant_min,
        quant_max,
        zp_float ? 1u : 0u,
        0u,
    };
    const std::string kname =
        "fake_quant_per_channel_" + scalarToMetalTypeString(compute_dt);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, in_c, 0);
        bind_raw_buffer(enc, sc, 1);
        bind_raw_buffer(enc, zp_i, 2);
        bind_raw_buffer(enc, zp_f, 3);
        bind_raw_buffer(enc, out, 4);
        bind_raw_buffer(enc, mask, 5);
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(numel));
        mpsStream->endKernelCoalescing();
      }
    });
  }
  if (compute_dt != dt) {
    out = out.to(dt);
  }
  return {std::move(out), std::move(mask)};
}

std::tuple<Tensor, Tensor>
fake_quantize_per_channel_affine_cachemask_out_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t axis, int64_t quant_min, int64_t quant_max,
    Tensor& out0, Tensor& out1) {
  auto res = fake_quantize_per_channel_affine_cachemask_mps_kernel(
      self, scale, zero_point, axis, quant_min, quant_max);
  write_out(out0, std::get<0>(res));
  write_out(out1, std::get<1>(res));
  return {out0, out1};
}

Tensor fake_quantize_per_channel_affine_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t axis, int64_t quant_min, int64_t quant_max) {
  return std::get<0>(fake_quantize_per_channel_affine_cachemask_mps_kernel(
      self, scale, zero_point, axis, quant_min, quant_max));
}

Tensor fake_quantize_learnable_per_channel_affine_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t axis, int64_t quant_min, int64_t quant_max, double grad_factor) {
  (void)grad_factor;
  Tensor zp = qops::clamp(qops::round(zero_point.to(DType::Float32)),
                          Scalar(static_cast<int64_t>(quant_min)),
                          Scalar(static_cast<int64_t>(quant_max)))
                  .to(DType::Int64);
  return fake_quantize_per_channel_affine_mps_kernel(
      self, scale.to(DType::Float32), zp, axis, quant_min, quant_max);
}

Tensor& fake_quantize_learnable_per_channel_affine_out_mps_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    int64_t axis, int64_t quant_min, int64_t quant_max, double grad_factor,
    Tensor& out) {
  return write_out(
      out, fake_quantize_learnable_per_channel_affine_mps_kernel(
               self, scale, zero_point, axis, quant_min, quant_max, grad_factor));
}

std::tuple<Tensor, Tensor, Tensor>
fake_quantize_learnable_per_channel_affine_backward_mps_kernel(
    const Tensor& grad, const Tensor& self, const Tensor& scale,
    const Tensor& zero_point, int64_t axis, int64_t quant_min,
    int64_t quant_max, double grad_factor) {
  TP_CHECK(scale.dim() == 1 && zero_point.dim() == 1 &&
               scale.numel() == zero_point.numel(),
           "fake_quantize backward: scale/zero_point must be equal-size 1-D");
  if (quant_min > 0 || quant_max < 0) {
    TP_THROW(ValueError,
             "fake_quantize backward: quantization range must include 0");
  }
  if (axis < 0) axis += self.dim();
  if (axis < 0 || axis >= self.dim()) {
    TP_THROW(ValueError, "fake_quantize backward: axis out of range");
  }
  TP_CHECK(scale.numel() == self.size(axis),
           "fake_quantize backward: scale size must match quantized dimension");
  if (self.numel() == 0) {
    return {self.clone(), scale.clone(), zero_point.clone()};
  }
  Tensor xc = (self.dtype() == DType::Float32)
                  ? materializeForGraph(self)
                  : materializeForGraph(self.to(DType::Float32));
  Tensor gc = (grad.dtype() == DType::Float32)
                  ? materializeForGraph(grad)
                  : materializeForGraph(grad.to(DType::Float32));
  Tensor sc = (scale.dtype() == DType::Float32)
                  ? materializeForGraph(scale)
                  : materializeForGraph(scale.to(DType::Float32));
  Tensor zp_f = materializeForGraph(
      qops::clamp(qops::round(zero_point.to(DType::Float32)),
                  Scalar(static_cast<int64_t>(quant_min)),
                  Scalar(static_cast<int64_t>(quant_max))));
  int64_t stride_on_axis = 1;
  for (int64_t d = axis + 1; d < xc.dim(); ++d) {
    stride_on_axis *= xc.size(d);
  }
  const auto shape = static_cast<std::vector<int64_t>>(xc.shape());
  Tensor dx = Tensor::empty(shape, DType::Float32, self.device());
  Tensor dscale_vec = Tensor::empty(shape, DType::Float32, self.device());
  Tensor dzp_vec = Tensor::empty(shape, DType::Float32, self.device());
  FakeQuantLearnableBwdParamsHost params{
      static_cast<uint64_t>(xc.numel()),
      static_cast<uint64_t>(stride_on_axis),
      static_cast<uint64_t>(scale.numel()),
      quant_min,
      quant_max,
      1.0f,
      0.0f,
      static_cast<float>(grad_factor),
      0u,
  };
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso =
          lib().getPipelineStateForFunc("fake_quant_learnable_bwd_f32");
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, xc, 0);
      bind_raw_buffer(enc, gc, 1);
      bind_raw_buffer(enc, sc, 2);
      bind_raw_buffer(enc, zp_f, 3);
      bind_raw_buffer(enc, dx, 4);
      bind_raw_buffer(enc, dscale_vec, 5);
      bind_raw_buffer(enc, dzp_vec, 6);
      [enc setBytes:&params length:sizeof(params) atIndex:7];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.numel));
      mpsStream->endKernelCoalescing();
    }
  });
  std::vector<int64_t> reduce_dims;
  for (int64_t d = 0; d < xc.dim(); ++d) {
    if (d != axis) reduce_dims.push_back(d);
  }
  Tensor dscale = reduce_dims.empty() ? dscale_vec
                                      : qops::sum(dscale_vec, reduce_dims, false);
  Tensor dzp = reduce_dims.empty() ? dzp_vec
                                   : qops::sum(dzp_vec, reduce_dims, false);
  return {std::move(dx), std::move(dscale), std::move(dzp)};
}

std::tuple<double, int64_t> choose_qparams_per_tensor_mps_kernel(
    const Tensor& self, bool reduce_range) {
  check_mps_float_input(self, "_choose_qparams_per_tensor");
  Tensor flat = materializeForGraph(self).reshape({self.numel()});
  auto mm = qops::aminmax(flat, {}, false);
  const double mn = read_unified_scalar_f64(std::get<0>(mm));
  const double mx = read_unified_scalar_f64(std::get<1>(mm));
  int64_t qmin = 0;
  int64_t qmax = 255;
  if (reduce_range) {
    qmin /= 2;
    qmax /= 2;
  }
  const HostQParams qp = choose_qparams_host_mps(mn, mx, qmin, qmax, false);
  return {qp.scale, qp.zero_point};
}

Tensor quantize_per_tensor_dynamic_mps_kernel(const Tensor& self, DType dtype,
                                              bool reduce_range) {
  if (dtype != DType::QInt8 && dtype != DType::QUInt8 &&
      dtype != DType::Float16) {
    TP_THROW(TypeError,
             "quantize_per_tensor_dynamic: only QInt8, QUInt8, Float16 supported");
  }
  check_mps_float_input(self, "quantize_per_tensor_dynamic");
  if (dtype == DType::Float16) {
    return materializeForGraph(self).to(DType::Float16);
  }
  if (self.numel() == 0) {
    Tensor empty_codes = Tensor::empty(
        static_cast<std::vector<int64_t>>(self.shape()),
        underlying_storage(dtype), self.device());
    return quantized::make_qtensor(
        empty_codes, make_per_tensor_affine_quantizer(0.1, 0, dtype), dtype);
  }
  Tensor flat = materializeForGraph(self).reshape({self.numel()});
  auto mm = qops::aminmax(flat, {}, false);
  const double mn = read_unified_scalar_f64(std::get<0>(mm));
  const double mx = read_unified_scalar_f64(std::get<1>(mm));
  int64_t qmin = (dtype == DType::QInt8) ? -128 : 0;
  int64_t qmax = (dtype == DType::QInt8) ? 127 : 255;
  if (reduce_range) {
    qmin /= 2;
    qmax /= 2;
  }
  const HostQParams qp = choose_qparams_host_mps(mn, mx, qmin, qmax, false);
  Tensor inp = (self.dtype() == DType::Float32) ? self : self.to(DType::Float32);
  Tensor out = quantize_per_tensor_kernel(inp, qp.scale, qp.zero_point, dtype);
  return out;
}

Tensor& quantize_per_tensor_dynamic_out_mps_kernel(
    const Tensor& self, DType dtype, bool reduce_range, Tensor& out) {
  return write_qout(out,
                    quantize_per_tensor_dynamic_mps_kernel(self, dtype, reduce_range));
}

std::tuple<Tensor, Tensor> fused_moving_avg_obs_fq_helper_mps_kernel(
    const Tensor& self,
    const Tensor& observer_on,
    const Tensor& fake_quant_on,
    Tensor& running_min,
    Tensor& running_max,
    Tensor& scale,
    Tensor& zero_point,
    double averaging_const,
    int64_t quant_min,
    int64_t quant_max,
    int64_t ch_axis,
    bool per_row_fake_quant,
    bool symmetric_quant) {
  if (ch_axis >= self.dim()) {
    TP_THROW(ValueError,
             "fused_moving_avg_obs_fake_quant: ch_axis must be < self.dim()");
  }
  check_mps_float_input(self, "fused_moving_avg_obs_fake_quant");
  const bool observe = read_unified_scalar_i64(observer_on) != 0;
  const bool fake_on = read_unified_scalar_i64(fake_quant_on) != 0;
  MPSStream* mpsStream = getCurrentMPSStream();

  if (per_row_fake_quant) {
    Tensor y = self;
    if (self.dim() != 2) {
      std::vector<int64_t> dims(static_cast<size_t>(self.dim()));
      for (int64_t d = 0; d < self.dim(); ++d) dims[static_cast<size_t>(d)] = d;
      dims[static_cast<size_t>(ch_axis)] = 0;
      dims[0] = ch_axis;
      y = qops::flatten(qops::permute(self, dims), 1);
    }
    const int64_t size = self.size(ch_axis);
    if (running_min.numel() == 0) {
      qops::resize_(running_min, {size});
      running_min.fill_(Scalar(std::numeric_limits<float>::infinity()));
      qops::resize_(running_max, {size});
      running_max.fill_(Scalar(-std::numeric_limits<float>::infinity()));
      qops::resize_(scale, {size});
      qops::resize_(zero_point, {size});
    }
    if (observe) {
      auto mm = qops::aminmax(materializeForGraph(y), {1}, false);
      Tensor mn = materializeForGraph(std::get<0>(mm).to(DType::Float32));
      Tensor mx = materializeForGraph(std::get<1>(mm).to(DType::Float32));
      Tensor rmin_c = (running_min.dtype() == DType::Float32 && running_min.is_contiguous())
                          ? running_min
                          : running_min.to(DType::Float32).contiguous();
      Tensor rmax_c = (running_max.dtype() == DType::Float32 && running_max.is_contiguous())
                          ? running_max
                          : running_max.to(DType::Float32).contiguous();
      MovingAvgParamsHost mp{
          static_cast<uint64_t>(size), static_cast<float>(averaging_const), 0u};
      run_serialized(mpsStream->queue(), ^{
        @autoreleasepool {
          id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
          id<MTLComputePipelineState> pso =
              lib().getPipelineStateForFunc("moving_avg_minmax_f32");
          [enc setComputePipelineState:pso];
          bind_raw_buffer(enc, mn, 0);
          bind_raw_buffer(enc, mx, 1);
          bind_raw_buffer(enc, rmin_c, 2);
          bind_raw_buffer(enc, rmax_c, 3);
          [enc setBytes:&mp length:sizeof(mp) atIndex:4];
          mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(size));
          mpsStream->endKernelCoalescing();
        }
      });
      if (rmin_c.impl() != running_min.impl()) running_min.copy_(rmin_c);
      if (rmax_c.impl() != running_max.impl()) running_max.copy_(rmax_c);
    }
    if (!fake_on) {
      Tensor mask = qops::full_like(self, Scalar(true), DType::Bool);
      return {self.clone(), std::move(mask)};
    }
    Tensor sc = Tensor::empty({size}, DType::Float32, self.device());
    Tensor zp = Tensor::empty({size}, DType::Int64, self.device());
    Tensor fq = (fake_quant_on.dtype() == DType::Int64)
                    ? materializeForGraph(fake_quant_on)
                    : materializeForGraph(fake_quant_on.to(DType::Int64));
    Tensor rmin_c = (running_min.dtype() == DType::Float32)
                        ? materializeForGraph(running_min)
                        : materializeForGraph(running_min.to(DType::Float32));
    Tensor rmax_c = (running_max.dtype() == DType::Float32)
                        ? materializeForGraph(running_max)
                        : materializeForGraph(running_max.to(DType::Float32));
    ChooseQParamsParamsHost cp{
        static_cast<uint64_t>(size),
        quant_min,
        quant_max,
        symmetric_quant ? 1u : 0u,
        0u,
    };
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso =
            lib().getPipelineStateForFunc("choose_qparams_f32");
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, fq, 0);
        bind_raw_buffer(enc, rmin_c, 1);
        bind_raw_buffer(enc, rmax_c, 2);
        bind_raw_buffer(enc, sc, 3);
        bind_raw_buffer(enc, zp, 4);
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(size));
        mpsStream->endKernelCoalescing();
      }
    });
    scale.copy_(sc);
    zero_point.copy_(zp);
    return fake_quantize_per_channel_affine_cachemask_mps_kernel(
        self, sc, zp, ch_axis, quant_min, quant_max);
  }

  if (observe) {
    auto mm = qops::aminmax(materializeForGraph(self).reshape({self.numel()}), {}, false);
    Tensor mn = materializeForGraph(std::get<0>(mm).to(DType::Float32));
    Tensor mx = materializeForGraph(std::get<1>(mm).to(DType::Float32));
    Tensor rmin_c = (running_min.dtype() == DType::Float32 && running_min.is_contiguous())
                        ? running_min
                        : running_min.to(DType::Float32).contiguous();
    Tensor rmax_c = (running_max.dtype() == DType::Float32 && running_max.is_contiguous())
                        ? running_max
                        : running_max.to(DType::Float32).contiguous();
    MovingAvgParamsHost mp{1ul, static_cast<float>(averaging_const), 0u};
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso =
            lib().getPipelineStateForFunc("moving_avg_minmax_f32");
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, mn, 0);
        bind_raw_buffer(enc, mx, 1);
        bind_raw_buffer(enc, rmin_c, 2);
        bind_raw_buffer(enc, rmax_c, 3);
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        mtl_dispatch1DJob(enc, pso, 1);
        mpsStream->endKernelCoalescing();
      }
    });
    if (rmin_c.impl() != running_min.impl()) running_min.copy_(rmin_c);
    if (rmax_c.impl() != running_max.impl()) running_max.copy_(rmax_c);
  }
  if (!fake_on) {
    Tensor mask = qops::full_like(self, Scalar(true), DType::Bool);
    return {self.clone(), std::move(mask)};
  }
  const double mn = read_unified_scalar_f64(running_min);
  const double mx = read_unified_scalar_f64(running_max);
  const HostQParams qp =
      choose_qparams_host_mps(mn, mx, quant_min, quant_max, symmetric_quant);
  Tensor sc = Tensor::full({1}, Scalar(static_cast<float>(qp.scale)),
                           DType::Float32, self.device());
  Tensor zp = Tensor::full({1}, Scalar(qp.zero_point), DType::Int64,
                           self.device());
  scale.copy_(sc);
  zero_point.copy_(zp);
  Tensor enabled = Tensor::full({1}, Scalar(static_cast<int64_t>(1)),
                                DType::Int64, self.device());
  return fake_quantize_per_tensor_affine_cachemask_tensor_qparams_mps_kernel(
      self, sc, zp, enabled, quant_min, quant_max);
}

std::tuple<Tensor, Tensor> fused_moving_avg_obs_fq_helper_out_mps_kernel(
    const Tensor& self,
    const Tensor& observer_on,
    const Tensor& fake_quant_on,
    Tensor& running_min,
    Tensor& running_max,
    Tensor& scale,
    Tensor& zero_point,
    double averaging_const,
    int64_t quant_min,
    int64_t quant_max,
    int64_t ch_axis,
    bool per_row_fake_quant,
    bool symmetric_quant,
    Tensor& out0,
    Tensor& out1) {
  auto res = fused_moving_avg_obs_fq_helper_mps_kernel(
      self, observer_on, fake_quant_on, running_min, running_max, scale,
      zero_point, averaging_const, quant_min, quant_max, ch_axis,
      per_row_fake_quant, symmetric_quant);
  write_out(out0, std::get<0>(res));
  write_out(out1, std::get<1>(res));
  return {out0, out1};
}

Tensor fused_moving_avg_obs_fake_quant_mps_kernel(
    const Tensor& self,
    const Tensor& observer_on,
    const Tensor& fake_quant_on,
    Tensor& running_min,
    Tensor& running_max,
    Tensor& scale,
    Tensor& zero_point,
    double averaging_const,
    int64_t quant_min,
    int64_t quant_max,
    int64_t ch_axis,
    bool per_row_fake_quant,
    bool symmetric_quant) {
  if (self.numel() == 0) {
    return self.clone();
  }
  return std::get<0>(fused_moving_avg_obs_fq_helper_mps_kernel(
      self, observer_on, fake_quant_on, running_min, running_max, scale,
      zero_point, averaging_const, quant_min, quant_max, ch_axis,
      per_row_fake_quant, symmetric_quant));
}

// ---------------------------------------------------------------------------
// 3. Block-Wise Affine Quantization & Float8 Affine Quantization
// ---------------------------------------------------------------------------

Tensor quantize_affine_mps_impl(
    const Tensor& self,
    const std::vector<int64_t>& block_size,
    const Tensor& scales,
    const std::optional<Tensor>& zero_points,
    DType dtype,
    int64_t quant_min,
    int64_t quant_max,
    bool is_quantize) {
  const int64_t dim = self.dim();
  if (static_cast<int64_t>(block_size.size()) != dim) {
    TP_THROW(ValueError,
             "quantize_affine: block_size rank must match input rank");
  }
  for (int64_t d = 0; d < dim; ++d) {
    if (block_size[static_cast<size_t>(d)] <= 0) {
      TP_THROW(ValueError, "quantize_affine: block_size must be positive");
    }
  }
  Tensor input = is_quantize
                     ? ((self.dtype() == DType::Float32)
                            ? materializeForGraph(self)
                            : materializeForGraph(self.to(DType::Float32)))
                     : self.contiguous();
  std::vector<int64_t> bpd;
  AffineGridParamsHost params = build_affine_grid_params(
      static_cast<std::vector<int64_t>>(input.shape()), block_size, bpd);
  if (scales.numel() != static_cast<int64_t>(params.num_blocks) &&
      scales.numel() != 1) {
    TP_THROW(ValueError,
             "quantize_affine: scales must have one entry per block or scalar");
  }
  const bool has_zero = zero_points.has_value() && zero_points->numel() > 0;
  if (has_zero &&
      zero_points->numel() != static_cast<int64_t>(params.num_blocks) &&
      zero_points->numel() != 1) {
    TP_THROW(ValueError,
             "quantize_affine: zero_points must have one entry per block or scalar");
  }
  if (scales.device() != self.device() ||
      (has_zero && zero_points->device() != self.device())) {
    TP_THROW(RuntimeError,
             "quantize_affine: scales and zero_points must be on input device");
  }
  const auto bounds = quantized_bounds_ext(dtype);
  const int64_t qmin = (quant_min < quant_max) ? quant_min : bounds.first;
  const int64_t qmax = (quant_max > quant_min) ? quant_max : bounds.second;
  if (qmin < bounds.first || qmax > bounds.second) {
    TP_THROW(ValueError,
             "quantize_affine: quantization range exceeds storage bounds");
  }
  Tensor out = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()),
      is_quantize ? dtype : DType::Float32, self.device());
  if (input.numel() == 0) {
    return out;
  }

  Tensor sc_f32 = (scales.dtype() == DType::Float32)
                      ? materializeForGraph(scales)
                      : materializeForGraph(scales.to(DType::Float32));
  Tensor zp_f32 = has_zero
                      ? ((zero_points->dtype() == DType::Float32)
                             ? materializeForGraph(*zero_points)
                             : materializeForGraph(zero_points->to(DType::Float32)))
                      : Tensor::zeros({1}, DType::Float32, self.device());

  const uint32_t bits = (dtype == DType::QUInt4x2) ? 4u
                        : (dtype == DType::QUInt2x4) ? 2u
                        : (dtype == DType::QUInt1x8) ? 1u
                                                     : 0u;
  params.has_zero = has_zero ? 1u : 0u;
  params.scale_stride = (sc_f32.numel() == 1) ? 0u : 1u;
  params.zero_stride = (has_zero && zp_f32.numel() > 1) ? 1u : 0u;
  params.bits_or_fmt = bits;
  params.quant_min = qmin;
  params.quant_max = qmax;

  std::string kname;
  uint64_t work = params.numel;
  if (bits != 0u) {
    kname = is_quantize ? "quantize_affine_subbyte_group"
                        : "dequantize_affine_subbyte_group";
    const uint64_t pack = 8ul / static_cast<uint64_t>(bits);
    work = (params.numel + pack - 1ul) / pack;
  } else {
    kname = std::string(is_quantize ? "quantize_affine_group_"
                                    : "dequantize_affine_group_") +
            qstorage_metal_suffix(dtype);
  }
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, input, 0);
      bind_raw_buffer(enc, out, 1);
      bind_raw_buffer(enc, sc_f32, 2);
      bind_raw_buffer(enc, zp_f32, 3);
      [enc setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(work));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantize_affine_mps_kernel(
    const Tensor& self,
    const std::vector<int64_t>& block_size,
    const Tensor& scales,
    const std::optional<Tensor>& zero_points,
    DType dtype,
    int64_t quant_min,
    int64_t quant_max) {
  if (!isQuantizedType(dtype)) {
    TP_THROW(TypeError, "quantize_affine: expected a quantized dtype");
  }
  check_mps_float_input(self, "quantize_affine");
  return quantize_affine_mps_impl(self, block_size, scales, zero_points, dtype,
                                  quant_min, quant_max, true);
}

Tensor dequantize_affine_mps_kernel(
    const Tensor& self,
    const std::vector<int64_t>& block_size,
    const Tensor& scales,
    const std::optional<Tensor>& zero_points) {
  if (!isQuantizedType(self.dtype())) {
    TP_THROW(TypeError, "dequantize_affine: expected a quantized tensor");
  }
  return quantize_affine_mps_impl(self, block_size, scales, zero_points,
                                  self.dtype(), 0, 0, false);
}

Tensor quantize_affine_float8_mps_kernel(const Tensor& self,
                                         const Tensor& scale,
                                         DType dtype) {
  if (!isFloat8Type(dtype)) {
    TP_THROW(TypeError, "quantize_affine_float8: expected float8 dtype, got ",
             toString(dtype));
  }
  check_mps_float_input(self, "quantize_affine_float8");
  Tensor input = (self.dtype() == DType::Float32)
                     ? materializeForGraph(self)
                     : materializeForGraph(self.to(DType::Float32));
  const int64_t dim = input.dim();
  if (scale.dim() != dim && scale.numel() != 1) {
    TP_THROW(ValueError,
             "quantize_affine_float8: scale rank must match input rank or scalar");
  }
  if (scale.device() != self.device()) {
    TP_THROW(RuntimeError,
             "quantize_affine_float8: scale must be on input device");
  }
  Tensor out = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()), dtype, self.device());
  if (input.numel() == 0) {
    return out;
  }
  std::vector<int64_t> scale_sizes(static_cast<size_t>(dim), 1);
  if (scale.numel() != 1) {
    for (int64_t d = 0; d < dim; ++d) {
      scale_sizes[static_cast<size_t>(d)] = scale.size(d);
    }
  }
  const auto in_shape = static_cast<std::vector<int64_t>>(input.shape());
  const auto block_size =
      fp8_scale_block_size_mps(in_shape, scale_sizes, "quantize_affine_float8");
  std::vector<int64_t> bpd;
  AffineGridParamsHost params = build_affine_grid_params(in_shape, block_size, bpd);
  Tensor sc_f32 = (scale.dtype() == DType::Float32)
                      ? materializeForGraph(scale)
                      : materializeForGraph(scale.to(DType::Float32));
  params.scale_stride = (sc_f32.numel() == 1) ? 0u : 1u;
  params.bits_or_fmt = fp8_format_code(dtype);
  params.max_value = fp8_max_value_mps(dtype);

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso =
          lib().getPipelineStateForFunc("quantize_affine_float8_group");
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, input, 0);
      bind_raw_buffer(enc, out, 1);
      bind_raw_buffer(enc, sc_f32, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.numel));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor dequantize_affine_float8_mps_kernel(const Tensor& self,
                                           const Tensor& scale,
                                           DType output_dtype) {
  if (!isFloat8Type(self.dtype())) {
    TP_THROW(TypeError, "dequantize_affine_float8: expected float8 tensor, got ",
             toString(self.dtype()));
  }
  Tensor input = self.is_contiguous() ? self : self.contiguous();
  const int64_t dim = input.dim();
  if (scale.dim() != dim && scale.numel() != 1) {
    TP_THROW(ValueError,
             "dequantize_affine_float8: scale rank must match input or scalar");
  }
  if (scale.device() != self.device()) {
    TP_THROW(RuntimeError,
             "dequantize_affine_float8: scale must be on input device");
  }
  Tensor out = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()), DType::Float32,
      self.device());
  if (input.numel() == 0) {
    return (output_dtype == DType::Float32) ? out : out.to(output_dtype);
  }
  std::vector<int64_t> scale_sizes(static_cast<size_t>(dim), 1);
  if (scale.numel() != 1) {
    for (int64_t d = 0; d < dim; ++d) {
      scale_sizes[static_cast<size_t>(d)] = scale.size(d);
    }
  }
  const auto in_shape = static_cast<std::vector<int64_t>>(input.shape());
  const auto block_size = fp8_scale_block_size_mps(
      in_shape, scale_sizes, "dequantize_affine_float8");
  std::vector<int64_t> bpd;
  AffineGridParamsHost params = build_affine_grid_params(in_shape, block_size, bpd);
  Tensor sc_f32 = (scale.dtype() == DType::Float32)
                      ? materializeForGraph(scale)
                      : materializeForGraph(scale.to(DType::Float32));
  params.scale_stride = (sc_f32.numel() == 1) ? 0u : 1u;
  params.bits_or_fmt = fp8_format_code(self.dtype());

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso =
          lib().getPipelineStateForFunc("dequantize_affine_float8_group");
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, input, 0);
      bind_raw_buffer(enc, out, 1);
      bind_raw_buffer(enc, sc_f32, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.numel));
      mpsStream->endKernelCoalescing();
    }
  });
  return (output_dtype == DType::Float32) ? out : out.to(output_dtype);
}

Tensor choose_scale_float8_mps_kernel(
    const Tensor& self,
    const std::vector<int64_t>& block_size,
    DType float8_dtype,
    std::optional<double> hp_value_lb,
    std::optional<double> hp_value_ub) {
  if (!isFloat8Type(float8_dtype)) {
    TP_THROW(TypeError, "choose_scale_float8: expected float8 dtype, got ",
             toString(float8_dtype));
  }
  check_mps_float_input(self, "choose_scale_float8");
  Tensor input = (self.dtype() == DType::Float32)
                     ? materializeForGraph(self)
                     : materializeForGraph(self.to(DType::Float32));
  const int64_t dim = input.dim();
  if (static_cast<int64_t>(block_size.size()) != dim) {
    TP_THROW(ValueError,
             "choose_scale_float8: block_size rank must match input rank");
  }
  for (int64_t d = 0; d < dim; ++d) {
    const int64_t bs = block_size[static_cast<size_t>(d)];
    if (bs <= 0 || input.size(d) % bs != 0) {
      TP_THROW(ValueError,
               "choose_scale_float8: input size must be divisible by block_size");
    }
  }
  std::vector<int64_t> bpd;
  AffineGridParamsHost params = build_affine_grid_params(
      static_cast<std::vector<int64_t>>(input.shape()), block_size, bpd);
  params.max_value = fp8_max_value_mps(float8_dtype);
  params.lb = hp_value_lb.has_value()
                  ? static_cast<float>(*hp_value_lb)
                  : -std::numeric_limits<float>::infinity();
  params.ub = hp_value_ub.has_value()
                  ? static_cast<float>(*hp_value_ub)
                  : std::numeric_limits<float>::infinity();
  Tensor out = Tensor::empty(bpd, DType::Float32, self.device());
  if (input.numel() == 0) {
    return out;
  }
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso =
          lib().getPipelineStateForFunc("choose_scale_float8_group");
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, input, 0);
      bind_raw_buffer(enc, out, 1);
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.num_blocks));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// 4. Rowwise Low-Bit / FP8, Int8 Rescale, NVFP4, MXFP8, Weight-FP8, 4-bit Dyn
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> quantize_rowwise_int_mps_impl(
    const Tensor& self, double eps, float scale_divisor, int32_t qmin,
    int32_t qmax, uint32_t sign_mode, const char* op_name) {
  if (self.dim() != 2) {
    TP_THROW(ValueError, std::string(op_name) + ": expected a 2-D tensor");
  }
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  Tensor codes = Tensor::empty({M, K}, DType::Int8, self.device());
  Tensor scales = Tensor::empty({M}, DType::Float32, self.device());
  if (M == 0 || K == 0) {
    return {codes, scales};
  }
  const DType dt = (self.dtype() == DType::Float16 ||
                    self.dtype() == DType::BFloat16 ||
                    self.dtype() == DType::Float32)
                       ? self.dtype()
                       : DType::Float32;
  Tensor xc = (self.dtype() == dt) ? materializeForGraph(self)
                                   : materializeForGraph(self.to(dt));
  RowwiseQuantParamsHost params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      qmin,
      qmax,
      static_cast<float>(eps),
      scale_divisor,
      sign_mode,
      0u,
  };
  const std::string kname =
      "rowwise_quantize_int_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, xc, 0);
      bind_raw_buffer(enc, codes, 1);
      bind_raw_buffer(enc, scales, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return {codes, scales};
}

std::tuple<Tensor, Tensor> quantize_int8_rowwise_mps_kernel(const Tensor& self,
                                                            double eps) {
  return quantize_rowwise_int_mps_impl(self, eps, 127.0f, -127, 127, 0u,
                                       "_quantize_int8_rowwise");
}

std::tuple<Tensor, Tensor> quantize_int4_rowwise_mps_kernel(const Tensor& self,
                                                            double eps) {
  return quantize_rowwise_int_mps_impl(self, eps, 7.0f, -8, 7, 0u,
                                       "_quantize_int4_rowwise");
}

std::tuple<Tensor, Tensor> quantize_int2_rowwise_mps_kernel(const Tensor& self,
                                                            double eps) {
  return quantize_rowwise_int_mps_impl(self, eps, 2.0f, -2, 1, 0u,
                                       "_quantize_int2_rowwise");
}

std::tuple<Tensor, Tensor> quantize_binary_rowwise_mps_kernel(
    const Tensor& self, double eps) {
  return quantize_rowwise_int_mps_impl(self, eps, 1.0f, -1, 1, 1u,
                                       "_quantize_binary_rowwise");
}

std::tuple<Tensor, Tensor> quantize_fp8_rowwise_mps_kernel(const Tensor& self,
                                                           int64_t fp8_code,
                                                           double eps) {
  TP_CHECK(self.dim() == 2 && self.device().is_mps(),
           "_quantize_fp8_rowwise: expected 2-D MPS tensor");
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const bool e5m2 = (fp8_code == 1);
  const DType fp8_dt = e5m2 ? DType::Float8_e5m2 : DType::Float8_e4m3fn;
  Tensor codes = Tensor::empty({M, K}, fp8_dt, self.device());
  Tensor scales = Tensor::empty({M, 1}, DType::Float32, self.device());
  if (M == 0 || K == 0) {
    return {codes, scales};
  }
  const DType dt = (self.dtype() == DType::Float16 ||
                    self.dtype() == DType::BFloat16 ||
                    self.dtype() == DType::Float32)
                       ? self.dtype()
                       : DType::Float32;
  Tensor xc = (self.dtype() == dt) ? materializeForGraph(self)
                                   : materializeForGraph(self.to(dt));
  RowwiseQuantParamsHost params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      0,
      0,
      static_cast<float>(eps),
      e5m2 ? 57344.0f : 448.0f,
      e5m2 ? 1u : 0u,
      0u,
  };
  const std::string kname =
      "rowwise_quantize_fp8_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, xc, 0);
      bind_raw_buffer(enc, codes, 1);
      bind_raw_buffer(enc, scales, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return {codes, scales};
}

Tensor int8_mm_rescale_epilogue_mps_kernel(
    const Tensor& out,
    const Tensor& row_scale,
    const Tensor& col_scale,
    const std::optional<Tensor>& bias,
    int64_t out_dtype_code) {
  if (out.dim() != 2 || out.dtype() != DType::Int32) {
    TP_THROW(ValueError,
             "_int8_mm_rescale: expected a 2-D Int32 input tensor");
  }
  const DType out_dt = fp4_out_dtype_from_code(out_dtype_code);
  const int64_t M = out.size(0);
  const int64_t N = out.size(1);
  Tensor result = Tensor::empty({M, N}, out_dt, out.device());
  if (M == 0 || N == 0) {
    return result;
  }
  Tensor oc = materializeForGraph(out);
  Tensor rs = (row_scale.dtype() == DType::Float32)
                  ? materializeForGraph(row_scale)
                  : materializeForGraph(row_scale.to(DType::Float32));
  Tensor cs = (col_scale.dtype() == DType::Float32)
                  ? materializeForGraph(col_scale)
                  : materializeForGraph(col_scale.to(DType::Float32));
  const bool has_bias = bias.has_value() && bias->defined();
  Tensor bf = has_bias
                  ? ((bias->dtype() == DType::Float32)
                         ? materializeForGraph(*bias)
                         : materializeForGraph(bias->to(DType::Float32)))
                  : Tensor::zeros({1}, DType::Float32, out.device());
  Int8RescaleParamsHost params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      has_bias ? 1u : 0u,
      0u,
  };
  const std::string kname =
      "int8_mm_rescale_epilogue_" + scalarToMetalTypeString(out_dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, oc, 0);
      bind_raw_buffer(enc, rs, 1);
      bind_raw_buffer(enc, cs, 2);
      bind_raw_buffer(enc, bf, 3);
      bind_raw_buffer(enc, result, 4);
      [enc setBytes:&params length:sizeof(params) atIndex:5];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(M * N));
      mpsStream->endKernelCoalescing();
    }
  });
  return result;
}

Tensor int8_mm_rescale_mps_kernel(const Tensor& out,
                                  const Tensor& row_scale,
                                  const Tensor& col_scale) {
  return int8_mm_rescale_epilogue_mps_kernel(out, row_scale, col_scale,
                                             std::nullopt, 0);
}

Tensor weight_fp8_mm_mps_kernel(const Tensor& self,
                                const Tensor& weight_fp8,
                                const Tensor& scale,
                                const std::optional<Tensor>& bias) {
  TP_CHECK(self.dim() == 2 && weight_fp8.dim() == 2,
           "_weight_fp8_mm: expected 2-D activation [M, K] and weight [N, K]");
  TP_CHECK(isFloat8Type(weight_fp8.dtype()),
           "_weight_fp8_mm: expected FP8 weight");
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const int64_t N = weight_fp8.size(0);
  TP_CHECK(weight_fp8.size(1) == K, "_weight_fp8_mm: K mismatch");
  if (M == 0 || N == 0 || K == 0) {
    return Tensor::zeros({M, N}, self.dtype(), self.device());
  }
  const DType dt = (self.dtype() == DType::Float16 ||
                    self.dtype() == DType::BFloat16 ||
                    self.dtype() == DType::Float32)
                       ? self.dtype()
                       : DType::Float32;
  Tensor xc = (self.dtype() == dt) ? materializeForGraph(self)
                                   : materializeForGraph(self.to(dt));
  Tensor wc = weight_fp8.is_contiguous() ? weight_fp8 : weight_fp8.contiguous();
  Tensor sc = (scale.dtype() == DType::Float32)
                  ? materializeForGraph(scale)
                  : materializeForGraph(scale.to(DType::Float32));
  Tensor w_deq = Tensor::empty({N, K}, dt, self.device());
  const bool per_row = (sc.numel() == N && N > 1) ||
                       (sc.numel() == N && sc.numel() != 1);
  WeightFp8DequantParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      per_row ? 1u : 0u,
      fp8_format_code(weight_fp8.dtype()),
  };
  const std::string kname =
      "weight_fp8_dequant_rows_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, wc, 0);
      bind_raw_buffer(enc, sc, 1);
      bind_raw_buffer(enc, w_deq, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(N * K));
      mpsStream->endKernelCoalescing();
    }
  });
  Tensor out = mm_kernel(xc, w_deq.t());
  if (bias.has_value() && bias->defined()) {
    Tensor b_t = (bias->dtype() == dt) ? *bias : bias->to(dt);
    out = qops::add(out, b_t);
  }
  return (self.dtype() == dt) ? out : out.to(self.dtype());
}

std::tuple<Tensor, Tensor, Tensor> nvfp4_pack_mps_kernel(const Tensor& weight) {
  TP_CHECK(weight.dim() == 2 && weight.device().is_mps(),
           "_nvfp4_pack: expected 2-D MPS weight");
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  TP_CHECK((K % 32) == 0, "_nvfp4_pack: K must be a multiple of 32");
  const DType dt = (weight.dtype() == DType::Float16 ||
                    weight.dtype() == DType::BFloat16 ||
                    weight.dtype() == DType::Float32)
                       ? weight.dtype()
                       : DType::Float32;
  Tensor w = (weight.dtype() == dt) ? materializeForGraph(weight)
                                    : materializeForGraph(weight.to(dt));
  const int64_t num_blocks = N * (K / 16);
  Tensor packed = Tensor::empty({N, K / 2}, DType::UInt8, w.device());
  Tensor e4m3_scales =
      Tensor::empty({N, K / 16}, DType::Float8_e4m3fn, w.device());
  Tensor global_scale = Tensor::zeros({1}, DType::Float32, w.device());
  if (num_blocks == 0) {
    return {packed, e4m3_scales, global_scale};
  }
  Tensor raw_scales = Tensor::empty({num_blocks}, DType::Float32, w.device());
  const uint64_t nb = static_cast<uint64_t>(num_blocks);
  const std::string k1 = "nvfp4_pack_pass1_" + scalarToMetalTypeString(dt);
  const std::string k2 = "nvfp4_pack_pass2_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso1 = lib().getPipelineStateForFunc(k1);
      [enc setComputePipelineState:pso1];
      bind_raw_buffer(enc, w, 0);
      bind_raw_buffer(enc, raw_scales, 1);
      bind_raw_buffer(enc, global_scale, 2);
      [enc setBytes:&nb length:sizeof(nb) atIndex:3];
      mtl_dispatch1DJob(enc, pso1, static_cast<NSUInteger>(num_blocks));

      id<MTLComputePipelineState> pso2 = lib().getPipelineStateForFunc(k2);
      [enc setComputePipelineState:pso2];
      bind_raw_buffer(enc, w, 0);
      bind_raw_buffer(enc, raw_scales, 1);
      bind_raw_buffer(enc, global_scale, 2);
      bind_raw_buffer(enc, packed, 3);
      bind_raw_buffer(enc, e4m3_scales, 4);
      [enc setBytes:&nb length:sizeof(nb) atIndex:5];
      mtl_dispatch1DJob(enc, pso2, static_cast<NSUInteger>(num_blocks));
      mpsStream->endKernelCoalescing();
    }
  });
  return {packed, e4m3_scales, global_scale};
}

Tensor nvfp4_dequant_mps_kernel(const Tensor& packed,
                                const Tensor& block_scales,
                                const Tensor& global_scale,
                                int64_t out_dtype_code) {
  TP_CHECK(packed.dim() == 2 && block_scales.dim() == 2 &&
               packed.device().is_mps(),
           "_nvfp4_dequant: expected 2-D MPS tensors");
  const int64_t N = packed.size(0);
  const int64_t K = packed.size(1) * 2;
  const DType out_dt = fp4_out_dtype_from_code(out_dtype_code);
  Tensor out = Tensor::empty({N, K}, out_dt, packed.device());
  const int64_t num_blocks = N * (K / 16);
  if (num_blocks == 0) {
    return out;
  }
  Tensor pc = materializeForGraph(packed);
  Tensor sc = block_scales.is_contiguous() ? block_scales : block_scales.contiguous();
  Tensor gc = (global_scale.dtype() == DType::Float32)
                  ? materializeForGraph(global_scale)
                  : materializeForGraph(global_scale.to(DType::Float32));
  const uint64_t nb = static_cast<uint64_t>(num_blocks);
  const std::string kname = "nvfp4_dequant_" + scalarToMetalTypeString(out_dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, pc, 0);
      bind_raw_buffer(enc, sc, 1);
      bind_raw_buffer(enc, gc, 2);
      bind_raw_buffer(enc, out, 3);
      [enc setBytes:&nb length:sizeof(nb) atIndex:4];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_blocks));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor nvfp4_gemv_mps_kernel(const Tensor& self,
                             const Tensor& packed,
                             const Tensor& block_scales,
                             const Tensor& global_scale) {
  TP_CHECK(self.dim() == 2 && packed.dim() == 2 && block_scales.dim() == 2,
           "_nvfp4_gemv: expected 2-D tensors");
  TP_CHECK(self.device().is_mps() && packed.device().is_mps() &&
               block_scales.device().is_mps() && global_scale.device().is_mps(),
           "_nvfp4_gemv: expected MPS tensors");
  TP_CHECK(packed.dtype() == DType::UInt8,
           "_nvfp4_gemv: packed weight must be UInt8");
  TP_CHECK(block_scales.dtype() == DType::Float8_e4m3fn,
           "_nvfp4_gemv: block_scales must be Float8_e4m3fn");
  TP_CHECK(global_scale.numel() == 1,
           "_nvfp4_gemv: global_scale must have 1 element");
  const DType dt = self.dtype();
  TP_CHECK(dt == DType::BFloat16 || dt == DType::Float16 || dt == DType::Float32,
           "_nvfp4_gemv: activation must be Float16, BFloat16, or Float32");
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const int64_t N = packed.size(0);
  TP_CHECK(K == packed.size(1) * 2 && K == block_scales.size(1) * 16 &&
               (K % 16) == 0,
           "_nvfp4_gemv: K dimension mismatch");
  Tensor out = Tensor::empty({M, N}, dt, self.device());
  if (M == 0 || N == 0 || K == 0) {
    if (out.numel() > 0) out.zero_();
    return out;
  }
  Tensor xc = materializeForGraph(self);
  Tensor pc = materializeForGraph(packed);
  Tensor sc = block_scales.is_contiguous() ? block_scales : block_scales.contiguous();
  Tensor gc = (global_scale.dtype() == DType::Float32)
                  ? materializeForGraph(global_scale)
                  : materializeForGraph(global_scale.to(DType::Float32));
  Fp4GemvParams params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      static_cast<uint32_t>(N),
      16u,
  };
  const std::string kname = "nvfp4_gemv_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, xc, 0);
      bind_raw_buffer(enc, pc, 1);
      bind_raw_buffer(enc, sc, 2);
      bind_raw_buffer(enc, gc, 3);
      bind_raw_buffer(enc, out, 4);
      [enc setBytes:&params length:sizeof(params) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N + 3) / 4),
                                            static_cast<NSUInteger>(M), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

std::tuple<Tensor, Tensor> mxfp8_pack_mps_kernel(const Tensor& weight,
                                                 int64_t block_size) {
  TP_CHECK(weight.dim() == 2 && weight.device().is_mps(),
           "_mxfp8_pack: expected 2-D MPS weight");
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  TP_CHECK(block_size > 0 && (K % block_size) == 0,
           "_mxfp8_pack: K must be a multiple of block_size");
  const DType dt = (weight.dtype() == DType::Float16 ||
                    weight.dtype() == DType::BFloat16 ||
                    weight.dtype() == DType::Float32)
                       ? weight.dtype()
                       : DType::Float32;
  Tensor w = (weight.dtype() == dt) ? materializeForGraph(weight)
                                    : materializeForGraph(weight.to(dt));
  const int64_t num_blocks = N * (K / block_size);
  Tensor qdata = Tensor::empty({N, K}, DType::Float8_e4m3fn, w.device());
  Tensor e8m0 = Tensor::empty({N, K / block_size}, DType::UInt8, w.device());
  if (num_blocks == 0) {
    return {qdata, e8m0};
  }
  Fp4PackParams params{
      static_cast<uint64_t>(num_blocks),
      static_cast<uint32_t>(block_size),
      0u,
  };
  const std::string kname = "mxfp8_pack_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, w, 0);
      bind_raw_buffer(enc, qdata, 1);
      bind_raw_buffer(enc, e8m0, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_blocks));
      mpsStream->endKernelCoalescing();
    }
  });
  return {qdata, e8m0};
}

Tensor mxfp8_dequant_mps_kernel(const Tensor& qdata,
                                const Tensor& e8m0,
                                int64_t block_size,
                                int64_t out_dtype_code) {
  TP_CHECK(qdata.dim() == 2 && e8m0.dim() == 2 && qdata.device().is_mps(),
           "_mxfp8_dequant: expected 2-D MPS tensors");
  const int64_t N = qdata.size(0);
  const int64_t K = qdata.size(1);
  TP_CHECK(block_size > 0 && (K % block_size) == 0,
           "_mxfp8_dequant: invalid block_size");
  const DType out_dt = fp4_out_dtype_from_code(out_dtype_code);
  Tensor out = Tensor::empty({N, K}, out_dt, qdata.device());
  const int64_t num_elems = N * K;
  if (num_elems == 0) {
    return out;
  }
  Tensor qc = qdata.is_contiguous() ? qdata : qdata.contiguous();
  Tensor sc = materializeForGraph(e8m0);
  Mxfp8DequantParamsHost params{
      static_cast<uint64_t>(num_elems),
      static_cast<uint32_t>(block_size),
      0u,
  };
  const std::string kname = "mxfp8_dequant_" + scalarToMetalTypeString(out_dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, qc, 0);
      bind_raw_buffer(enc, sc, 1);
      bind_raw_buffer(enc, out, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_elems));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor mxfp8_gemv_mps_kernel(const Tensor& x,
                             const Tensor& qdata,
                             const Tensor& e8m0,
                             int64_t block_size) {
  TP_CHECK(x.dim() == 2 && qdata.dim() == 2 && e8m0.dim() == 2,
           "_mxfp8_gemv: expected 2-D tensors");
  TP_CHECK(x.device().is_mps() && qdata.device().is_mps() && e8m0.device().is_mps(),
           "_mxfp8_gemv: expected MPS tensors");
  const DType dt = x.dtype();
  TP_CHECK(dt == DType::BFloat16 || dt == DType::Float16 || dt == DType::Float32,
           "_mxfp8_gemv: activation must be Float16, BFloat16, or Float32");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = qdata.size(0);
  TP_CHECK(K == qdata.size(1) && block_size > 0 && (K % block_size) == 0,
           "_mxfp8_gemv: K / block_size mismatch");
  Tensor out = Tensor::empty({M, N}, dt, x.device());
  if (M == 0 || N == 0 || K == 0) {
    if (out.numel() > 0) out.zero_();
    return out;
  }
  Tensor xc = materializeForGraph(x);
  Tensor qc = qdata.is_contiguous() ? qdata : qdata.contiguous();
  Tensor sc = materializeForGraph(e8m0);
  Fp4GemvParams params{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(block_size),
  };
  const std::string kname = "mxfp8_gemv_" + scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, xc, 0);
      bind_raw_buffer(enc, qc, 1);
      bind_raw_buffer(enc, sc, 2);
      bind_raw_buffer(enc, out, 3);
      [enc setBytes:&params length:sizeof(params) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N + 3) / 4),
                                            static_cast<NSUInteger>(M), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor dyn_quant_pack_4bit_weight_mps_kernel(
    const Tensor& weights,
    const Tensor& scales_zeros,
    const std::optional<Tensor>& bias,
    int64_t block_size,
    int64_t in_features,
    int64_t out_features) {
  if (weights.dtype() != DType::UInt8) {
    TP_THROW(TypeError, "_dyn_quant_pack_4bit_weight: weight must be UInt8");
  }
  if (weights.numel() != out_features * in_features / 2) {
    TP_THROW(ValueError,
             "_dyn_quant_pack_4bit_weight: packed weight size mismatch");
  }
  if (!(block_size == in_features ||
        (block_size % 32 == 0 && in_features % block_size == 0))) {
    TP_THROW(ValueError,
             "_dyn_quant_pack_4bit_weight: invalid block_size");
  }
  if (scales_zeros.numel() != out_features * (in_features / block_size)) {
    TP_THROW(ValueError,
             "_dyn_quant_pack_4bit_weight: scales_zeros size mismatch");
  }
  if (bias.has_value() && bias->numel() != out_features) {
    TP_THROW(ValueError, "_dyn_quant_pack_4bit_weight: bias length mismatch");
  }
  std::vector<Tensor> parts{
      weights.to(DType::Float32).reshape({weights.numel()}),
      scales_zeros.to(DType::Float32).reshape({scales_zeros.numel()}),
  };
  if (bias.has_value()) {
    parts.push_back(bias->to(DType::Float32).reshape({bias->numel()}));
  }
  return qops::cat(parts, 0);
}

Tensor dyn_quant_matmul_4bit_mps_kernel(
    const Tensor& inp,
    const Tensor& packed_weights,
    int64_t block_size,
    int64_t in_features,
    int64_t out_features) {
  if (inp.dtype() != DType::Float32 &&
      !(inp.dtype() == DType::BFloat16 && block_size == in_features)) {
    TP_THROW(TypeError,
             "_dyn_quant_matmul_4bit: input must be float32 or bfloat16 (channelwise)");
  }
  if (!(block_size == in_features ||
        (block_size % 32 == 0 && in_features % block_size == 0))) {
    TP_THROW(ValueError, "_dyn_quant_matmul_4bit: invalid block_size");
  }
  const int64_t M = inp.size(0);
  const int64_t weights_elements = out_features * in_features / 2;
  const int64_t scale_elements = out_features * (in_features / block_size);
  if (packed_weights.numel() < weights_elements + scale_elements) {
    TP_THROW(ValueError, "_dyn_quant_matmul_4bit: packed buffer too small");
  }
  Tensor packed = materializeForGraph(packed_weights.to(DType::Float32));
  Tensor codes = materializeForGraph(
      qops::narrow(packed, 0, 0, weights_elements).to(DType::UInt8));
  Tensor tail = qops::narrow(packed, 0, weights_elements,
                             packed.size(0) - weights_elements);
  Tensor scales = materializeForGraph(qops::narrow(tail, 0, 0, scale_elements));
  const int64_t bias_elements = tail.size(0) - scale_elements;
  const bool has_bias = bias_elements > 0;
  Tensor bias_t;
  if (has_bias) {
    if (bias_elements != out_features) {
      TP_THROW(ValueError, "_dyn_quant_matmul_4bit: bias length mismatch");
    }
    bias_t = materializeForGraph(
        qops::narrow(tail, 0, scale_elements, bias_elements));
  } else {
    bias_t = Tensor::zeros({1}, DType::Float32, inp.device());
  }
  Tensor xf = (inp.dtype() == DType::Float32)
                  ? materializeForGraph(inp)
                  : materializeForGraph(inp.to(DType::Float32));
  Tensor out = Tensor::empty({M, out_features}, DType::Float32, inp.device());
  if (M > 0 && out_features > 0) {
    DynQuant4BitParamsHost params{
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(in_features),
        static_cast<uint32_t>(out_features),
        static_cast<uint32_t>(block_size),
        has_bias ? 1u : 0u,
        0u,
    };
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso =
            lib().getPipelineStateForFunc("dyn_quant_matmul_4bit_f32");
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, xf, 0);
        bind_raw_buffer(enc, codes, 1);
        bind_raw_buffer(enc, scales, 2);
        bind_raw_buffer(enc, bias_t, 3);
        bind_raw_buffer(enc, out, 4);
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(M * out_features));
        mpsStream->endKernelCoalescing();
      }
    });
  }
  return (inp.dtype() == DType::Float32) ? out : out.to(inp.dtype());
}

// ---------------------------------------------------------------------------
// 5. Quantized Compute, Activations, Norm, Pool, Conv, Cat & Packed
// ---------------------------------------------------------------------------

Tensor quantized_binary_mps_impl(
    const Tensor& a, const Tensor& b,
    double a_scale, int64_t a_zp,
    double b_scale, int64_t b_zp,
    double out_scale, int64_t out_zp,
    uint32_t op, bool relu) {
  TP_CHECK(a.dtype() == b.dtype() && a.device() == b.device(),
           "quantized binary: operands must share dtype and device");
  TP_CHECK(op <= 3u, "quantized binary: invalid op");
  make_per_tensor_affine_quantizer(a_scale, a_zp, a.dtype());
  make_per_tensor_affine_quantizer(b_scale, b_zp, b.dtype());
  auto out_q = make_per_tensor_affine_quantizer(out_scale, out_zp, a.dtype());
  const auto shape = quant_broadcast_shape(
      static_cast<std::vector<int64_t>>(a.shape()),
      static_cast<std::vector<int64_t>>(b.shape()));
  Tensor out_codes =
      Tensor::empty(shape, underlying_storage(a.dtype()), a.device());
  Tensor out = quantized::make_qtensor(out_codes, std::move(out_q), a.dtype());
  if (out.numel() == 0) {
    return out;
  }
  Tensor ac = materializeForGraph(quantized::strip_quantizer(a));
  Tensor bc = materializeForGraph(quantized::strip_quantizer(b));
  QuantBinaryParamsHost params{};
  params.numel = static_cast<uint64_t>(out.numel());
  params.rank = static_cast<uint32_t>(shape.size());
  params.op = op;
  params.relu = relu ? 1u : 0u;
  params.a_scale = static_cast<float>(a_scale);
  params.b_scale = static_cast<float>(b_scale);
  params.inv_out_scale = 1.0f / static_cast<float>(out_scale);
  params.a_zp = a_zp;
  params.b_zp = b_zp;
  params.out_zp = out_zp;
  const int rank = static_cast<int>(shape.size());
  for (int d = rank - 1; d >= 0; --d) {
    params.dims[d] = shape[static_cast<size_t>(d)];
    const int ad = d - (rank - static_cast<int>(ac.dim()));
    const int bd = d - (rank - static_cast<int>(bc.dim()));
    params.a_strides[d] = (ad >= 0 && ac.size(ad) != 1) ? ac.stride(ad) : 0;
    params.b_strides[d] = (bd >= 0 && bc.size(bd) != 1) ? bc.stride(bd) : 0;
  }
  const std::string kname = "quant_binary_" + qstorage_metal_suffix(a.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, ac, 0);
      bind_raw_buffer(enc, bc, 1);
      bind_raw_buffer(enc, out, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.numel));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_add_mps_kernel(
    const Tensor& a, const Tensor& b, double as, int64_t az, double bs,
    int64_t bz, double os, int64_t oz) {
  return quantized_binary_mps_impl(a, b, as, az, bs, bz, os, oz, 0u, false);
}

Tensor quantized_sub_mps_kernel(
    const Tensor& a, const Tensor& b, double as, int64_t az, double bs,
    int64_t bz, double os, int64_t oz) {
  return quantized_binary_mps_impl(a, b, as, az, bs, bz, os, oz, 1u, false);
}

Tensor quantized_mul_mps_kernel(
    const Tensor& a, const Tensor& b, double as, int64_t az, double bs,
    int64_t bz, double os, int64_t oz) {
  return quantized_binary_mps_impl(a, b, as, az, bs, bz, os, oz, 2u, false);
}

Tensor quantized_div_mps_kernel(
    const Tensor& a, const Tensor& b, double as, int64_t az, double bs,
    int64_t bz, double os, int64_t oz) {
  return quantized_binary_mps_impl(a, b, as, az, bs, bz, os, oz, 3u, false);
}

Tensor quantized_binary_op_mps_kernel(
    const Tensor& a, const Tensor& b, double scale, int64_t zp, int64_t op,
    bool relu) {
  return quantized_binary_mps_impl(
      a, b, quantized::q_scale(a), quantized::q_zero_point(a),
      quantized::q_scale(b), quantized::q_zero_point(b), scale, zp,
      static_cast<uint32_t>(op), relu);
}

Tensor quantized_activation_mps_impl(
    const Tensor& input,
    double out_scale,
    int64_t out_zp,
    int32_t op,
    float slope = 0.0f,
    float alpha = 1.0f,
    float coeff = 1.0f,
    float in_coeff = 1.0f,
    int64_t code_lo = 0,
    int64_t code_hi = 0) {
  quantized::require_quantized(input, "quantized_activation");
  auto out_q = make_per_tensor_affine_quantizer(out_scale, out_zp, input.dtype());
  const double in_scale = quantized::q_scale(input);
  const int64_t in_zp = quantized::q_zero_point(input);
  Tensor x = materializeForGraph(quantized::strip_quantizer(input));
  Tensor out_codes = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()),
      underlying_storage(input.dtype()), input.device());
  Tensor out =
      quantized::make_qtensor(out_codes, std::move(out_q), input.dtype());
  if (input.numel() == 0) {
    return out;
  }
  QuantActivationParamsHost params{
      static_cast<uint64_t>(input.numel()),
      in_zp,
      out_zp,
      code_lo,
      code_hi,
      static_cast<float>(in_scale),
      1.0f / static_cast<float>(out_scale),
      op,
      slope,
      alpha,
      coeff,
      in_coeff,
  };
  const std::string kname =
      "quant_activation_" + qstorage_metal_suffix(input.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, x, 0);
      bind_raw_buffer(enc, out, 1);
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.numel));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_relu_mps_kernel(const Tensor& self) {
  return quantized_activation_mps_impl(
      self, quantized::q_scale(self), quantized::q_zero_point(self), 10);
}

Tensor quantized_relu6_mps_kernel(const Tensor& self) {
  const double sc = quantized::q_scale(self);
  const int64_t zp = quantized::q_zero_point(self);
  const float inv = 1.0f / static_cast<float>(sc);
  const auto bounds = quantized_range(self.dtype());
  int64_t hi = static_cast<int64_t>(std::nearbyint(6.0f * inv)) + zp;
  hi = std::min(bounds.second, std::max(bounds.first, hi));
  return quantized_activation_mps_impl(self, sc, zp, 11, 0.f, 0.f, 1.f, 1.f, zp, hi);
}

Tensor quantized_clamp_mps_kernel(
    const Tensor& self, double self_scale, int64_t self_zp, double out_scale,
    int64_t out_zp, const std::optional<Scalar>& min_v,
    const std::optional<Scalar>& max_v) {
  TP_CHECK(min_v.has_value() || max_v.has_value(),
           "quantized_clamp requires at least one bound");
  make_per_tensor_affine_quantizer(self_scale, self_zp, self.dtype());
  const float lo = min_v.has_value()
                       ? static_cast<float>(min_v->toDouble())
                       : -std::numeric_limits<float>::infinity();
  const float hi = max_v.has_value()
                       ? static_cast<float>(max_v->toDouble())
                       : std::numeric_limits<float>::infinity();
  return quantized_activation_mps_impl(self, out_scale, out_zp, 7, lo, hi);
}

Tensor quantized_leaky_relu_mps_kernel(const Tensor& self, double negative_slope,
                                       double output_scale, int64_t output_zp) {
  return quantized_activation_mps_impl(
      self, output_scale, output_zp, 0, static_cast<float>(negative_slope));
}

Tensor quantized_elu_mps_kernel(const Tensor& self, double output_scale,
                                int64_t output_zp, double alpha, double scale,
                                double input_scale) {
  return quantized_activation_mps_impl(
      self, output_scale, output_zp, 1, 0.0f, static_cast<float>(alpha),
      static_cast<float>(scale), static_cast<float>(input_scale));
}

Tensor quantized_hardswish_mps_kernel(const Tensor& self, double output_scale,
                                      int64_t output_zp) {
  return quantized_activation_mps_impl(self, output_scale, output_zp, 2);
}

Tensor quantized_hardsigmoid_mps_kernel(const Tensor& self, double output_scale,
                                        int64_t output_zp) {
  return quantized_activation_mps_impl(self, output_scale, output_zp, 3);
}

Tensor quantized_sigmoid_mps_kernel(const Tensor& self, double output_scale,
                                    int64_t output_zp) {
  return quantized_activation_mps_impl(self, output_scale, output_zp, 4);
}

Tensor quantized_tanh_mps_kernel(const Tensor& self, double output_scale,
                                 int64_t output_zp) {
  return quantized_activation_mps_impl(self, output_scale, output_zp, 5);
}

Tensor quantized_unary_mps_kernel(const Tensor& input, double scale,
                                  int64_t zero_point, int64_t operation,
                                  double a, double b) {
  return quantized_activation_mps_impl(
      input, scale, zero_point, static_cast<int32_t>(operation),
      static_cast<float>(a), static_cast<float>(b));
}

Tensor quantized_scalar_mps_kernel(const Tensor& input, double value,
                                   int64_t op, bool relu) {
  quantized::require_quantized(input, "quantized_scalar");
  TP_CHECK(std::isfinite(value), "quantized_scalar: value must be finite");
  TP_CHECK(op == 0 || op == 2,
           "quantized_scalar: op must be 0 (add) or 2 (mul)");
  const double s = quantized::q_scale(input);
  const int64_t z = quantized::q_zero_point(input);
  const auto bounds = quantized_range(input.dtype());
  const int64_t lo = bounds.first;
  const int64_t hi = bounds.second;
  double ys = s;
  int64_t yz = z;
  int64_t delta = 0;
  int32_t mode = 0;
  if (op == 0) {
    const double rounded = std::nearbyint(value / s);
    TP_CHECK(rounded >= -9.22e18 && rounded <= 9.22e18,
             "quantized_scalar: scalar delta exceeds integer range");
    delta = static_cast<int64_t>(rounded);
    const double shifted = static_cast<double>(z) - static_cast<double>(delta);
    if (shifted < static_cast<double>(lo)) {
      ys = (static_cast<double>(hi) - shifted) /
           (static_cast<double>(hi) - static_cast<double>(lo)) * s;
      yz = lo;
      mode = 3;
    } else if (shifted > static_cast<double>(hi)) {
      ys = (shifted - static_cast<double>(lo)) /
           (static_cast<double>(hi) - static_cast<double>(lo)) * s;
      yz = hi;
      mode = 3;
    } else {
      yz = z - delta;
    }
  } else if (value > 0.0) {
    ys = value * s;
  } else if (value == 0.0) {
    ys = 1.0;
    yz = 0;
    mode = 1;
  } else {
    ys = -value * s;
    yz = hi - (z - lo);
    mode = 2;
  }
  Tensor x = materializeForGraph(quantized::strip_quantizer(input));
  Tensor out_codes = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()),
      underlying_storage(input.dtype()), input.device());
  Tensor out = quantized::make_qtensor(
      out_codes, make_per_tensor_affine_quantizer(ys, yz, input.dtype()),
      input.dtype());
  if (input.numel() == 0) {
    return out;
  }
  QuantScalarParamsHost params{
      static_cast<uint64_t>(input.numel()),
      delta,
      z,
      yz,
      hi + lo,
      static_cast<float>(s / ys),
      mode,
      relu ? 1u : 0u,
      0u,
  };
  const std::string kname =
      "quant_scalar_" + qstorage_metal_suffix(input.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, x, 0);
      bind_raw_buffer(enc, out, 1);
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.numel));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor& quantized_scalar_out_mps_kernel(const Tensor& input, double value,
                                        int64_t op, Tensor& out, bool relu) {
  return write_qout(out, quantized_scalar_mps_kernel(input, value, op, relu));
}

Tensor quantized_cat_mps_impl(const std::vector<Tensor>& tensors,
                              int64_t dim,
                              std::optional<double> scale,
                              std::optional<int64_t> zero_point,
                              bool relu_fused) {
  if (tensors.empty()) {
    TP_THROW(ValueError, "quantized_cat: expected non-empty tensor list");
  }
  const DType dt = tensors[0].dtype();
  const int64_t ndim = tensors[0].dim();
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) {
    TP_THROW(ValueError, "quantized_cat: dim out of range");
  }
  int64_t concat_size = 0;
  for (const Tensor& t : tensors) {
    TP_CHECK(t.dtype() == dt && t.dim() == ndim,
             "quantized_cat: tensors must share dtype and rank");
    for (int64_t d = 0; d < ndim; ++d) {
      if (d != dim && t.size(d) != tensors[0].size(d)) {
        TP_THROW(ValueError,
                 "quantized_cat: non-concat dimensions must match");
      }
    }
    concat_size += t.size(dim);
  }
  const double out_scale =
      scale.has_value() ? *scale : quantized::q_scale(tensors[0]);
  const int64_t out_zp =
      zero_point.has_value() ? *zero_point : quantized::q_zero_point(tensors[0]);
  auto out_q = make_per_tensor_affine_quantizer(out_scale, out_zp, dt);
  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(tensors[0].shape());
  out_shape[static_cast<size_t>(dim)] = concat_size;
  Tensor out_codes =
      Tensor::empty(out_shape, underlying_storage(dt), tensors[0].device());
  Tensor out = quantized::make_qtensor(out_codes, std::move(out_q), dt);
  if (out.numel() == 0) {
    return out;
  }
  int64_t outer = 1;
  for (int64_t d = 0; d < dim; ++d) outer *= out_shape[static_cast<size_t>(d)];
  int64_t inner = 1;
  for (int64_t d = dim + 1; d < ndim; ++d) inner *= out_shape[static_cast<size_t>(d)];
  const int64_t concat_inner = concat_size * inner;
  const std::string kname = "quant_cat_" + qstorage_metal_suffix(dt);
  MPSStream* mpsStream = getCurrentMPSStream();
  int64_t offset = 0;
  for (const Tensor& t : tensors) {
    const int64_t seg = t.size(dim);
    const int64_t total = outer * seg * inner;
    if (total > 0) {
      Tensor tc = materializeForGraph(quantized::strip_quantizer(t));
      const double in_scale = quantized::q_scale(t);
      const int64_t in_zp = quantized::q_zero_point(t);
      const bool same = (in_scale == out_scale && in_zp == out_zp);
      QuantCatParamsHost params{
          static_cast<uint64_t>(total),
          static_cast<uint64_t>(seg * inner),
          static_cast<uint64_t>(concat_inner),
          static_cast<uint64_t>(offset * inner),
          in_zp,
          out_zp,
          static_cast<float>(in_scale),
          1.0f / static_cast<float>(out_scale),
          same ? 1u : 0u,
          relu_fused ? 1u : 0u,
      };
      run_serialized(mpsStream->queue(), ^{
        @autoreleasepool {
          id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
          id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
          [enc setComputePipelineState:pso];
          bind_raw_buffer(enc, tc, 0);
          bind_raw_buffer(enc, out, 1);
          [enc setBytes:&params length:sizeof(params) atIndex:2];
          mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
          mpsStream->endKernelCoalescing();
        }
      });
    }
    offset += seg;
  }
  return out;
}

Tensor quantized_cat_mps_kernel(const std::vector<Tensor>& tensors,
                                int64_t dim,
                                std::optional<double> scale,
                                std::optional<int64_t> zero_point) {
  return quantized_cat_mps_impl(tensors, dim, scale, zero_point, false);
}

Tensor quantized_cat_relu_mps_kernel(const std::vector<Tensor>& tensors,
                                     int64_t dim,
                                     std::optional<double> scale,
                                     std::optional<int64_t> zero_point) {
  return quantized_cat_mps_impl(tensors, dim, scale, zero_point, true);
}

Tensor quantized_linear_mps_kernel(
    const Tensor& input,
    const Tensor& weight,
    double input_scale,
    int64_t input_zero_point,
    const Tensor& weight_scales,
    const Tensor& weight_zero_points,
    const std::optional<Tensor>& bias,
    double out_scale,
    int64_t out_zero_point) {
  if (input.dtype() != DType::QInt8 || weight.dtype() != DType::QInt8) {
    TP_THROW(TypeError,
             "quantized_linear: activations and weights must be QInt8");
  }
  if (input.dim() != 2 || weight.dim() != 2) {
    TP_THROW(ValueError, "quantized_linear: expected 2-D activations and weights");
  }
  if (!(input_scale > 0.0) || !(out_scale > 0.0)) {
    TP_THROW(ValueError, "quantized_linear: scales must be positive");
  }
  if (input.size(1) != weight.size(1)) {
    TP_THROW(ValueError, "quantized_linear: K dimension mismatch");
  }
  const int64_t out_features = weight.size(0);
  if (weight_scales.dim() != 1 || weight_scales.size(0) != out_features ||
      weight_zero_points.shape() != weight_scales.shape()) {
    TP_THROW(ValueError,
             "quantized_linear: weight scales/zero_points length mismatch");
  }
  Tensor x = materializeForGraph(quantized::strip_quantizer(input));
  Tensor w = materializeForGraph(quantized::strip_quantizer(weight));
  Tensor sc = (weight_scales.dtype() == DType::Float32)
                  ? materializeForGraph(weight_scales)
                  : materializeForGraph(weight_scales.to(DType::Float32));
  Tensor zp = (weight_zero_points.dtype() == DType::Int64)
                  ? materializeForGraph(weight_zero_points)
                  : materializeForGraph(weight_zero_points.to(DType::Int64));
  synchronizeHostAccess();
  void* zbuf = getMTLBufferFromPointer(zp.impl()->storage().data());
  const auto* zp_ptr =
      static_cast<const int64_t*>([(__bridge id<MTLBuffer>)zbuf contents]) +
      zp.storage_offset();
  for (int64_t n = 0; n < out_features; ++n) {
    if (zp_ptr[n] < -128 || zp_ptr[n] > 127) {
      TP_THROW(ValueError, "quantized_linear: weight zero_point out of Int8 range");
    }
  }
  Tensor bias_f;
  if (bias.has_value()) {
    if (!isFloatingType(bias->dtype()) || bias->dim() != 1 ||
        bias->size(0) != out_features) {
      TP_THROW(ValueError,
               "quantized_linear: bias must be 1-D float of length out_features");
    }
    bias_f = (bias->dtype() == DType::Float32)
                 ? materializeForGraph(*bias)
                 : materializeForGraph(bias->to(DType::Float32));
  } else {
    bias_f = Tensor::zeros({out_features}, DType::Float32, x.device());
  }
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  Tensor out_codes = Tensor::empty({M, out_features}, DType::Int8, x.device());
  Tensor out = quantized::make_qtensor(
      out_codes,
      make_per_tensor_affine_quantizer(out_scale, out_zero_point, DType::QInt8),
      DType::QInt8);
  const int64_t total = M * out_features;
  if (total == 0) {
    return out;
  }
  QuantLinearParamsHost params{
      static_cast<uint64_t>(total),
      static_cast<uint64_t>(K),
      static_cast<uint64_t>(out_features),
      input_zero_point,
      out_zero_point,
      static_cast<float>(input_scale),
      1.0f / static_cast<float>(out_scale),
  };
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso =
          lib().getPipelineStateForFunc("quant_linear_qint8");
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, x, 0);
      bind_raw_buffer(enc, w, 1);
      bind_raw_buffer(enc, sc, 2);
      bind_raw_buffer(enc, zp, 3);
      bind_raw_buffer(enc, bias_f, 4);
      bind_raw_buffer(enc, out, 5);
      [enc setBytes:&params length:sizeof(params) atIndex:6];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_linear_dynamic_mps_kernel(
    const Tensor& input,
    const Tensor& weight,
    const Tensor& weight_scales,
    const Tensor& weight_zero_points,
    const std::optional<Tensor>& bias,
    bool reduce_range) {
  (void)reduce_range;
  if (weight.dtype() != DType::QInt8) {
    TP_THROW(TypeError, "quantized_linear_dynamic: weight must be QInt8");
  }
  if (input.dim() != 2 || weight.dim() != 2 || input.size(1) != weight.size(1)) {
    TP_THROW(ValueError,
             "quantized_linear_dynamic: expected 2-D [M,K] and [N,K]");
  }
  if (input.dtype() != DType::Float32) {
    TP_THROW(TypeError, "quantized_linear_dynamic: input must be Float32");
  }
  const int64_t out_features = weight.size(0);
  if (weight_scales.dim() != 1 || weight_scales.size(0) != out_features ||
      weight_zero_points.shape() != weight_scales.shape()) {
    TP_THROW(ValueError,
             "quantized_linear_dynamic: weight scales/zero_points length mismatch");
  }
  Tensor x = materializeForGraph(input);
  Tensor w = materializeForGraph(quantized::strip_quantizer(weight));
  Tensor sc = (weight_scales.dtype() == DType::Float32)
                  ? materializeForGraph(weight_scales)
                  : materializeForGraph(weight_scales.to(DType::Float32));
  Tensor zp = (weight_zero_points.dtype() == DType::Int64)
                  ? materializeForGraph(weight_zero_points)
                  : materializeForGraph(weight_zero_points.to(DType::Int64));
  synchronizeHostAccess();
  void* zbuf = getMTLBufferFromPointer(zp.impl()->storage().data());
  const auto* zp_ptr =
      static_cast<const int64_t*>([(__bridge id<MTLBuffer>)zbuf contents]) +
      zp.storage_offset();
  for (int64_t n = 0; n < out_features; ++n) {
    if (zp_ptr[n] < -128 || zp_ptr[n] > 127) {
      TP_THROW(ValueError,
               "quantized_linear_dynamic: weight zero_point out of Int8 range");
    }
  }
  Tensor bias_f;
  if (bias.has_value()) {
    if (!isFloatingType(bias->dtype()) || bias->dim() != 1 ||
        bias->size(0) != out_features) {
      TP_THROW(ValueError,
               "quantized_linear_dynamic: bias must be 1-D float of length out_features");
    }
    bias_f = (bias->dtype() == DType::Float32)
                 ? materializeForGraph(*bias)
                 : materializeForGraph(bias->to(DType::Float32));
  } else {
    bias_f = Tensor::zeros({out_features}, DType::Float32, x.device());
  }
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  Tensor out = Tensor::empty({M, out_features}, DType::Float32, x.device());
  const int64_t total = M * out_features;
  if (total == 0 || K == 0) {
    if (total > 0) out.zero_();
    return out;
  }
  Tensor xs = Tensor::empty({M}, DType::Float32, x.device());
  Tensor xzp = Tensor::empty({M}, DType::Int64, x.device());
  Tensor xq = Tensor::empty({M, K}, DType::Int8, x.device());
  QuantDynRowParamsHost rparams{static_cast<uint64_t>(M), static_cast<uint64_t>(K)};
  QuantLinearParamsHost lparams{
      static_cast<uint64_t>(total),
      static_cast<uint64_t>(K),
      static_cast<uint64_t>(out_features),
      0,
      0,
      1.0f,
      1.0f,
  };
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso1 =
          lib().getPipelineStateForFunc("quant_dynamic_row_qint8");
      [enc setComputePipelineState:pso1];
      bind_raw_buffer(enc, x, 0);
      bind_raw_buffer(enc, xs, 1);
      bind_raw_buffer(enc, xzp, 2);
      bind_raw_buffer(enc, xq, 3);
      [enc setBytes:&rparams length:sizeof(rparams) atIndex:4];
      mtl_dispatch1DJob(enc, pso1, static_cast<NSUInteger>(M));

      id<MTLComputePipelineState> pso2 =
          lib().getPipelineStateForFunc("quant_linear_dynamic_qint8");
      [enc setComputePipelineState:pso2];
      bind_raw_buffer(enc, xq, 0);
      bind_raw_buffer(enc, xzp, 1);
      bind_raw_buffer(enc, xs, 2);
      bind_raw_buffer(enc, w, 3);
      bind_raw_buffer(enc, sc, 4);
      bind_raw_buffer(enc, zp, 5);
      bind_raw_buffer(enc, bias_f, 6);
      bind_raw_buffer(enc, out, 7);
      [enc setBytes:&lparams length:sizeof(lparams) atIndex:8];
      mtl_dispatch1DJob(enc, pso2, static_cast<NSUInteger>(total));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_conv3d_mps_kernel(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    double input_scale,
    int64_t input_zero_point,
    double weight_scale,
    int64_t weight_zero_point,
    double out_scale,
    int64_t out_zero_point,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups) {
  if (input.dtype() != DType::QInt8 || weight.dtype() != DType::QInt8) {
    TP_THROW(TypeError, "quantized_conv3d: activations and weights must be QInt8");
  }
  if (!(out_scale > 0.0)) {
    TP_THROW(ValueError, "quantized_conv3d: out_scale must be positive");
  }
  if (input.dim() != 5 || weight.dim() != 5) {
    TP_THROW(ValueError, "quantized_conv3d: expected 5-D inputs");
  }
  const int64_t N = input.size(0), C = input.size(1);
  const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
  const int64_t M = weight.size(0), Cg = weight.size(1);
  const int64_t kD = weight.size(2), kH = weight.size(3), kW = weight.size(4);
  const int64_t sD = stride.empty() ? 1 : stride[0];
  const int64_t sH = stride.size() > 1 ? stride[1] : sD;
  const int64_t sW = stride.size() > 2 ? stride[2] : sD;
  const int64_t pD = padding.empty() ? 0 : padding[0];
  const int64_t pH = padding.size() > 1 ? padding[1] : pD;
  const int64_t pW = padding.size() > 2 ? padding[2] : pD;
  const int64_t dD = dilation.empty() ? 1 : dilation[0];
  const int64_t dH = dilation.size() > 1 ? dilation[1] : dD;
  const int64_t dW = dilation.size() > 2 ? dilation[2] : dD;
  if (groups <= 0 || M % groups != 0 || C % groups != 0 || Cg != C / groups) {
    TP_THROW(ValueError, "quantized_conv3d: invalid groups");
  }
  const int64_t OD = (D + 2 * pD - dD * (kD - 1) - 1) / sD + 1;
  const int64_t OH = (H + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
  const int64_t OW = (W + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
  Tensor out_codes =
      Tensor::empty({N, M, OD, OH, OW}, DType::Int8, input.device());
  Tensor out = quantized::make_qtensor(
      out_codes,
      make_per_tensor_affine_quantizer(out_scale, out_zero_point, DType::QInt8),
      DType::QInt8);
  const int64_t total = N * M * OD * OH * OW;
  if (total == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(quantized::strip_quantizer(input));
  Tensor w_c = materializeForGraph(quantized::strip_quantizer(weight));
  const bool has_bias = bias.has_value() && bias->defined();
  Tensor b_c = has_bias
                   ? ((bias->dtype() == DType::Float32)
                          ? materializeForGraph(*bias)
                          : materializeForGraph(bias->to(DType::Float32)))
                   : Tensor::zeros({1}, DType::Float32, input.device());
  QuantConvParamsHost params{
      static_cast<uint64_t>(total),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(Cg),
      static_cast<uint32_t>(kD),
      static_cast<uint32_t>(kH),
      static_cast<uint32_t>(kW),
      static_cast<uint32_t>(OD),
      static_cast<uint32_t>(OH),
      static_cast<uint32_t>(OW),
      static_cast<uint32_t>(groups),
      static_cast<int32_t>(sD),
      static_cast<int32_t>(sH),
      static_cast<int32_t>(sW),
      static_cast<int32_t>(pD),
      static_cast<int32_t>(pH),
      static_cast<int32_t>(pW),
      static_cast<int32_t>(dD),
      static_cast<int32_t>(dH),
      static_cast<int32_t>(dW),
      has_bias ? 1u : 0u,
      input_zero_point,
      weight_zero_point,
      out_zero_point,
      static_cast<float>(input_scale * weight_scale),
      1.0f / static_cast<float>(out_scale),
  };
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso =
          lib().getPipelineStateForFunc("quant_conv3d_qint8");
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, in_c, 0);
      bind_raw_buffer(enc, w_c, 1);
      bind_raw_buffer(enc, b_c, 2);
      bind_raw_buffer(enc, out, 3);
      [enc setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_conv2d_mps_kernel(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    double input_scale,
    int64_t input_zero_point,
    double weight_scale,
    int64_t weight_zero_point,
    double out_scale,
    int64_t out_zero_point,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups) {
  if (input.dim() != 4 || weight.dim() != 4) {
    TP_THROW(ValueError, "quantized_conv2d: expected 4-D inputs");
  }
  const int64_t N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
  const int64_t M = weight.size(0), Cg = weight.size(1), kH = weight.size(2), kW = weight.size(3);
  Tensor in5 = quantized::make_qtensor(
      materializeForGraph(quantized::strip_quantizer(input)).view({N, C, 1, H, W}),
      input.impl()->quantizer(), input.dtype());
  Tensor w5 = quantized::make_qtensor(
      materializeForGraph(quantized::strip_quantizer(weight)).view({M, Cg, 1, kH, kW}),
      weight.impl()->quantizer(), weight.dtype());
  const int64_t sH = stride.empty() ? 1 : stride[0];
  const int64_t sW = stride.size() > 1 ? stride[1] : sH;
  const int64_t pH = padding.empty() ? 0 : padding[0];
  const int64_t pW = padding.size() > 1 ? padding[1] : pH;
  const int64_t dH = dilation.empty() ? 1 : dilation[0];
  const int64_t dW = dilation.size() > 1 ? dilation[1] : dH;
  Tensor out5 = quantized_conv3d_mps_kernel(
      in5, w5, bias, input_scale, input_zero_point, weight_scale,
      weight_zero_point, out_scale, out_zero_point, {1, sH, sW}, {0, pH, pW},
      {1, dH, dW}, groups);
  const int64_t OH = out5.size(3), OW = out5.size(4);
  Tensor out4_codes = quantized::strip_quantizer(out5).view({N, M, OH, OW});
  return quantized::make_qtensor(out4_codes, out5.impl()->quantizer(), DType::QInt8);
}

Tensor quantized_conv1d_mps_kernel(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    double input_scale,
    int64_t input_zero_point,
    double weight_scale,
    int64_t weight_zero_point,
    double out_scale,
    int64_t out_zero_point,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups) {
  if (input.dim() != 3 || weight.dim() != 3) {
    TP_THROW(ValueError, "quantized_conv1d: expected 3-D inputs");
  }
  const int64_t N = input.size(0), C = input.size(1), L = input.size(2);
  const int64_t O = weight.size(0), Cg = weight.size(1), kW = weight.size(2);
  Tensor in5 = quantized::make_qtensor(
      materializeForGraph(quantized::strip_quantizer(input)).view({N, C, 1, 1, L}),
      input.impl()->quantizer(), input.dtype());
  Tensor w5 = quantized::make_qtensor(
      materializeForGraph(quantized::strip_quantizer(weight)).view({O, Cg, 1, 1, kW}),
      weight.impl()->quantizer(), weight.dtype());
  const int64_t sW = stride.empty() ? 1 : stride[0];
  const int64_t pW = padding.empty() ? 0 : padding[0];
  const int64_t dW = dilation.empty() ? 1 : dilation[0];
  Tensor out5 = quantized_conv3d_mps_kernel(
      in5, w5, bias, input_scale, input_zero_point, weight_scale,
      weight_zero_point, out_scale, out_zero_point, {1, 1, sW}, {0, 0, pW},
      {1, 1, dW}, groups);
  const int64_t OL = out5.size(4);
  Tensor out3_codes = quantized::strip_quantizer(out5).view({N, O, OL});
  return quantized::make_qtensor(out3_codes, out5.impl()->quantizer(), DType::QInt8);
}

std::tuple<Tensor, Tensor> quantized_conv2d_prepack_mps_kernel(
    const Tensor& weight,
    const Tensor& weight_scales,
    const Tensor& weight_zero_points,
    const std::optional<Tensor>& bias,
    bool transposed) {
  TP_CHECK(weight.dim() == 4, "quantized_conv2d_prepack: expected 4-D weight");
  TP_CHECK(weight_scales.dim() == 1 &&
               weight_zero_points.shape() == weight_scales.shape(),
           "quantized_conv2d_prepack: scales/zero_points must be equal 1-D");
  const int64_t O_raw = weight.size(0);
  const int64_t C_raw = weight.size(1);
  const int64_t param_ch = transposed ? C_raw : O_raw;
  TP_CHECK(weight_scales.size(0) == param_ch,
           "quantized_conv2d_prepack: scales length mismatch");
  Tensor wf = quantized::is_quantized(weight)
                  ? quantized::strip_quantizer(weight).to(DType::Float32)
                  : weight.to(DType::Float32);
  std::vector<int64_t> param_shape =
      transposed ? std::vector<int64_t>{1, C_raw, 1, 1}
                 : std::vector<int64_t>{O_raw, 1, 1, 1};
  Tensor sc = weight_scales.to(DType::Float32).reshape(param_shape);
  Tensor zp = weight_zero_points.to(DType::Float32).reshape(param_shape);
  Tensor wq = qops::mul(qops::sub(wf, zp), sc).contiguous();
  Tensor bias_packed;
  if (bias.has_value()) {
    bias_packed = bias->to(DType::Float32).contiguous();
  }
  return {wq, bias_packed};
}

std::tuple<Tensor, Tensor> quantized_conv2d_unpack_mps_kernel(
    const Tensor& weight_packed,
    const Tensor& bias_packed,
    const std::vector<int64_t>& weight_sizes,
    bool transposed,
    bool depthwise) {
  (void)transposed;
  (void)depthwise;
  TP_CHECK(weight_sizes.size() == 4,
           "quantized_conv2d_unpack: expected 4-D weight_sizes");
  Tensor w = weight_packed.reshape(weight_sizes).contiguous();
  Tensor b = bias_packed.defined() ? bias_packed.contiguous() : Tensor();
  return {w, b};
}

Tensor quantized_pool_nd_mps_impl(
    const Tensor& input,
    const std::vector<int64_t>& kernel_in,
    const std::vector<int64_t>& stride_in,
    const std::vector<int64_t>& pad_in,
    const std::vector<int64_t>& dil_in,
    bool ceil_mode,
    bool include_pad,
    std::optional<int64_t> divisor_override,
    uint32_t mode) {
  quantized::require_quantized(input, "quantized_pool");
  const int rank = static_cast<int>(kernel_in.size());
  TP_CHECK(rank >= 1 && rank <= 3 &&
               (input.dim() == rank + 1 || input.dim() == rank + 2),
           "quantized_pool: invalid spatial rank");
  const auto stride =
      stride_in.empty() ? kernel_in : qpool_expand_param(stride_in, rank, 1);
  const auto pad = qpool_expand_param(pad_in, rank, 0);
  const auto dil = qpool_expand_param(dil_in, rank, 1);
  int64_t in_d[3] = {1, 1, 1};
  int64_t out_d[3] = {1, 1, 1};
  int64_t k_d[3] = {1, 1, 1};
  int64_t s_d[3] = {1, 1, 1};
  int64_t p_d[3] = {0, 0, 0};
  int64_t dl_d[3] = {1, 1, 1};
  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(input.shape());
  for (int d = 0; d < rank; ++d) {
    const int j = 3 - rank + d;
    in_d[j] = input.size(input.dim() - rank + d);
    if (mode == 1u) {
      out_d[j] = kernel_in[static_cast<size_t>(d)];
    } else {
      k_d[j] = kernel_in[static_cast<size_t>(d)];
      s_d[j] = stride[static_cast<size_t>(d)];
      p_d[j] = pad[static_cast<size_t>(d)];
      dl_d[j] = dil[static_cast<size_t>(d)];
      const int64_t num =
          in_d[j] + 2 * p_d[j] - dl_d[j] * (k_d[j] - 1) - 1 +
          (ceil_mode ? (s_d[j] - 1) : 0);
      int64_t o = static_cast<int64_t>(
                      std::floor(static_cast<double>(num) /
                                 static_cast<double>(s_d[j]))) +
                  1;
      if (ceil_mode && (o - 1) * s_d[j] >= in_d[j] + p_d[j]) {
        --o;
      }
      TP_CHECK(o > 0, "quantized_pool: output dimension must be positive");
      out_d[j] = o;
    }
    out_shape[static_cast<size_t>(input.dim() - rank + d)] = out_d[j];
  }
  const int64_t NC =
      (input.dim() == rank + 2) ? (input.size(0) * input.size(1)) : input.size(0);
  Tensor out_codes =
      Tensor::empty(out_shape, underlying_storage(input.dtype()), input.device());
  Tensor out = quantized::make_qtensor(
      out_codes, input.impl()->quantizer(), input.dtype());
  if (out.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(quantized::strip_quantizer(input));
  QuantPoolNDParamsHost params{
      static_cast<uint64_t>(out.numel()),
      static_cast<uint32_t>(NC),
      static_cast<uint32_t>(in_d[0]),
      static_cast<uint32_t>(in_d[1]),
      static_cast<uint32_t>(in_d[2]),
      static_cast<uint32_t>(out_d[0]),
      static_cast<uint32_t>(out_d[1]),
      static_cast<uint32_t>(out_d[2]),
      static_cast<uint32_t>(k_d[0]),
      static_cast<uint32_t>(k_d[1]),
      static_cast<uint32_t>(k_d[2]),
      static_cast<uint32_t>(s_d[0]),
      static_cast<uint32_t>(s_d[1]),
      static_cast<uint32_t>(s_d[2]),
      static_cast<uint32_t>(p_d[0]),
      static_cast<uint32_t>(p_d[1]),
      static_cast<uint32_t>(p_d[2]),
      static_cast<uint32_t>(dl_d[0]),
      static_cast<uint32_t>(dl_d[1]),
      static_cast<uint32_t>(dl_d[2]),
      mode,
      include_pad ? 1u : 0u,
      static_cast<int32_t>(divisor_override.value_or(0)),
      quantized::q_zero_point(input),
  };
  const std::string kname =
      "quant_pool_nd_" + qstorage_metal_suffix(input.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, in_c, 0);
      bind_raw_buffer(enc, out, 1);
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.total));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_max_pool1d_mps_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
  return quantized_pool_nd_mps_impl(
      self, kernel_size, stride, padding, dilation, ceil_mode, false,
      std::nullopt, 2u);
}

Tensor& quantized_max_pool1d_out_mps_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode, Tensor& out) {
  return write_qout(out, quantized_max_pool1d_mps_kernel(
                             self, kernel_size, stride, padding, dilation,
                             ceil_mode));
}

Tensor quantized_max_pool2d_mps_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
  const auto k = (kernel_size.size() == 1)
                     ? std::vector<int64_t>(2, kernel_size[0])
                     : kernel_size;
  return quantized_pool_nd_mps_impl(self, k, stride, padding, dilation,
                                    ceil_mode, false, std::nullopt, 2u);
}

Tensor& quantized_max_pool2d_out_mps_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode, Tensor& out) {
  return write_qout(out, quantized_max_pool2d_mps_kernel(
                             self, kernel_size, stride, padding, dilation,
                             ceil_mode));
}

Tensor quantized_max_pool3d_mps_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
  const auto k = (kernel_size.size() == 1)
                     ? std::vector<int64_t>(3, kernel_size[0])
                     : kernel_size;
  return quantized_pool_nd_mps_impl(self, k, stride, padding, dilation,
                                    ceil_mode, false, std::nullopt, 2u);
}

Tensor& quantized_max_pool3d_out_mps_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode, Tensor& out) {
  return write_qout(out, quantized_max_pool3d_mps_kernel(
                             self, kernel_size, stride, padding, dilation,
                             ceil_mode));
}

Tensor quantized_avg_pool_mps_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    bool ceil_mode, bool count_include_pad,
    std::optional<int64_t> divisor_override) {
  return quantized_pool_nd_mps_impl(input, kernel_size, stride, padding, {},
                                    ceil_mode, count_include_pad,
                                    divisor_override, 0u);
}

Tensor quantized_adaptive_avg_pool_mps_kernel(
    const Tensor& input, const std::vector<int64_t>& output_size) {
  return quantized_pool_nd_mps_impl(input, output_size, {}, {}, {}, false,
                                    false, std::nullopt, 1u);
}

Tensor quantized_batch_norm_mps_impl(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const Tensor& mean,
    const Tensor& var,
    double eps,
    double output_scale,
    int64_t output_zero_point,
    bool relu) {
  quantized::require_quantized(input, "quantized_batch_norm");
  TP_CHECK(input.dim() >= 2 && input.dim() <= 5,
           "quantized_batch_norm: expected rank 2..5");
  const int64_t C = input.size(1);
  auto out_q = make_per_tensor_affine_quantizer(output_scale, output_zero_point,
                                                input.dtype());
  Tensor out_codes = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()),
      underlying_storage(input.dtype()), input.device());
  Tensor out =
      quantized::make_qtensor(out_codes, std::move(out_q), input.dtype());
  if (input.numel() == 0) {
    return out;
  }
  Tensor x = materializeForGraph(quantized::strip_quantizer(input));
  Tensor w = weight.has_value()
                 ? materializeForGraph(weight->to(DType::Float32))
                 : Tensor::ones({C}, DType::Float32, input.device());
  Tensor b = bias.has_value()
                 ? materializeForGraph(bias->to(DType::Float32))
                 : Tensor::zeros({C}, DType::Float32, input.device());
  Tensor m = materializeForGraph(mean.to(DType::Float32));
  Tensor v = materializeForGraph(var.to(DType::Float32));
  int64_t spatial = 1;
  for (int64_t d = 2; d < input.dim(); ++d) spatial *= input.size(d);
  QuantBatchNormParamsHost params{
      static_cast<uint64_t>(input.numel()),
      static_cast<uint64_t>(C),
      static_cast<uint64_t>(spatial),
      quantized::q_zero_point(input),
      output_zero_point,
      static_cast<float>(quantized::q_scale(input)),
      static_cast<float>(output_scale),
      static_cast<float>(eps),
      relu ? 1u : 0u,
      0u,
  };
  const std::string kname =
      "quant_batch_norm_" + qstorage_metal_suffix(input.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, x, 0);
      bind_raw_buffer(enc, w, 1);
      bind_raw_buffer(enc, b, 2);
      bind_raw_buffer(enc, m, 3);
      bind_raw_buffer(enc, v, 4);
      bind_raw_buffer(enc, out, 5);
      [enc setBytes:&params length:sizeof(params) atIndex:6];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.total));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_batch_norm_mps_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const Tensor& mean, const Tensor& var,
    double eps, double output_scale, int64_t output_zero_point) {
  return quantized_batch_norm_mps_impl(input, weight, bias, mean, var, eps,
                                       output_scale, output_zero_point, false);
}

Tensor& quantized_batch_norm_out_mps_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const Tensor& mean, const Tensor& var,
    double eps, double output_scale, int64_t output_zero_point, Tensor& out) {
  return write_qout(out, quantized_batch_norm_mps_kernel(
                             input, weight, bias, mean, var, eps, output_scale,
                             output_zero_point));
}

Tensor quantized_batch_norm_relu_mps_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const Tensor& mean, const Tensor& var,
    double eps, double output_scale, int64_t output_zero_point) {
  return quantized_batch_norm_mps_impl(input, weight, bias, mean, var, eps,
                                       output_scale, output_zero_point, true);
}

Tensor quantized_norm_mps_impl(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const quant::NormalizationGeometry& geometry,
    double eps,
    double output_scale,
    int64_t output_zero_point) {
  auto out_q = make_per_tensor_affine_quantizer(output_scale, output_zero_point,
                                                input.dtype());
  Tensor out_codes = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()),
      underlying_storage(input.dtype()), input.device());
  Tensor out =
      quantized::make_qtensor(out_codes, std::move(out_q), input.dtype());
  if (out.numel() == 0) {
    return out;
  }
  Tensor x = materializeForGraph(quantized::strip_quantizer(input));
  const bool has_w = weight.has_value() && weight->defined();
  const bool has_b = bias.has_value() && bias->defined();
  Tensor w = has_w ? materializeForGraph(weight->to(DType::Float32))
                   : Tensor::zeros({1}, DType::Float32, input.device());
  Tensor b = has_b ? materializeForGraph(bias->to(DType::Float32))
                   : Tensor::zeros({1}, DType::Float32, input.device());
  QuantNormGroupParamsHost params{
      static_cast<uint64_t>(geometry.groups),
      static_cast<uint64_t>(geometry.elements),
      static_cast<uint64_t>(geometry.channels),
      static_cast<uint64_t>(geometry.channel_groups),
      geometry.affine_per_channel ? 1u : 0u,
      has_w ? 1u : 0u,
      has_b ? 1u : 0u,
      static_cast<float>(eps),
      static_cast<float>(quantized::q_scale(input)),
      1.0f / static_cast<float>(output_scale),
      quantized::q_zero_point(input),
      output_zero_point,
  };
  const std::string kname =
      "quant_norm_groups_" + qstorage_metal_suffix(input.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, x, 0);
      bind_raw_buffer(enc, w, 1);
      bind_raw_buffer(enc, b, 2);
      bind_raw_buffer(enc, out, 3);
      [enc setBytes:&params length:sizeof(params) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(
                                    static_cast<NSUInteger>(geometry.groups), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_layer_norm_mps_kernel(
    const Tensor& input,
    const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps,
    double output_scale,
    int64_t output_zero_point) {
  auto g = quant::layer_norm_geometry(input, normalized_shape, weight, bias);
  return quantized_norm_mps_impl(input, weight, bias, g, eps, output_scale,
                                 output_zero_point);
}

Tensor quantized_group_norm_mps_kernel(
    const Tensor& input,
    int64_t num_groups,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps,
    double output_scale,
    int64_t output_zero_point) {
  auto g = quant::group_norm_geometry(input, num_groups, weight, bias);
  return quantized_norm_mps_impl(input, weight, bias, g, eps, output_scale,
                                 output_zero_point);
}

Tensor quantized_instance_norm_mps_kernel(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps,
    double output_scale,
    int64_t output_zero_point) {
  auto g = quant::instance_norm_geometry(input, weight, bias);
  return quantized_norm_mps_impl(input, weight, bias, g, eps, output_scale,
                                 output_zero_point);
}

Tensor quantized_softmax_mps_kernel(const Tensor& input,
                                    int64_t dim,
                                    double scale,
                                    int64_t zero_point) {
  quantized::require_quantized(input, "quantized_softmax");
  const int64_t rank = std::max<int64_t>(input.dim(), 1);
  if (dim < 0) dim += rank;
  TP_CHECK(dim >= 0 && dim < rank, "quantized_softmax: invalid dim");
  auto out_q = make_per_tensor_affine_quantizer(scale, zero_point, input.dtype());
  Tensor out_codes = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()),
      underlying_storage(input.dtype()), input.device());
  Tensor out =
      quantized::make_qtensor(out_codes, std::move(out_q), input.dtype());
  const int64_t width = (input.dim() > 0) ? input.size(dim) : 1;
  if (out.numel() == 0 || width == 0) {
    return out;
  }
  int64_t inner = 1;
  for (int64_t d = dim + 1; d < input.dim(); ++d) inner *= input.size(d);
  Tensor x = materializeForGraph(quantized::strip_quantizer(input));
  const int64_t num_rows = input.numel() / width;
  QuantSoftmaxParamsHost params{
      static_cast<uint64_t>(num_rows),
      static_cast<uint64_t>(width),
      static_cast<uint64_t>(inner),
      zero_point,
      static_cast<float>(quantized::q_scale(input)),
      1.0f / static_cast<float>(scale),
  };
  const std::string kname =
      "quant_softmax_" + qstorage_metal_suffix(input.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, x, 0);
      bind_raw_buffer(enc, out, 1);
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_rows));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

Tensor quantized_matmul_mps_kernel(const Tensor& a,
                                   const Tensor& b,
                                   double scale,
                                   int64_t zero_point) {
  quantized::require_quantized(a, "quantized_matmul");
  quantized::require_quantized(b, "quantized_matmul");
  TP_CHECK(a.dtype() == b.dtype() && a.device() == b.device(),
           "quantized_matmul: operands must share dtype and device");
  TP_CHECK(a.dim() >= 1 && b.dim() >= 1,
           "quantized_matmul: expected non-scalar operands");
  const int64_t M = (a.dim() == 1) ? 1 : a.size(a.dim() - 2);
  const int64_t K = a.size(a.dim() - 1);
  const int64_t N = (b.dim() == 1) ? 1 : b.size(b.dim() - 1);
  TP_CHECK(K == b.size((b.dim() == 1) ? 0 : (b.dim() - 2)),
           "quantized_matmul: inner dimensions do not match");
  auto ashape = static_cast<std::vector<int64_t>>(a.shape());
  auto bshape = static_cast<std::vector<int64_t>>(b.shape());
  ashape.resize(static_cast<size_t>(a.dim() - std::min<int64_t>(a.dim(), 2)));
  bshape.resize(static_cast<size_t>(b.dim() - std::min<int64_t>(b.dim(), 2)));
  auto batch_shape = quant_broadcast_shape(ashape, bshape);
  auto out_shape = batch_shape;
  if (a.dim() > 1) out_shape.push_back(M);
  if (b.dim() > 1) out_shape.push_back(N);
  auto out_q = make_per_tensor_affine_quantizer(scale, zero_point, a.dtype());
  Tensor out_codes =
      Tensor::empty(out_shape, underlying_storage(a.dtype()), a.device());
  Tensor out = quantized::make_qtensor(out_codes, std::move(out_q), a.dtype());
  if (out.numel() == 0) {
    return out;
  }
  Tensor ac = materializeForGraph(quantized::strip_quantizer(a));
  Tensor bc = materializeForGraph(quantized::strip_quantizer(b));
  QuantMatmulParamsHost params{};
  params.total = static_cast<uint64_t>(out.numel());
  params.M = static_cast<uint64_t>(M);
  params.N = static_cast<uint64_t>(N);
  params.K = static_cast<uint64_t>(K);
  params.az = quantized::q_zero_point(a);
  params.bz = quantized::q_zero_point(b);
  params.yz = zero_point;
  params.factor = static_cast<float>(
      quantized::q_scale(a) * quantized::q_scale(b) / scale);
  params.batch_rank = static_cast<uint32_t>(batch_shape.size());
  int64_t sa = 1;
  int64_t sb = 1;
  const int brank = static_cast<int>(batch_shape.size());
  for (int d = brank - 1; d >= 0; --d) {
    params.batch_dims[d] = batch_shape[static_cast<size_t>(d)];
    const int ad = d - (brank - static_cast<int>(ashape.size()));
    const int bd = d - (brank - static_cast<int>(bshape.size()));
    if (ad >= 0) {
      params.a_bstrides[d] = (ashape[static_cast<size_t>(ad)] == 1) ? 0 : sa;
      sa *= ashape[static_cast<size_t>(ad)];
    }
    if (bd >= 0) {
      params.b_bstrides[d] = (bshape[static_cast<size_t>(bd)] == 1) ? 0 : sb;
      sb *= bshape[static_cast<size_t>(bd)];
    }
  }
  const std::string kname = "quant_matmul_" + qstorage_metal_suffix(a.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
      id<MTLComputePipelineState> pso = lib().getPipelineStateForFunc(kname);
      [enc setComputePipelineState:pso];
      bind_raw_buffer(enc, ac, 0);
      bind_raw_buffer(enc, bc, 1);
      bind_raw_buffer(enc, out, 2);
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(params.total));
      mpsStream->endKernelCoalescing();
    }
  });
  return out;
}

std::tuple<Tensor, Tensor> quantized_weight_prepack_mps_kernel(
    const Tensor& weight) {
  const auto shape_pair = quant::packed_weight_shape(weight);
  const int64_t K = shape_pair.first;
  const int64_t padded_K = shape_pair.second;
  const int64_t N = weight.size(0);
  Tensor w = materializeForGraph(quantized::strip_quantizer(weight));
  Tensor packed = Tensor::empty({N, padded_K}, DType::Int8, weight.device());
  Tensor offsets = Tensor::empty({N}, DType::Int64, weight.device());
  if (N > 0) {
    QuantPackWeightParamsHost params{
        static_cast<uint64_t>(N),
        static_cast<uint64_t>(K),
        static_cast<uint64_t>(padded_K),
    };
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        id<MTLComputePipelineState> pso =
            lib().getPipelineStateForFunc("quant_pack_weight_codes");
        [enc setComputePipelineState:pso];
        bind_raw_buffer(enc, w, 0);
        bind_raw_buffer(enc, packed, 1);
        bind_raw_buffer(enc, offsets, 2);
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mpsStream->endKernelCoalescing();
      }
    });
  }
  return {packed, offsets};
}

Tensor quantized_packed_run_mps_kernel(
    const Tensor& input,
    const Tensor& packed,
    const Tensor& offsets,
    const Tensor& scales,
    const Tensor& zero_points,
    const std::optional<Tensor>& bias,
    const std::vector<int64_t>& weight_sizes,
    double output_scale,
    int64_t output_zero_point,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups,
    bool relu,
    bool output_float,
    int64_t activation,
    double negative_slope,
    const std::optional<Tensor>& residual) {
  auto g = quant::packed_geometry(
      input, packed, offsets, scales, zero_points, bias, weight_sizes, stride,
      padding, dilation, groups, output_scale, output_zero_point, output_float);
  TP_CHECK(activation >= 0 && activation <= 2 && std::isfinite(negative_slope),
           "_quantized_packed_run: invalid activation parameters");
  TP_CHECK(activation == 0 || g.linear,
           "_quantized_packed_run: activation requires linear weights");
  const bool unsigned_in = (input.dtype() == DType::QUInt8);
  const int32_t shift = unsigned_in ? 128 : 0;
  const bool has_res = residual.has_value() && residual->defined();
  Tensor res_c;
  double res_scale = 1.0;
  int64_t res_zp = 0;
  bool res_unsigned = false;
  if (has_res) {
    TP_CHECK(!g.linear && g.rank == 2 && !output_float &&
                 static_cast<std::vector<int64_t>>(residual->shape()) == g.shape &&
                 residual->device() == input.device() &&
                 residual->dtype() == input.dtype(),
             "_quantized_packed_run: invalid residual tensor");
    res_c = materializeForGraph(quantized::strip_quantizer(*residual));
    res_scale = quantized::q_scale(*residual);
    res_zp = quantized::q_zero_point(*residual);
    res_unsigned = (residual->dtype() == DType::QUInt8);
  } else {
    res_c = Tensor::zeros({1}, DType::UInt8, input.device());
  }
  const bool has_bias = bias.has_value() && bias->defined();
  Tensor bias_c = has_bias
                      ? materializeForGraph(*bias)
                      : Tensor::zeros({1}, DType::Float32, input.device());
  Tensor x_c = materializeForGraph(quantized::strip_quantizer(input));
  Tensor w_c = materializeForGraph(packed);
  Tensor off_c = materializeForGraph(offsets);
  Tensor sc_c = materializeForGraph(scales);
  Tensor zp_c = materializeForGraph(zero_points);
  Tensor out_raw = Tensor::empty(
      g.shape,
      output_float ? DType::Float32 : (unsigned_in ? DType::UInt8 : DType::Int8),
      input.device());
  if (out_raw.numel() > 0) {
    QuantPackedRunParamsHost params{};
    params.groups = static_cast<uint64_t>(g.groups);
    params.channels = static_cast<uint64_t>(g.channels);
    params.outputs = static_cast<uint64_t>(g.outputs);
    params.rows = static_cast<uint64_t>(g.rows);
    params.spatial = static_cast<uint64_t>(g.spatial);
    params.input_spatial = static_cast<uint64_t>(g.input_spatial);
    params.kernel_elements = static_cast<uint64_t>(g.kernel_elements);
    params.K = static_cast<uint64_t>(g.K);
    params.padded_K = static_cast<uint64_t>(g.padded_K);
    params.rank = static_cast<uint32_t>(g.rank);
    params.linear = g.linear ? 1u : 0u;
    for (int d = 0; d < 3; ++d) {
      params.in_sz[d] = static_cast<int32_t>(g.in[d]);
      params.out_sz[d] = static_cast<int32_t>(g.out[d]);
      params.k_sz[d] = static_cast<int32_t>(g.kernel[d]);
      params.stride[d] = static_cast<int32_t>(g.stride[d]);
      params.padding[d] = static_cast<int32_t>(g.padding[d]);
      params.dilation[d] = static_cast<int32_t>(g.dilation[d]);
    }
    params.xz = quantized::q_zero_point(input) - static_cast<int64_t>(shift);
    params.yz = output_zero_point;
    params.xs = static_cast<float>(quantized::q_scale(input));
    params.inv_ys = output_float ? 1.0f : (1.0f / static_cast<float>(output_scale));
    params.has_bias = has_bias ? 1u : 0u;
    params.relu = relu ? 1u : 0u;
    params.activation = static_cast<uint32_t>(activation);
    params.neg_slope = static_cast<float>(negative_slope);
    params.has_residual = has_res ? 1u : 0u;
    params.residual_unsigned = res_unsigned ? 1u : 0u;
    params.residual_zp = res_zp;
    params.residual_scale = static_cast<float>(res_scale);
    params.shift = shift;
    params.output_float = output_float ? 1u : 0u;

    Tensor cols;
    const bool use_cols = (!g.linear && g.K > 0);
    if (use_cols) {
      cols = Tensor::empty({g.groups, g.rows, g.padded_K}, DType::Int8,
                           input.device());
    }
    const Tensor& run_x = use_cols ? cols : x_c;
    const std::string col_kname =
        std::string("quant_packed_make_columns_") + (unsigned_in ? "uchar" : "char");
    const std::string x_tag = use_cols ? "char" : (unsigned_in ? "uchar" : "char");
    const std::string y_tag =
        output_float ? "float" : (unsigned_in ? "uchar" : "char");
    const std::string run_kname = "quant_packed_run_" + x_tag + "_" + y_tag;
    const uint64_t col_total =
        static_cast<uint64_t>(g.groups * g.rows * g.padded_K);
    const uint64_t run_total = static_cast<uint64_t>(g.rows * g.outputs);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^{
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        if (use_cols) {
          id<MTLComputePipelineState> pso_col =
              lib().getPipelineStateForFunc(col_kname);
          [enc setComputePipelineState:pso_col];
          bind_raw_buffer(enc, x_c, 0);
          bind_raw_buffer(enc, cols, 1);
          [enc setBytes:&params length:sizeof(params) atIndex:2];
          mtl_dispatch1DJob(enc, pso_col, static_cast<NSUInteger>(col_total));
        }
        id<MTLComputePipelineState> pso_run =
            lib().getPipelineStateForFunc(run_kname);
        [enc setComputePipelineState:pso_run];
        bind_raw_buffer(enc, run_x, 0);
        bind_raw_buffer(enc, w_c, 1);
        bind_raw_buffer(enc, off_c, 2);
        bind_raw_buffer(enc, sc_c, 3);
        bind_raw_buffer(enc, zp_c, 4);
        bind_raw_buffer(enc, bias_c, 5);
        bind_raw_buffer(enc, res_c, 6);
        bind_raw_buffer(enc, out_raw, 7);
        [enc setBytes:&params length:sizeof(params) atIndex:8];
        mtl_dispatch1DJob(enc, pso_run, static_cast<NSUInteger>(run_total));
        mpsStream->endKernelCoalescing();
      }
    });
  }
  if (output_float) {
    return out_raw;
  }
  return quantized::make_qtensor(
      out_raw,
      make_per_tensor_affine_quantizer(output_scale, output_zero_point,
                                       input.dtype()),
      input.dtype());
}

TENSORPLAY_LIBRARY_IMPL(MPS, QuantizedKernels) {
  m.impl("is_quantized", is_quantized_kernel);
  m.impl("qscheme", qscheme_mps_kernel);
  m.impl("q_scale", q_scale_mps_kernel);
  m.impl("q_zero_point", q_zero_point_mps_kernel);
  m.impl("q_per_channel_scales", q_per_channel_scales_mps_kernel);
  m.impl("q_per_channel_scales.out", q_per_channel_scales_out_mps_kernel);
  m.impl("q_per_channel_zero_points", q_per_channel_zero_points_mps_kernel);
  m.impl("q_per_channel_zero_points.out",
         q_per_channel_zero_points_out_mps_kernel);
  m.impl("q_per_channel_axis", q_per_channel_axis_mps_kernel);
  m.impl("_empty_affine_quantized", empty_affine_quantized_mps_kernel);
  m.impl("_empty_affine_quantized.out", empty_affine_quantized_out_mps_kernel);
  m.impl("_empty_per_channel_affine_quantized",
         empty_per_channel_affine_quantized_mps_kernel);
  m.impl("_empty_per_channel_affine_quantized.out",
         empty_per_channel_affine_quantized_out_mps_kernel);
  m.impl("empty_quantized", empty_quantized_mps_kernel);
  m.impl("empty_quantized.out", empty_quantized_out_mps_kernel);
  m.impl("_weight_int8pack_mm", weight_int8pack_mm_kernel);
  m.impl("int_repr", int_repr_kernel);
  m.impl("int_repr.out", int_repr_out_mps_kernel);
  m.impl("_convert_weight_to_int4pack", convert_weight_to_int4pack_kernel);
  m.impl("_weight_int4pack_mm", weight_int4pack_mm_kernel);
  m.impl("_weight_int4pack_mm_with_scales_and_zeros",
         weight_int4pack_mm_with_scales_and_zeros_kernel);
  m.impl("quantize_per_tensor", quantize_per_tensor_kernel);
  m.impl("quantize_per_tensor.out", quantize_per_tensor_out_mps_kernel);
  m.impl("quantize_per_tensor.tensor_qparams",
         quantize_per_tensor_tensor_qparams_mps_kernel);
  m.impl("quantize_per_tensor.tensors", quantize_per_tensor_tensors_mps_kernel);
  m.impl("quantize_per_channel", quantize_per_channel_kernel);
  m.impl("quantize_per_channel.out", quantize_per_channel_out_mps_kernel);
  m.impl("_make_per_tensor_quantized_tensor",
         make_per_tensor_quantized_tensor_kernel);
  m.impl("_make_per_tensor_quantized_tensor.out",
         make_per_tensor_quantized_tensor_out_mps_kernel);
  m.impl("_make_per_channel_quantized_tensor",
         make_per_channel_quantized_tensor_kernel);
  m.impl("_make_per_channel_quantized_tensor.out",
         make_per_channel_quantized_tensor_out_mps_kernel);
  m.impl("dequantize.self", dequantize_self_kernel);
  m.impl("dequantize.self_out", dequantize_self_out_mps_kernel);
  m.impl("dequantize.tensors", dequantize_tensors_mps_kernel);
  m.impl("_scaled_mm", scaled_mm_mps_kernel);
  m.impl("_scaled_mm.out", scaled_mm_out_mps_kernel);
  m.impl("_mxfp4_pack", mxfp4_pack_mps_kernel);
  m.impl("_mxfp4_dequant", mxfp4_dequant_mps_kernel);
  m.impl("_mxfp4_gemv", mxfp4_gemv_mps_kernel);
  m.impl("_nf4_pack", nf4_pack_mps_kernel);
  m.impl("_nf4_dequant", nf4_dequant_mps_kernel);
  m.impl("_nf4_gemv", nf4_gemv_mps_kernel);

  // Fake quantization & moving-average observer
  m.impl("fake_quantize_per_tensor_affine",
         fake_quantize_per_tensor_affine_mps_kernel);
  m.impl("fake_quantize_per_tensor_affine.tensor_qparams",
         fake_quantize_per_tensor_affine_tensor_qparams_mps_kernel);
  m.impl("fake_quantize_per_tensor_affine_cachemask",
         fake_quantize_per_tensor_affine_cachemask_mps_kernel);
  m.impl("fake_quantize_per_tensor_affine_cachemask.out",
         fake_quantize_per_tensor_affine_cachemask_out_mps_kernel);
  m.impl("fake_quantize_per_tensor_affine_cachemask_backward",
         fake_quantize_cachemask_backward_mps_kernel);
  m.impl("_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
         fake_quantize_per_tensor_affine_cachemask_tensor_qparams_mps_kernel);
  m.impl("_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.out",
         fake_quantize_per_tensor_affine_cachemask_tensor_qparams_out_mps_kernel);
  m.impl("_fake_quantize_learnable_per_tensor_affine",
         fake_quantize_learnable_per_tensor_affine_mps_kernel);
  m.impl("_fake_quantize_learnable_per_tensor_affine.out",
         fake_quantize_learnable_per_tensor_affine_out_mps_kernel);
  m.impl("_fake_quantize_learnable_per_tensor_affine_backward",
         fake_quantize_learnable_per_tensor_affine_backward_mps_kernel);
  m.impl("fake_quantize_per_channel_affine",
         fake_quantize_per_channel_affine_mps_kernel);
  m.impl("fake_quantize_per_channel_affine_cachemask",
         fake_quantize_per_channel_affine_cachemask_mps_kernel);
  m.impl("fake_quantize_per_channel_affine_cachemask.out",
         fake_quantize_per_channel_affine_cachemask_out_mps_kernel);
  m.impl("fake_quantize_per_channel_affine_cachemask_backward",
         fake_quantize_cachemask_backward_mps_kernel);
  m.impl("_fake_quantize_learnable_per_channel_affine",
         fake_quantize_learnable_per_channel_affine_mps_kernel);
  m.impl("_fake_quantize_learnable_per_channel_affine.out",
         fake_quantize_learnable_per_channel_affine_out_mps_kernel);
  m.impl("_fake_quantize_learnable_per_channel_affine_backward",
         fake_quantize_learnable_per_channel_affine_backward_mps_kernel);
  m.impl("quantize_per_tensor_dynamic", quantize_per_tensor_dynamic_mps_kernel);
  m.impl("quantize_per_tensor_dynamic.out",
         quantize_per_tensor_dynamic_out_mps_kernel);
  m.impl("_choose_qparams_per_tensor", choose_qparams_per_tensor_mps_kernel);
  m.impl("fused_moving_avg_obs_fake_quant",
         fused_moving_avg_obs_fake_quant_mps_kernel);
  m.impl("_fused_moving_avg_obs_fq_helper",
         fused_moving_avg_obs_fq_helper_mps_kernel);
  m.impl("_fused_moving_avg_obs_fq_helper.out",
         fused_moving_avg_obs_fq_helper_out_mps_kernel);

  // Block-wise affine & Float8 affine
  m.impl("quantize_affine", quantize_affine_mps_kernel);
  m.impl("dequantize_affine", dequantize_affine_mps_kernel);
  m.impl("choose_scale_float8", choose_scale_float8_mps_kernel);
  m.impl("quantize_affine_float8", quantize_affine_float8_mps_kernel);
  m.impl("dequantize_affine_float8", dequantize_affine_float8_mps_kernel);

  // Rowwise low-bit/FP8, int8 rescale, NVFP4, MXFP8, weight-FP8, 4-bit dyn
  m.impl("_quantize_int8_rowwise", quantize_int8_rowwise_mps_kernel);
  m.impl("_quantize_int4_rowwise", quantize_int4_rowwise_mps_kernel);
  m.impl("_quantize_int2_rowwise", quantize_int2_rowwise_mps_kernel);
  m.impl("_quantize_binary_rowwise", quantize_binary_rowwise_mps_kernel);
  m.impl("_quantize_fp8_rowwise", quantize_fp8_rowwise_mps_kernel);
  m.impl("_weight_fp8_mm", weight_fp8_mm_mps_kernel);
  m.impl("_int8_mm_rescale", int8_mm_rescale_mps_kernel);
  m.impl("_int8_mm_rescale_epilogue", int8_mm_rescale_epilogue_mps_kernel);
  m.impl("_nvfp4_pack", nvfp4_pack_mps_kernel);
  m.impl("_nvfp4_dequant", nvfp4_dequant_mps_kernel);
  m.impl("_nvfp4_gemv", nvfp4_gemv_mps_kernel);
  m.impl("_mxfp8_pack", mxfp8_pack_mps_kernel);
  m.impl("_mxfp8_dequant", mxfp8_dequant_mps_kernel);
  m.impl("_mxfp8_gemv", mxfp8_gemv_mps_kernel);
  m.impl("_dyn_quant_pack_4bit_weight", dyn_quant_pack_4bit_weight_mps_kernel);
  m.impl("_dyn_quant_matmul_4bit", dyn_quant_matmul_4bit_mps_kernel);

  // Quantized compute, activations, norm, pool, conv, cat & packed
  m.impl("quantized_add", quantized_add_mps_kernel);
  m.impl("quantized_sub", quantized_sub_mps_kernel);
  m.impl("quantized_mul", quantized_mul_mps_kernel);
  m.impl("quantized_div", quantized_div_mps_kernel);
  m.impl("quantized_clamp", quantized_clamp_mps_kernel);
  m.impl("quantized_relu", quantized_relu_mps_kernel);
  m.impl("quantized_relu6", quantized_relu6_mps_kernel);
  m.impl("quantized_leaky_relu", quantized_leaky_relu_mps_kernel);
  m.impl("quantized_elu", quantized_elu_mps_kernel);
  m.impl("quantized_sigmoid", quantized_sigmoid_mps_kernel);
  m.impl("quantized_tanh", quantized_tanh_mps_kernel);
  m.impl("quantized_hardsigmoid", quantized_hardsigmoid_mps_kernel);
  m.impl("quantized_hardswish", quantized_hardswish_mps_kernel);
  m.impl("quantized_cat", quantized_cat_mps_kernel);
  m.impl("quantized_cat_relu", quantized_cat_relu_mps_kernel);
  m.impl("quantized_linear", quantized_linear_mps_kernel);
  m.impl("quantized_linear_dynamic", quantized_linear_dynamic_mps_kernel);
  m.impl("quantized_conv1d", quantized_conv1d_mps_kernel);
  m.impl("quantized_conv2d", quantized_conv2d_mps_kernel);
  m.impl("quantized_conv3d", quantized_conv3d_mps_kernel);
  m.impl("quantized_conv2d_prepack", quantized_conv2d_prepack_mps_kernel);
  m.impl("quantized_conv2d_unpack", quantized_conv2d_unpack_mps_kernel);
  m.impl("quantized_max_pool1d", quantized_max_pool1d_mps_kernel);
  m.impl("quantized_max_pool1d.out", quantized_max_pool1d_out_mps_kernel);
  m.impl("quantized_max_pool2d", quantized_max_pool2d_mps_kernel);
  m.impl("quantized_max_pool2d.out", quantized_max_pool2d_out_mps_kernel);
  m.impl("quantized_max_pool3d", quantized_max_pool3d_mps_kernel);
  m.impl("quantized_max_pool3d.out", quantized_max_pool3d_out_mps_kernel);
  m.impl("quantized_batch_norm", quantized_batch_norm_mps_kernel);
  m.impl("quantized_batch_norm.out", quantized_batch_norm_out_mps_kernel);
  m.impl("quantized_batch_norm_relu", quantized_batch_norm_relu_mps_kernel);
  m.impl("quantized_layer_norm", quantized_layer_norm_mps_kernel);
  m.impl("quantized_group_norm", quantized_group_norm_mps_kernel);
  m.impl("quantized_instance_norm", quantized_instance_norm_mps_kernel);
  m.impl("_quantized_weight_prepack", quantized_weight_prepack_mps_kernel);
  m.impl("_quantized_packed_run", quantized_packed_run_mps_kernel);
  m.impl("quantized_unary", quantized_unary_mps_kernel);
  m.impl("quantized_binary", quantized_binary_op_mps_kernel);
  m.impl("quantized_scalar", quantized_scalar_mps_kernel);
  m.impl("quantized_scalar_out", quantized_scalar_out_mps_kernel);
  m.impl("quantized_softmax", quantized_softmax_mps_kernel);
  m.impl("quantized_matmul", quantized_matmul_mps_kernel);
  m.impl("quantized_avg_pool", quantized_avg_pool_mps_kernel);
  m.impl("quantized_adaptive_avg_pool", quantized_adaptive_avg_pool_mps_kernel);
}

} // namespace mps
} // namespace tensorplay
