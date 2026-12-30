#include "Tensor.h"
#include "Complex.h"
#include "Context.h"
#include "Dispatcher.h"
#include "GradMode.h"
#include "OutWrite.h"
#include "Scalar.h"
#include "SizesAndStrides.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "OperationUtils.h"
#include "../BlasComposite.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace mps {

// Defined in FactoryKernels.mm.
Tensor& fill_kernel(Tensor& self, const Scalar& value);

namespace {

// Must match GemvParams in CooperativeOps.metal.
struct HostGemvParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t batch;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t bias_row_stride;
  uint32_t bias_col_stride;
  uint32_t pad0;
  float alpha;
  float beta;
  uint64_t batch_stride_a;
  uint64_t batch_stride_b;
  uint64_t batch_stride_c;
};

// Must match GemmMPPParams in CooperativeOps.metal.
struct HostGemmMPPParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t batch;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t swizzle_log;
  uint64_t batch_stride_a;
  uint64_t batch_stride_b;
  uint64_t batch_stride_c;
};

// Must match AddMMMPPParams in CooperativeOps.metal.
struct HostAddMMMPPParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t bias_row_stride;
  uint32_t bias_col_stride;
  float alpha;
  float beta;
  uint32_t swizzle_log;
  uint32_t pad1;
};

// Must match MMPlusMMMPPParams in CooperativeOps.metal.
struct HostMMPlusMMMPPParams {
  uint32_t m;
  uint32_t k1;
  uint32_t k2;
  uint32_t n;
  uint32_t lda1;
  uint32_t ldb1;
  uint32_t lda2;
  uint32_t ldb2;
  uint32_t ldc;
};

// Must match GroupedMMMPPParams in CooperativeOps.metal.
struct HostGroupedMMMPPParams {
  uint32_t total_m;
  uint32_t k;
  uint32_t n;
  uint32_t num_groups;
  uint32_t lda;
  uint32_t ldb;
  uint32_t ldc;
  uint32_t pad0;
  uint64_t b_group_stride;
};

// Must match IntMMParams in CooperativeOps.metal.
struct HostIntMMParams {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t pad0;
};

// Must match AddrParams in CooperativeOps.metal.
struct HostAddrParams {
  uint32_t m;
  uint32_t n;
  uint32_t self_row_stride;
  uint32_t self_col_stride;
  float alpha;
  float beta;
};

// Must match LinearCombParams in CooperativeOps.metal.
struct HostLinearCombParams {
  uint32_t n_out;
  uint32_t n_in;
  uint32_t accumulate;
  uint32_t pad0;
  uint64_t inner;
};

struct MpsBlasNoGradGuard {
  bool prev;
  MpsBlasNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~MpsBlasNoGradGuard() {
    GradMode::set_enabled(prev);
  }
};

bool is_mpp_gemm_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

uint32_t blas_dtype_id(DType dt) {
  if (dt == DType::Float32) return 0u;
  if (dt == DType::Float16) return 1u;
  if (dt == DType::BFloat16) return 2u;
  return 3u;
}

uint32_t blas_dtype_bytes(DType dt) {
  return (dt == DType::Float32) ? 4u : 2u;
}

constexpr uint64_t kKeyFamGemvNN          = 1ULL << 56;
constexpr uint64_t kKeyFamGemvNT          = 2ULL << 56;
constexpr uint64_t kKeyFamGemvNTSplit     = 3ULL << 56;
constexpr uint64_t kKeyFamGemmMPP         = 4ULL << 56;
constexpr uint64_t kKeyFamAddmmMPP        = 5ULL << 56;
constexpr uint64_t kKeyFamMMPlusMM        = 6ULL << 56;
constexpr uint64_t kKeyFamGrouped2D3D     = 7ULL << 56;
constexpr uint64_t kKeyFamGrouped2D2D     = 8ULL << 56;
constexpr uint64_t kKeyFamGemmThinMPP     = 9ULL << 56;
constexpr uint64_t kKeyFamGrouped2D3DSG   = 10ULL << 56;
constexpr uint64_t kKeyFamGrouped2D2DSG   = 11ULL << 56;
constexpr uint64_t kKeyFamGemmNaxReg      = 12ULL << 56;
constexpr uint64_t kKeyFamAddmmNaxReg     = 13ULL << 56;
constexpr uint64_t kKeyFamGrouped2D3DNax  = 14ULL << 56;
constexpr uint64_t kKeyFamGrouped2D2DNax  = 15ULL << 56;
constexpr uint64_t kKeyFamIntMM           = 16ULL << 56;
constexpr uint64_t kKeyFamAddr            = 17ULL << 56;
constexpr uint64_t kKeyFamLinearComb      = 18ULL << 56;
constexpr uint64_t kKeyFamFp8ToFloat      = 19ULL << 56;
constexpr uint64_t kKeyFamGemmNaxRegAl    = 20ULL << 56;
constexpr uint64_t kKeyFamAddmmNaxRegAl   = 21ULL << 56;
constexpr uint64_t kKeyFamGrouped2D3DNaxAk = 22ULL << 56;
constexpr uint64_t kKeyFamGrouped2D2DNaxAm = 23ULL << 56;
constexpr uint64_t kKeyFamGemmSGFp32Al     = 24ULL << 56;
constexpr uint64_t kKeyFamAddmmSGFp32Al    = 25ULL << 56;

constexpr uint32_t kSwizzleGroupN4 = 0xFFFFFFFFu;

inline uint32_t choose_gemm_swizzle_log(uint64_t tiles_m, uint64_t tiles_n,
                                        bool is_nn = false) {
  if (tiles_m <= 1 || tiles_n <= 1) return 0u;
  if (tiles_m <= 8 && tiles_n > tiles_m) {
    if (tiles_m == 2) return 1u;
    if (tiles_m <= 4) return 2u;
    return 3u;
  }
  if (is_nn && tiles_m >= 16 && tiles_n >= 16) {
    return kSwizzleGroupN4;
  }
  return (tiles_m >= 4) ? 1u : 0u;
}

inline void compute_gemm_grid(uint64_t tiles_m, uint64_t tiles_n,
                              uint32_t sw_log,
                              uint64_t& grid_x, uint64_t& grid_y) {
  if (sw_log == kSwizzleGroupN4) {
    grid_x = tiles_n;
    grid_y = tiles_m;
    return;
  }
  const uint64_t tile_sw = 1ULL << sw_log;
  grid_x = tiles_n << sw_log;
  grid_y = (tiles_m + tile_sw - 1) >> sw_log;
}

inline void register_blas_pso_access_mask(uint64_t key,
                                          MTLComputePipelineState_t pso) {
  if (pso == nil) {
    return;
  }
  const uint64_t fam = key & (0xFFULL << 56);
  uint32_t rmask = 0u;
  uint32_t wmask = 0u;
  switch (fam) {
    case kKeyFamGemmMPP:
    case kKeyFamGemmNaxReg:
    case kKeyFamGemmNaxRegAl:
    case kKeyFamGemmSGFp32Al:
    case kKeyFamIntMM:
      rmask = 0x3u;  // buffer(0), buffer(1)
      wmask = 0x4u;  // buffer(2)
      break;
    case kKeyFamGemvNN:
    case kKeyFamGemvNT:
    case kKeyFamGemvNTSplit:
    case kKeyFamGemmThinMPP:
    case kKeyFamAddmmMPP:
    case kKeyFamAddmmNaxReg:
    case kKeyFamAddmmNaxRegAl:
    case kKeyFamAddmmSGFp32Al:
    case kKeyFamGrouped2D3D:
    case kKeyFamGrouped2D2D:
    case kKeyFamGrouped2D3DSG:
    case kKeyFamGrouped2D2DSG:
    case kKeyFamGrouped2D3DNax:
    case kKeyFamGrouped2D2DNax:
    case kKeyFamGrouped2D3DNaxAk:
    case kKeyFamGrouped2D2DNaxAm:
    case kKeyFamAddr:
      rmask = 0x7u;  // buffer(0), buffer(1), buffer(2)
      wmask = 0x8u;  // buffer(3)
      break;
    case kKeyFamMMPlusMM:
      rmask = 0xFu;  // buffer(0..3)
      wmask = 0x10u; // buffer(4)
      break;
    case kKeyFamLinearComb:
      rmask = 0x7u;  // buffer(0..2) (out is also read when accumulate!=0)
      wmask = 0x4u;  // buffer(2)
      break;
    case kKeyFamFp8ToFloat:
      rmask = 0x1u;  // buffer(0)
      wmask = 0x2u;  // buffer(1)
      break;
    default:
      return;
  }
  mpsRegisterPsoAccessMask((__bridge void*)pso, rmask, wmask);
}

// Per-thread cache of bundled BLAS compute pipelines indexed by a compact
// integer key, avoiding mutex locks, string construction, and MTLFunction
// lookups (`hasFunction`) on every dispatch.
template <typename NameBuilder>
MTLComputePipelineState_t get_cached_blas_pso(uint64_t key,
                                              NameBuilder&& build_name) {
  thread_local std::unordered_map<uint64_t, MTLComputePipelineState_t> cache;
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  const std::string kernel = build_name();
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  MTLComputePipelineState_t pso = nil;
  if (lib.hasFunction(kernel)) {
    try {
      pso = lib.getPipelineStateForFunc(kernel);
    } catch (...) {
      pso = nil;
    }
  }
  if (pso != nil) {
    register_blas_pso_access_mask(key, pso);
  }
  cache.emplace(key, pso);
  return pso;
}

inline bool mps_allow_tf32(DType dt) {
  return dt == DType::Float32 &&
         globalContext().float32MatmulPrecision() !=
             Float32MatmulPrecision::HIGHEST;
}

// Describes a 2-D matrix view directly backed by an MPS MTLBuffer, detecting
// transposed views (stride(0) == 1) without materializing a contiguous copy.
struct MatrixView2D {
  Tensor backing;
  id<MTLBuffer> buffer = nil;
  NSUInteger byte_offset = 0;
  bool transposed = false;
  uint32_t ld = 0;
};

MatrixView2D prepare_matrix_2d(const Tensor& t) {
  MatrixView2D v;
  const int64_t rows = t.size(0);
  const int64_t cols = t.size(1);
  const int64_t s0 = t.stride(0);
  const int64_t s1 = t.stride(1);
  void* raw_buf = getMTLBufferFromPointer(t.impl()->storage().data());
  const size_t elem_bytes = static_cast<size_t>(t.itemsize());
  const NSUInteger off =
      static_cast<NSUInteger>(t.storage_offset()) * elem_bytes;

  // Row-major contiguous (or strided rows with unit col stride).
  // A 1-row matrix [1, cols] with unit col stride is always row-major even
  // when stride(0) < cols (e.g. a transposed [cols, 1] vector in dW = dY^T @ X).
  if (raw_buf &&
      ((rows == 1 && s1 == 1 && cols <= std::numeric_limits<int32_t>::max()) ||
       (cols == 1 && s0 == 1 && rows <= std::numeric_limits<int32_t>::max()) ||
       (s1 == 1 && s0 >= cols && s0 <= std::numeric_limits<int32_t>::max()))) {
    v.backing = t;
    v.buffer = (__bridge id<MTLBuffer>)raw_buf;
    v.byte_offset = off;
    v.transposed = false;
    v.ld = static_cast<uint32_t>(rows == 1 ? cols : (cols == 1 ? 1 : s0));
    return v;
  }
  // Column-major / transposed view (unit row stride, e.g. linear weight.T).
  if (raw_buf && s0 == 1 && s1 >= rows && s1 <= std::numeric_limits<int32_t>::max()) {
    v.backing = t;
    v.buffer = (__bridge id<MTLBuffer>)raw_buf;
    v.byte_offset = off;
    v.transposed = true;
    v.ld = static_cast<uint32_t>(s1);
    return v;
  }
  Tensor c = materializeForGraph(t);
  v.backing = c;
  v.buffer = mtlBufferOf(c);
  v.byte_offset = 0;
  v.transposed = false;
  v.ld = static_cast<uint32_t>(cols);
  return v;
}

// Describes a 3-D batched matrix view (B, R, C), preserving zero-copy
// transposed inner matrices and broadcast (batch stride == 0) dimensions.
struct MatrixView3D {
  Tensor backing;
  id<MTLBuffer> buffer = nil;
  NSUInteger byte_offset = 0;
  bool transposed = false;
  uint32_t ld = 0;
  uint64_t batch_stride = 0;
};

MatrixView3D prepare_matrix_3d(const Tensor& t) {
  MatrixView3D v;
  const int64_t rows = t.size(1);
  const int64_t cols = t.size(2);
  const int64_t sb = t.stride(0);
  const int64_t s0 = t.stride(1);
  const int64_t s1 = t.stride(2);
  void* raw_buf = getMTLBufferFromPointer(t.impl()->storage().data());
  const size_t elem_bytes = static_cast<size_t>(t.itemsize());
  const NSUInteger off =
      static_cast<NSUInteger>(t.storage_offset()) * elem_bytes;

  if (raw_buf && sb >= 0 &&
      ((rows == 1 && s1 == 1 && cols <= std::numeric_limits<int32_t>::max()) ||
       (cols == 1 && s0 == 1 && rows <= std::numeric_limits<int32_t>::max()) ||
       (s1 == 1 && s0 >= cols && s0 <= std::numeric_limits<int32_t>::max()))) {
    v.backing = t;
    v.buffer = (__bridge id<MTLBuffer>)raw_buf;
    v.byte_offset = off;
    v.transposed = false;
    v.ld = static_cast<uint32_t>(rows == 1 ? cols : (cols == 1 ? 1 : s0));
    v.batch_stride = static_cast<uint64_t>(sb);
    return v;
  }
  if (raw_buf && sb >= 0 && s0 == 1 && s1 >= rows &&
      s1 <= std::numeric_limits<int32_t>::max()) {
    v.backing = t;
    v.buffer = (__bridge id<MTLBuffer>)raw_buf;
    v.byte_offset = off;
    v.transposed = true;
    v.ld = static_cast<uint32_t>(s1);
    v.batch_stride = static_cast<uint64_t>(sb);
    return v;
  }
  Tensor c = materializeForGraph(t);
  v.backing = c;
  v.buffer = mtlBufferOf(c);
  v.byte_offset = 0;
  v.transposed = false;
  v.ld = static_cast<uint32_t>(cols);
  v.batch_stride = static_cast<uint64_t>(rows * cols);
  return v;
}

const char* transpose_tag(bool ta, bool tb) {
  if (!ta && !tb) return "nn";
  if (!ta && tb) return "nt";
  if (ta && !tb) return "tn";
  return "tt";
}

// Dispatches bandwidth-saturated SIMD-group GEMV (M <= 8, NN & NT, optional
// fused addmm bias) across FP32/FP16/BF16 without requiring Metal 4 MPP.
bool dispatch_gemv_raw(DType dt,
                       id<MTLBuffer> a_buf, NSUInteger a_off,
                       uint32_t lda, uint64_t a_bstride,
                       id<MTLBuffer> b_buf, NSUInteger b_off, bool tb,
                       uint32_t ldb, uint64_t b_bstride,
                       id<MTLBuffer> bias_buf, NSUInteger bias_off,
                       bool has_bias, uint32_t bias_rs, uint32_t bias_cs,
                       float alpha, float beta,
                       id<MTLBuffer> c_buf, NSUInteger c_off,
                       uint32_t ldc, uint64_t c_bstride,
                       int64_t m, int64_t k, int64_t n, int64_t batch) {
  if (!is_mpp_gemm_dtype(dt) || m <= 0 || m > 8 || k <= 0 || n <= 0 ||
      batch <= 0) {
    return false;
  }
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (k > kInt32Max || n > kInt32Max || batch > kInt32Max) {
    return false;
  }

  // A contiguous [K, 1] vector (ldb == 1) is equally contiguous along K:
  // routing it to gemv_nt gives 128-bit coalesced loads on both operands.
  if (n == 1 && !tb && ldb == 1) {
    tb = true;
    ldb = static_cast<uint32_t>(k);
  }

  const uint32_t elem_bytes = blas_dtype_bytes(dt);
  const uint32_t vec = 16u / elem_bytes;
  const uint32_t dt_id = blas_dtype_id(dt);
  const uint32_t m_tile = (m == 1) ? 1u : 4u;

  MTLComputePipelineState_t pso = nil;
  uint64_t grid_x = 1;
  uint64_t grid_y = (static_cast<uint64_t>(m) + m_tile - 1) / m_tile;
  uint32_t nsimd = 4;

  if (!tb) {
    const bool aligned =
        ((b_off & 15u) == 0u) && ((ldb % vec) == 0u) &&
        (batch == 1 || (((b_bstride * elem_bytes) & 15u) == 0u));
    uint32_t kq = 4;
    if (!aligned || m_tile == 4u) {
      nsimd = 8;
      kq = 4;
    } else if (n <= 4096 && k >= 1024) {
      // 32-col (half/bf16) or 16-col (fp32) tiles with 16 simdgroups ->
      // 128 TGs x 512 threads = 65,536 active threads on 4096x4096 with
      // 2.1 KiB smem and 2-col cross-simdgroup reduction.
      nsimd = 16;
      kq = 8;
    } else if (n <= 6144 && k >= 1024) {
      nsimd = 16;
      kq = 4;
    } else {
      nsimd = 8;
      kq = 4;
    }
    const uint32_t block_n = (32u / kq) * vec;
    grid_x = (static_cast<uint64_t>(n) + block_n - 1) / block_n;

    const uint64_t key =
        kKeyFamGemvNN | (uint64_t(dt_id) << 32) | (uint64_t(nsimd) << 24) |
        (uint64_t(kq) << 16) | (uint64_t(m_tile) << 8) |
        (aligned ? 2ULL : 0ULL) | (has_bias ? 1ULL : 0ULL);
    pso = get_cached_blas_pso(key, [&]() {
      return "gemv_nn_" + scalarToMetalTypeString(dt) + "_" +
             std::to_string(nsimd) + "_" + std::to_string(kq) + "_m" +
             std::to_string(m_tile) + "_" + (aligned ? "al" : "un") + "_" +
             (has_bias ? "bias" : "none");
    });
  } else {
    const bool aligned =
        ((a_off & 15u) == 0u) && ((lda % vec) == 0u) &&
        ((b_off & 15u) == 0u) && ((ldb % vec) == 0u) &&
        (batch == 1 ||
         ((((a_bstride * elem_bytes) & 15u) == 0u) &&
          (((b_bstride * elem_bytes) & 15u) == 0u)));
    const bool use_splitk =
        (m == 1 && k >= 1024) &&
        (n <= 2048 || k >= 4096);
    if (use_splitk) {
      // Split-K NT GEMV saturates all GPU cores on narrow-N or long-K decode
      // projections (MLP down/gate/up, GQA K/V, MoE routers) with sequential
      // 2 KiB DRAM bursts per row and 4x fewer concurrent strided rows/TG.
      nsimd = (n <= 512 || (n <= 4096 && k >= 3072)) ? 8u : 4u;
      const uint32_t nr = (n <= 64) ? 1u : 4u;
      grid_x = (static_cast<uint64_t>(n) + nr - 1) / nr;
      grid_y = 1;
      const uint64_t key =
          kKeyFamGemvNTSplit | (uint64_t(dt_id) << 32) |
          (uint64_t(nsimd) << 24) | (uint64_t(nr) << 16) |
          (aligned ? 2ULL : 0ULL) | (has_bias ? 1ULL : 0ULL);
      pso = get_cached_blas_pso(key, [&]() {
        return "gemv_nt_sk_" + scalarToMetalTypeString(dt) + "_" +
               std::to_string(nsimd) + "_r" + std::to_string(nr) + "_" +
               (aligned ? "al" : "un") + "_" + (has_bias ? "bias" : "none");
      });
    } else {
      nsimd = (m_tile == 1u && n >= 4096 && k <= 2048) ? 8u : 4u;
      const uint32_t nr = (m_tile == 1u && n < 256) ? 1u : 4u;
      const uint32_t block_n = nsimd * nr;
      grid_x = (static_cast<uint64_t>(n) + block_n - 1) / block_n;

      const uint64_t key =
          kKeyFamGemvNT | (uint64_t(dt_id) << 32) | (uint64_t(nsimd) << 24) |
          (uint64_t(nr) << 16) | (uint64_t(m_tile) << 8) |
          (aligned ? 2ULL : 0ULL) | (has_bias ? 1ULL : 0ULL);
      pso = get_cached_blas_pso(key, [&]() {
        return "gemv_nt_" + scalarToMetalTypeString(dt) + "_" +
               std::to_string(nsimd) + "_r" + std::to_string(nr) + "_m" +
               std::to_string(m_tile) + "_" + (aligned ? "al" : "un") + "_" +
               (has_bias ? "bias" : "none");
      });
    }
  }

  if (pso == nil) {
    return false;
  }

  HostGemvParams params{};
  params.m = static_cast<uint32_t>(m);
  params.k = static_cast<uint32_t>(k);
  params.n = static_cast<uint32_t>(n);
  params.batch = static_cast<uint32_t>(batch);
  params.lda = lda;
  params.ldb = ldb;
  params.ldc = ldc;
  params.bias_row_stride = bias_rs;
  params.bias_col_stride = bias_cs;
  params.alpha = alpha;
  params.beta = beta;
  params.batch_stride_a = a_bstride;
  params.batch_stride_b = b_bstride;
  params.batch_stride_c = c_bstride;

  id<MTLBuffer> bound_bias = (has_bias && bias_buf != nil) ? bias_buf : a_buf;
  NSUInteger bound_bias_off = (has_bias && bias_buf != nil) ? bias_off : 0;

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:a_buf offset:a_off atIndex:0];
      [encoder setBuffer:b_buf offset:b_off atIndex:1];
      [encoder setBuffer:bound_bias offset:bound_bias_off atIndex:2];
      [encoder setBuffer:c_buf offset:c_off atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      [encoder dispatchThreadgroups:MTLSizeMake(
                                        grid_x, grid_y,
                                        static_cast<NSUInteger>(batch))
              threadsPerThreadgroup:MTLSizeMake(nsimd * 32, 1, 1)];
    }
  });
  return true;
}

// Dispatches Thin-M Split-K NAX GEMM / AddMM (M in 9..64, half/bfloat, NN & NT).
// Keeps A chunks in per-simdgroup registers while splitting K across KS=2/4
// simdgroups in threadgroup memory with M-first grid ordering for L2/SLC B reuse.
bool dispatch_mpp_thin_gemm_raw(DType dt,
                                id<MTLBuffer> a_buf, NSUInteger a_off,
                                uint32_t lda, uint64_t a_bstride,
                                id<MTLBuffer> b_buf, NSUInteger b_off, bool tb,
                                uint32_t ldb, uint64_t b_bstride,
                                id<MTLBuffer> bias_buf, NSUInteger bias_off,
                                bool has_bias, uint32_t bias_rs,
                                uint32_t bias_cs, float alpha, float beta,
                                id<MTLBuffer> c_buf, NSUInteger c_off,
                                uint32_t ldc, uint64_t c_bstride,
                                int64_t m, int64_t k, int64_t n, int64_t batch) {
  if (!has_mpp() || (dt != DType::Float16 && dt != DType::BFloat16) ||
      m < 9 || m > 64 || n < 64 || k < 128 || batch <= 0) {
    return false;
  }
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (k > kInt32Max || n > kInt32Max || batch > kInt32Max) {
    return false;
  }

  constexpr uint32_t tsm = 32;
  constexpr uint32_t tsn = 32;
  constexpr uint32_t sm = 1;
  const bool use_ks4 = (m <= 32 || n <= 1024);
  const uint32_t sn = use_ks4 ? 1u : 2u;
  const uint32_t ks = use_ks4 ? 4u : 2u;
  const uint32_t dt_id = blas_dtype_id(dt);

  const uint64_t key =
      kKeyFamGemmThinMPP | (uint64_t(dt_id) << 32) | (tb ? (1ULL << 24) : 0ULL) |
      (uint64_t(sn) << 16) | (uint64_t(ks) << 8) | (has_bias ? 1ULL : 0ULL);
  MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
    return "gemm_thin_mpp_" + scalarToMetalTypeString(dt) + "_" +
           (tb ? "nt" : "nn") + "_m" + std::to_string(tsm) + "_n" +
           std::to_string(tsn) + "_s" + std::to_string(sm) +
           std::to_string(sn) + "_k" + std::to_string(ks) + "_" +
           (has_bias ? "bias" : "none");
  });
  if (pso == nil) {
    return false;
  }

  const uint64_t block_m = uint64_t(sm * tsm);
  const uint64_t block_n = uint64_t(sn * tsn);
  const uint64_t tiles_m = (static_cast<uint64_t>(m) + block_m - 1) / block_m;
  const uint64_t tiles_n = (static_cast<uint64_t>(n) + block_n - 1) / block_n;
  const uint64_t total_tiles = tiles_m * tiles_n;

  HostGemvParams params{};
  params.m = static_cast<uint32_t>(m);
  params.k = static_cast<uint32_t>(k);
  params.n = static_cast<uint32_t>(n);
  params.batch = static_cast<uint32_t>(batch);
  params.lda = lda;
  params.ldb = ldb;
  params.ldc = ldc;
  params.bias_row_stride = bias_rs;
  params.bias_col_stride = bias_cs;
  params.alpha = alpha;
  params.beta = beta;
  params.batch_stride_a = a_bstride;
  params.batch_stride_b = b_bstride;
  params.batch_stride_c = c_bstride;

  id<MTLBuffer> bound_bias = (has_bias && bias_buf != nil) ? bias_buf : a_buf;
  NSUInteger bound_bias_off = (has_bias && bias_buf != nil) ? bias_off : 0;

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:a_buf offset:a_off atIndex:0];
      [encoder setBuffer:b_buf offset:b_off atIndex:1];
      [encoder setBuffer:bound_bias offset:bound_bias_off atIndex:2];
      [encoder setBuffer:c_buf offset:c_off atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      [encoder dispatchThreadgroups:MTLSizeMake(
                                        total_tiles, 1,
                                        static_cast<NSUInteger>(batch))
              threadsPerThreadgroup:MTLSizeMake(sm * sn * ks * 32, 1, 1)];
    }
  });
  return true;
}

// Bounded per-thread cache of direct MPSMatrixMultiplication kernels (zero
// MPSGraph overhead) for compute-bound FP32 SGEMMs (NN / TN / TT / BMM / huge
// NT) where Apple's native SGEMM microkernel runs at peak M5 FP32 throughput.
struct MPSMatMulKey {
  bool ta;
  bool tb;
  uint64_t m;
  uint64_t n;
  uint64_t k;
  bool operator==(const MPSMatMulKey& o) const {
    return ta == o.ta && tb == o.tb && m == o.m && n == o.n && k == o.k;
  }
};

struct MPSMatMulKeyHash {
  size_t operator()(const MPSMatMulKey& x) const noexcept {
    size_t h = static_cast<size_t>(x.ta) | (static_cast<size_t>(x.tb) << 1);
    h ^= std::hash<uint64_t>{}(x.m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct MPSMatMulCache {
  std::unordered_map<MPSMatMulKey, MPSMatrixMultiplication*, MPSMatMulKeyHash> map;
  ~MPSMatMulCache() { clear(); }
  void clear() {
    for (auto& kv : map) {
      [kv.second release];
    }
    map.clear();
  }
  MPSMatrixMultiplication* get(id<MTLDevice> dev, bool ta, bool tb,
                               uint64_t m, uint64_t n, uint64_t k) {
    MPSMatMulKey key{ta, tb, m, n, k};
    auto it = map.find(key);
    if (it != map.end()) {
      return it->second;
    }
    if (map.size() >= 256) {
      clear();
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

struct MPSMatDescKey {
  uint64_t rows;
  uint64_t cols;
  uint64_t batch;
  uint64_t row_bytes;
  uint64_t matrix_bytes;
  bool operator==(const MPSMatDescKey& o) const {
    return rows == o.rows && cols == o.cols && batch == o.batch &&
           row_bytes == o.row_bytes && matrix_bytes == o.matrix_bytes;
  }
};

struct MPSMatDescKeyHash {
  size_t operator()(const MPSMatDescKey& x) const noexcept {
    size_t h = std::hash<uint64_t>{}(x.rows);
    h ^= std::hash<uint64_t>{}(x.cols) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.batch) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.row_bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(x.matrix_bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

// Bounded per-thread cache of immutable FP32 MPSMatrixDescriptor metadata
// (holds zero MTLBuffer references, eliminating 3 ObjC allocs per SGEMM).
struct MPSMatDescCache {
  std::unordered_map<MPSMatDescKey, MPSMatrixDescriptor*, MPSMatDescKeyHash> map;
  ~MPSMatDescCache() { clear(); }
  void clear() {
    for (auto& kv : map) {
      [kv.second release];
    }
    map.clear();
  }
  void maybe_evict() {
    if (map.size() > 508) {
      clear();
    }
  }
  MPSMatrixDescriptor* get(uint64_t rows, uint64_t cols, uint64_t batch,
                           uint64_t row_bytes, uint64_t matrix_bytes) {
    MPSMatDescKey key{rows, cols, batch, row_bytes, matrix_bytes};
    auto it = map.find(key);
    if (it != map.end()) {
      return it->second;
    }
    MPSMatrixDescriptor* desc = (batch > 1)
        ? [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                                columns:static_cast<NSUInteger>(cols)
                                               matrices:static_cast<NSUInteger>(batch)
                                               rowBytes:static_cast<NSUInteger>(row_bytes)
                                            matrixBytes:static_cast<NSUInteger>(matrix_bytes)
                                               dataType:MPSDataTypeFloat32]
        : [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                                columns:static_cast<NSUInteger>(cols)
                                               rowBytes:static_cast<NSUInteger>(row_bytes)
                                               dataType:MPSDataTypeFloat32];
    if (desc == nil) {
      return nil;
    }
    [desc retain];
    map.emplace(key, desc);
    return desc;
  }
};

bool try_mps_matrix_mul_fp32(
    id<MTLBuffer> a_buf, NSUInteger a_off, bool ta, uint32_t lda,
    uint64_t a_bstride,
    id<MTLBuffer> b_buf, NSUInteger b_off, bool tb, uint32_t ldb,
    uint64_t b_bstride,
    id<MTLBuffer> c_buf, NSUInteger c_off, uint32_t ldc,
    uint64_t c_bstride,
    int64_t m, int64_t k, int64_t n, int64_t batch) {
  if (!a_buf || !b_buf || !c_buf) {
    return false;
  }
  if ((a_off & 3u) != 0u || (b_off & 3u) != 0u || (c_off & 3u) != 0u) {
    return false;
  }
  const uint64_t a_rows = static_cast<uint64_t>(ta ? k : m);
  const uint64_t a_cols = static_cast<uint64_t>(ta ? m : k);
  const uint64_t b_rows = static_cast<uint64_t>(tb ? n : k);
  const uint64_t b_cols = static_cast<uint64_t>(tb ? k : n);
  const uint64_t c_rows = static_cast<uint64_t>(m);
  const uint64_t c_cols = static_cast<uint64_t>(n);
  if (uint64_t(lda) < a_cols || uint64_t(ldb) < b_cols ||
      uint64_t(ldc) < c_cols) {
    return false;
  }
  const uint64_t a_rb = uint64_t(lda) * 4ULL;
  const uint64_t b_rb = uint64_t(ldb) * 4ULL;
  const uint64_t c_rb = uint64_t(ldc) * 4ULL;
  const uint64_t a_mat_min = a_rows * a_rb;
  const uint64_t b_mat_min = b_rows * b_rb;
  const uint64_t c_mat_min = c_rows * c_rb;
  const uint64_t a_mb = (batch > 1) ? (a_bstride * 4ULL) : a_mat_min;
  const uint64_t b_mb = (batch > 1) ? (b_bstride * 4ULL) : b_mat_min;
  const uint64_t c_mb = (batch > 1) ? (c_bstride * 4ULL) : c_mat_min;
  if (batch > 1) {
    if (a_mb < a_mat_min || b_mb < b_mat_min || c_mb < c_mat_min) {
      return false;
    }
  }
  const uint64_t ub = static_cast<uint64_t>(batch);
  if (uint64_t(a_off) + ub * a_mb > [a_buf length] ||
      uint64_t(b_off) + ub * b_mb > [b_buf length] ||
      uint64_t(c_off) + ub * c_mb > [c_buf length]) {
    return false;
  }

  MPSStream* stream = getCurrentMPSStream();
  if (stream->isCapturing()) {
    return false;
  }
  thread_local MPSMatMulCache mm_cache;
  thread_local MPSMatDescCache desc_cache;
  MPSMatrixMultiplication* mm = nil;
  MPSMatrixDescriptor* descA = nil;
  MPSMatrixDescriptor* descB = nil;
  MPSMatrixDescriptor* descC = nil;
  @autoreleasepool {
    mm = mm_cache.get(
        stream->device(), ta, tb, static_cast<uint64_t>(m),
        static_cast<uint64_t>(n), static_cast<uint64_t>(k));
    if (mm == nil) {
      return false;
    }
    desc_cache.maybe_evict();
    descA = desc_cache.get(a_rows, a_cols, ub, a_rb, a_mb);
    descB = desc_cache.get(b_rows, b_cols, ub, b_rb, b_mb);
    descC = desc_cache.get(c_rows, c_cols, ub, c_rb, c_mb);
    if (descA == nil || descB == nil || descC == nil) {
      return false;
    }
  }

  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:a_buf
                                                   offset:a_off
                                               descriptor:descA];
      MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:b_buf
                                                   offset:b_off
                                               descriptor:descB];
      MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:c_buf
                                                   offset:c_off
                                               descriptor:descC];
      mm.batchStart = 0;
      mm.batchSize = static_cast<NSUInteger>(batch);
      stream->endKernelCoalescing();
      [mm encodeToCommandBuffer:stream->commandBuffer()
                     leftMatrix:matA
                    rightMatrix:matB
                   resultMatrix:matC];
      [matA release];
      [matB release];
      [matC release];
    }
  });
  return true;
}

struct FusedAddMMGraphKey {
  int64_t m;
  int64_t k;
  int64_t n;
  bool tb;
  bool operator==(const FusedAddMMGraphKey& o) const {
    return m == o.m && k == o.k && n == o.n && tb == o.tb;
  }
};

struct FusedAddMMGraphKeyHash {
  size_t operator()(const FusedAddMMGraphKey& x) const noexcept {
    uint64_t h = static_cast<uint64_t>(x.m) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(x.k) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<uint64_t>(x.n) * 0x94d049bb133111ebULL;
    h ^= x.tb ? 1ULL : 0ULL;
    return static_cast<size_t>(h ^ (h >> 30));
  }
};

struct FusedAddMMGraphSlot {
  MPSGraph* graph = nil;
  MPSGraphTensor* bias_t = nil;
  MPSGraphTensor* a_t = nil;
  MPSGraphTensor* b_t = nil;
  MPSGraphTensor* out_t = nil;
  MPSShape* bias_shape = nil;
  MPSShape* a_shape = nil;
  MPSShape* b_shape = nil;
  MPSShape* out_shape = nil;
};

struct FusedAddMMGraphCache {
  std::unordered_map<FusedAddMMGraphKey, FusedAddMMGraphSlot,
                     FusedAddMMGraphKeyHash>
      map;
  ~FusedAddMMGraphCache() { clear(); }
  void clear() {
    for (auto& kv : map) {
      [kv.second.graph release];
      [kv.second.bias_t release];
      [kv.second.a_t release];
      [kv.second.b_t release];
      [kv.second.out_t release];
      [kv.second.bias_shape release];
      [kv.second.a_shape release];
      [kv.second.b_shape release];
      [kv.second.out_shape release];
    }
    map.clear();
  }
  const FusedAddMMGraphSlot* get(int64_t m, int64_t k, int64_t n, bool tb) {
    FusedAddMMGraphKey key{m, k, n, tb};
    auto it = map.find(key);
    if (it != map.end()) {
      return &it->second;
    }
    if (map.size() >= 128) {
      clear();
    }
    MPSShape* biasShape = @[ @1, @(n) ];
    MPSShape* aShape = @[ @(m), @(k) ];
    MPSShape* bShape = tb ? @[ @(n), @(k) ] : @[ @(k), @(n) ];
    MPSShape* outShape = @[ @(m), @(n) ];
    MPSGraph* graph = [[MPSGraph alloc] init];
    MPSGraphTensor* inp = [graph placeholderWithShape:biasShape
                                             dataType:MPSDataTypeFloat32
                                                 name:@"bias"];
    MPSGraphTensor* at = [graph placeholderWithShape:aShape
                                            dataType:MPSDataTypeFloat32
                                                name:@"a"];
    MPSGraphTensor* bt = [graph placeholderWithShape:bShape
                                            dataType:MPSDataTypeFloat32
                                                name:@"b"];
    MPSGraphTensor* bt_eff =
        tb ? [graph transposeTensor:bt
                          dimension:0
                      withDimension:1
                               name:@"b_t"]
           : bt;
    MPSGraphTensor* product =
        [graph matrixMultiplicationWithPrimaryTensor:at
                                     secondaryTensor:bt_eff
                                                name:@"mm"];
    MPSGraphTensor* result =
        [graph additionWithPrimaryTensor:product
                         secondaryTensor:inp
                                    name:@"add_bias"];
    FusedAddMMGraphSlot slot;
    slot.graph = graph;  // already +1 from alloc/init
    slot.bias_t = [inp retain];
    slot.a_t = [at retain];
    slot.b_t = [bt retain];
    slot.out_t = [result retain];
    slot.bias_shape = [biasShape retain];
    slot.a_shape = [aShape retain];
    slot.b_shape = [bShape retain];
    slot.out_shape = [outShape retain];
    auto ins = map.emplace(key, slot);
    return &ins.first->second;
  }
};

// Fused FP32 GEMM + 1D broadcast bias epilogue via MPSGraph without weight
// transpose copy or bias expansion, encoded into the active command buffer
// (SyncType::NONE) so large linear/addmm avoids a second DRAM roundtrip.
bool try_mps_graph_addmm_fp32(
    id<MTLBuffer> a_buf, id<MTLBuffer> b_buf, bool tb,
    id<MTLBuffer> bias_buf, id<MTLBuffer> c_buf,
    int64_t m, int64_t k, int64_t n) {
  if (!a_buf || !b_buf || !bias_buf || !c_buf) {
    return false;
  }
  MPSStream* stream = getCurrentMPSStream();
  if (stream->isCapturing()) {
    return false;
  }
  thread_local FusedAddMMGraphCache graph_cache;
  @autoreleasepool {
    const FusedAddMMGraphSlot* slot = graph_cache.get(m, k, n, tb);
    if (!slot || !slot->graph) {
      return false;
    }
    MPSGraphTensorData* biasData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:bias_buf
                                                 shape:slot->bias_shape
                                              dataType:MPSDataTypeFloat32]
            autorelease];
    MPSGraphTensorData* aData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:a_buf
                                                 shape:slot->a_shape
                                              dataType:MPSDataTypeFloat32]
            autorelease];
    MPSGraphTensorData* bData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:b_buf
                                                 shape:slot->b_shape
                                              dataType:MPSDataTypeFloat32]
            autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:c_buf
                                                 shape:slot->out_shape
                                              dataType:MPSDataTypeFloat32]
            autorelease];
    NSDictionary* feeds = @{
      slot->bias_t : biasData,
      slot->a_t : aData,
      slot->b_t : bData,
    };
    NSDictionary* results = @{slot->out_t : outData};
    stream->executeMPSGraph(slot->graph, feeds, results, SyncType::NONE);
  }
  return true;
}

uint64_t cached_mps_core_count() {
  static const uint64_t cores =
      std::max<uint64_t>(8u, static_cast<uint64_t>(getDeviceCaps().coreCount));
  return cores;
}

// Dispatches bandwidth-saturated GEMV for small M (M <= 8, !ta), Thin-M
// Split-K NAX GEMM for M in 9..64 (half/bf16), direct MPSMatrixMultiplication
// for compute-bound FP32 NN/TN/TT/BMM/large-NT GEMMs, or Metal 4 MPP matmul2d
// across FP32/FP16/BF16 with zero-copy NN/NT/TN/TT support.
bool dispatch_mpp_gemm_raw(DType dt,
                           id<MTLBuffer> a_buf, NSUInteger a_off, bool ta,
                           uint32_t lda, uint64_t a_bstride,
                           id<MTLBuffer> b_buf, NSUInteger b_off, bool tb,
                           uint32_t ldb, uint64_t b_bstride,
                           id<MTLBuffer> c_buf, NSUInteger c_off,
                           uint32_t ldc, uint64_t c_bstride,
                           int64_t m, int64_t k, int64_t n, int64_t batch) {
  if (!is_mpp_gemm_dtype(dt) || m <= 0 || k <= 0 || n <= 0 || batch <= 0) {
    return false;
  }
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (m > kInt32Max || k > kInt32Max || n > kInt32Max || batch > kInt32Max) {
    return false;
  }

  // Decode / small-M fast path: dedicated SIMD-group GEMV saturates memory
  // bandwidth without wasting 2D cooperative tile rows.
  if (!ta && m <= 8) {
    if (dispatch_gemv_raw(dt, a_buf, a_off, lda, a_bstride,
                          b_buf, b_off, tb, ldb, b_bstride,
                          nil, 0, false, 0, 0, 1.0f, 0.0f,
                          c_buf, c_off, ldc, c_bstride, m, k, n, batch)) {
      return true;
    }
  }

  // Strict IEEE-754 FP32 GEMM: prefer pure-Metal software-pipelined 8x8
  // simdgroup_float8x8 kernel inside the concurrent compute encoder (zero
  // encoder switch, zero framework alloc overhead, hardware-friendly L2
  // swizzle) when aligned; fall back to MPSMatrixMultiplication otherwise.
  const bool use_tf32 = mps_allow_tf32(dt) && has_mpp();
  if (dt == DType::Float32 && !use_tf32 && m >= 64 && n >= 32 && k >= 16) {
    const bool is_nt_sg = (!ta && tb);
    const bool use_nt_64x32 = is_nt_sg && (n % 64 != 0) && (n % 32 == 0) &&
                              (k % 32 == 0);
    const uint32_t sg_bm = 64u;
    const uint32_t sg_bn = use_nt_64x32 ? 32u : 64u;
    const uint32_t sg_bk = use_nt_64x32 ? 32u : 16u;
    const bool sg_aligned =
        (m % sg_bm == 0) && (n % sg_bn == 0) && (k % sg_bk == 0) &&
        ((a_off & 15u) == 0u) && ((b_off & 15u) == 0u) &&
        ((c_off & 15u) == 0u) && ((lda & 3u) == 0u) && ((ldb & 3u) == 0u) &&
        ((ldc & 3u) == 0u) &&
        (batch == 1 || (((a_bstride & 3u) == 0u) && ((b_bstride & 3u) == 0u) &&
                        ((c_bstride & 3u) == 0u)));
    if (sg_aligned) {
      const uint32_t t_bits = (ta ? 2u : 0u) | (tb ? 1u : 0u);
      const uint64_t key = kKeyFamGemmSGFp32Al | (uint64_t(t_bits) << 24) |
                           (uint64_t(sg_bm) << 16) | (uint64_t(sg_bn) << 8) |
                           uint64_t(sg_bk);
      MTLComputePipelineState_t sg_pso = get_cached_blas_pso(key, [&]() {
        return std::string("gemm_sg_fp32_al_") + transpose_tag(ta, tb) + "_" +
               std::to_string(sg_bm) + "_" + std::to_string(sg_bn) + "_" +
               std::to_string(sg_bk);
      });
      if (sg_pso != nil) {
        const uint64_t tiles_n =
            (static_cast<uint64_t>(n) + sg_bn - 1) / sg_bn;
        const uint64_t tiles_m =
            (static_cast<uint64_t>(m) + sg_bm - 1) / sg_bm;
        const uint32_t sw_log =
            choose_gemm_swizzle_log(tiles_m, tiles_n, /*is_nn=*/(!ta && !tb));
        uint64_t grid_x = 0, grid_y = 0;
        compute_gemm_grid(tiles_m, tiles_n, sw_log, grid_x, grid_y);
        const uint32_t batch_u = static_cast<uint32_t>(batch);

        HostGemmMPPParams params{};
        params.m = static_cast<uint32_t>(m);
        params.k = static_cast<uint32_t>(k);
        params.n = static_cast<uint32_t>(n);
        params.batch = batch_u;
        params.lda = lda;
        params.ldb = ldb;
        params.ldc = ldc;
        params.swizzle_log = sw_log;
        params.batch_stride_a = a_bstride;
        params.batch_stride_b = b_bstride;
        params.batch_stride_c = c_bstride;

        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:sg_pso];
            [encoder setBuffer:a_buf offset:a_off atIndex:0];
            [encoder setBuffer:b_buf offset:b_off atIndex:1];
            [encoder setBuffer:c_buf offset:c_off atIndex:2];
            [encoder setBytes:&params length:sizeof(params) atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, batch_u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        });
        return true;
      }
    }
  }

  if (dt == DType::Float32 && !use_tf32 && m >= 64 && n >= 64 && k >= 64) {
    const double work =
        static_cast<double>(m) * static_cast<double>(n) *
        static_cast<double>(k) * static_cast<double>(batch);
    const bool is_nt_2d = (batch == 1 && !ta && tb);
    const bool large_enough =
        (batch > 1)
            ? (work >= 8388608.0)
            : (work >= 8388608.0 &&
               ((m >= 128 && n >= 128) || (m >= 128 && k >= 128) ||
                (n >= 128 && k >= 128)));
    if (large_enough && (!is_nt_2d || (m >= 128 && n >= 128 && k >= 128 &&
                                       work >= 33554432.0))) {
      if (try_mps_matrix_mul_fp32(
              a_buf, a_off, ta, lda, a_bstride,
              b_buf, b_off, tb, ldb, b_bstride,
              c_buf, c_off, ldc, c_bstride,
              m, k, n, batch)) {
        return true;
      }
    }
  }

  if (!has_mpp()) {
    return false;
  }

  // Thin-M prefill / small-batch decode / speculative verify fast path.
  if (!ta && m >= 9 && m <= 64 && n >= 64 && k >= 128 &&
      (dt == DType::Float16 || dt == DType::BFloat16)) {
    if (dispatch_mpp_thin_gemm_raw(
            dt, a_buf, a_off, lda, a_bstride,
            b_buf, b_off, tb, ldb, b_bstride,
            nil, 0, false, 0, 0, 1.0f, 0.0f,
            c_buf, c_off, ldc, c_bstride, m, k, n, batch)) {
      return true;
    }
  }

  // Core-aware tile selection: prefer larger 128x64 / 64x128 / 128x128 tiles
  // only when the grid still produces enough threadgroups to saturate all GPU
  // cores; use 32x32 (NSG=2) on narrow or small/medium training shapes (e.g.
  // linear backward dW, PINN/PPO/GAT/MoE expert GEMMs) so cores never sit idle.
  const uint64_t core_count = cached_mps_core_count();
  auto tile_count = [&](uint32_t tm, uint32_t tn) -> uint64_t {
    return ((static_cast<uint64_t>(m) + tm - 1) / tm) *
           ((static_cast<uint64_t>(n) + tn - 1) / tn) *
           static_cast<uint64_t>(batch);
  };

  // Register-tiled 16x32x16 cooperative NAX GEMM for opt-in TF32 FP32.
  if (use_tf32 && m >= 32 && n >= 32 && k >= 32) {
    uint32_t rbm = 64u, rbn = 64u, rnsg = 4u;
    if (m >= 128 && n >= 128 && tile_count(128, 128) >= core_count * 2) {
      rbm = 128u;
      rbn = 128u;
      rnsg = 16u;
    } else if (m >= 64 && n >= 128 && tile_count(64, 128) >= core_count * 2) {
      rbm = 64u;
      rbn = 128u;
      rnsg = 8u;
    } else if (m >= 128 && n >= 64 && tile_count(128, 64) >= core_count * 2) {
      rbm = 128u;
      rbn = 64u;
      rnsg = 8u;
    }
    uint32_t rbk = 64u;
    if (rbm == 128u && rbn == 128u) {
      rbk = (k >= 512 && (k % 512 == 0)) ? 512u
                                         : ((k >= 256) ? 256u : 64u);
    } else if (rbm == 64u && rbn == 128u) {
      rbk = (k >= 512 && (k % 512 == 0)) ? 512u
                                         : ((k >= 256) ? 256u : 64u);
    } else if (rbm == 128u && rbn == 64u) {
      rbk = 512u;
    } else if (k >= 256) {
      rbk = 256u;
    }
    const uint32_t v4_mask = 4u * blas_dtype_bytes(dt) - 1u;
    const bool is_al_v4 =
        (m % rbm == 0) && (n % rbn == 0) && (k % rbk == 0) &&
        ((a_off & v4_mask) == 0u) && ((b_off & v4_mask) == 0u) &&
        ((c_off & v4_mask) == 0u) && ((lda & 3u) == 0u) && ((ldb & 3u) == 0u) &&
        ((ldc & 3u) == 0u) &&
        (batch == 1 || (((a_bstride & 3u) == 0u) && ((b_bstride & 3u) == 0u) &&
                        ((c_bstride & 3u) == 0u)));
    if (use_tf32 || is_al_v4) {
      const uint32_t dt_id = use_tf32 ? 4u : blas_dtype_id(dt);
      const uint32_t t_bits = (ta ? 2u : 0u) | (tb ? 1u : 0u);
      const uint64_t fam = is_al_v4 ? kKeyFamGemmNaxRegAl : kKeyFamGemmNaxReg;
      const uint64_t key = fam | (uint64_t(dt_id) << 32) |
                           (uint64_t(t_bits) << 24) | (uint64_t(rbm) << 16) |
                           (uint64_t(rbn) << 8) | uint64_t(rbk >> 4);
      MTLComputePipelineState_t rpso = get_cached_blas_pso(key, [&]() {
        const std::string dtag =
            use_tf32 ? "tf32" : scalarToMetalTypeString(dt);
        return std::string(is_al_v4 ? "gemm_nax_reg_al_" : "gemm_nax_reg_") +
               dtag + "_" + transpose_tag(ta, tb) + "_" + std::to_string(rbm) +
               "_" + std::to_string(rbn) + "_" + std::to_string(rbk);
      });
      if (rpso != nil) {
        const uint64_t tiles_n = (static_cast<uint64_t>(n) + rbn - 1) / rbn;
        const uint64_t tiles_m = (static_cast<uint64_t>(m) + rbm - 1) / rbm;
        const uint32_t sw_log =
            choose_gemm_swizzle_log(tiles_m, tiles_n, /*is_nn=*/(!ta && !tb));
        uint64_t grid_x = 0, grid_y = 0;
        compute_gemm_grid(tiles_m, tiles_n, sw_log, grid_x, grid_y);
        const uint32_t batch_u = static_cast<uint32_t>(batch);
        HostGemmMPPParams params{};
        params.m = static_cast<uint32_t>(m);
        params.k = static_cast<uint32_t>(k);
        params.n = static_cast<uint32_t>(n);
        params.batch = batch_u;
        params.lda = lda;
        params.ldb = ldb;
        params.ldc = ldc;
        params.swizzle_log = sw_log;
        params.batch_stride_a = a_bstride;
        params.batch_stride_b = b_bstride;
        params.batch_stride_c = c_bstride;
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:rpso];
            [encoder setBuffer:a_buf offset:a_off atIndex:0];
            [encoder setBuffer:b_buf offset:b_off atIndex:1];
            [encoder setBuffer:c_buf offset:c_off atIndex:2];
            [encoder setBytes:&params length:sizeof(params) atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, batch_u)
                    threadsPerThreadgroup:MTLSizeMake(rnsg * 32, 1, 1)];
          }
        });
        return true;
      }
    }
  }

  uint32_t bm = 64, bn = 64, nsg = 4;
  if ((!ta || !tb) &&
      (m <= 32 || n <= 32 || tile_count(64, 64) < core_count ||
       ((m <= 64 || n <= 64) && tile_count(64, 64) < core_count * 2))) {
    bm = 32;
    bn = 32;
    nsg = 2;
  } else if ((!ta || !tb) && dt != DType::Float32 && m >= 256 && n >= 256 &&
             k >= 256 && tile_count(128, 128) >= core_count * 2) {
    bm = 128;
    bn = 128;
    nsg = 8;
  } else if ((!ta || !tb) && m >= 128 && n >= 128) {
    // When N > M, B is larger than A: BM=128 halves B reloads while NSG=8
    // halves per-thread accumulator register pressure (32 floats/thread).
    const uint32_t cand_bm = (n > m) ? 128u : 64u;
    const uint32_t cand_bn = (n > m) ? 64u : 128u;
    if (tile_count(cand_bm, cand_bn) >= core_count * 2) {
      bm = cand_bm;
      bn = cand_bn;
      nsg = 8;
    } else if (tile_count(64, 64) < core_count && m <= 256 && n <= 256) {
      bm = 32;
      bn = 32;
      nsg = 2;
    }
  } else if ((!ta || !tb) && m >= 64 && n >= 128 &&
             tile_count(64, 128) >= core_count) {
    bm = 64;
    bn = 128;
    nsg = 4;
  }

  const uint32_t dt_id = blas_dtype_id(dt);
  const uint32_t t_bits = (ta ? 2u : 0u) | (tb ? 1u : 0u);
  auto lookup_gemm = [&](uint32_t tm, uint32_t tn, uint32_t tnsg) {
    const uint64_t key = kKeyFamGemmMPP | (uint64_t(dt_id) << 32) |
                         (uint64_t(t_bits) << 24) | (uint64_t(tm) << 16) |
                         (uint64_t(tn) << 8) | uint64_t(tnsg);
    return get_cached_blas_pso(key, [&]() {
      return "gemm_mpp_" + scalarToMetalTypeString(dt) + "_" +
             transpose_tag(ta, tb) + "_" + std::to_string(tm) + "_" +
             std::to_string(tn) + "_" + std::to_string(tnsg);
    });
  };

  MTLComputePipelineState_t pso = lookup_gemm(bm, bn, nsg);
  if (pso == nil && (bm != 64 || bn != 64 || nsg != 4)) {
    bm = 64;
    bn = 64;
    nsg = 4;
    pso = lookup_gemm(bm, bn, nsg);
  }
  if (pso == nil) {
    return false;
  }

  const uint64_t tiles_n = (static_cast<uint64_t>(n) + bn - 1) / bn;
  const uint64_t tiles_m = (static_cast<uint64_t>(m) + bm - 1) / bm;
  const uint32_t sw_log =
      choose_gemm_swizzle_log(tiles_m, tiles_n, /*is_nn=*/(!ta && !tb));
  uint64_t grid_x = 0, grid_y = 0;
  compute_gemm_grid(tiles_m, tiles_n, sw_log, grid_x, grid_y);
  const uint32_t batch_u = static_cast<uint32_t>(batch);

  HostGemmMPPParams params{};
  params.m = static_cast<uint32_t>(m);
  params.k = static_cast<uint32_t>(k);
  params.n = static_cast<uint32_t>(n);
  params.batch = batch_u;
  params.lda = lda;
  params.ldb = ldb;
  params.ldc = ldc;
  params.swizzle_log = sw_log;
  params.batch_stride_a = a_bstride;
  params.batch_stride_b = b_bstride;
  params.batch_stride_c = c_bstride;

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:a_buf offset:a_off atIndex:0];
      [encoder setBuffer:b_buf offset:b_off atIndex:1];
      [encoder setBuffer:c_buf offset:c_off atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, batch_u)
              threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
    }
  });
  return true;
}

bool try_mpp_gemm_2d(const Tensor& a, const Tensor& b, Tensor& output) {
  if (!is_mpp_gemm_dtype(a.dtype()) || a.dtype() != b.dtype() ||
      a.dtype() != output.dtype()) {
    return false;
  }
  if (!has_mpp() && a.size(0) > 8) {
    return false;
  }
  MatrixView2D va = prepare_matrix_2d(a);
  MatrixView2D vb = prepare_matrix_2d(b);
  id<MTLBuffer> c_buf = mtlBufferOf(output);
  return dispatch_mpp_gemm_raw(
      a.dtype(), va.buffer, va.byte_offset, va.transposed, va.ld, 0,
      vb.buffer, vb.byte_offset, vb.transposed, vb.ld, 0,
      c_buf, 0, static_cast<uint32_t>(output.size(1)), 0,
      a.size(0), a.size(1), b.size(1), 1);
}

bool try_mpp_gemm_3d(const Tensor& a, const Tensor& b, Tensor& output) {
  if (!is_mpp_gemm_dtype(a.dtype()) || a.dtype() != b.dtype() ||
      a.dtype() != output.dtype()) {
    return false;
  }
  if (!has_mpp() && a.size(1) > 8) {
    return false;
  }
  MatrixView3D va = prepare_matrix_3d(a);
  MatrixView3D vb = prepare_matrix_3d(b);
  id<MTLBuffer> c_buf = mtlBufferOf(output);
  const uint64_t c_bstride =
      static_cast<uint64_t>(output.size(1)) * static_cast<uint64_t>(output.size(2));
  return dispatch_mpp_gemm_raw(
      a.dtype(), va.buffer, va.byte_offset, va.transposed, va.ld, va.batch_stride,
      vb.buffer, vb.byte_offset, vb.transposed, vb.ld, vb.batch_stride,
      c_buf, 0, static_cast<uint32_t>(output.size(2)), c_bstride,
      a.size(1), a.size(2), b.size(2), a.size(0));
}

bool dispatch_mpp_addmm_raw(
    DType dt,
    id<MTLBuffer> a_buf, NSUInteger a_off, uint32_t lda,
    id<MTLBuffer> b_buf, NSUInteger b_off, bool tb, uint32_t ldb,
    id<MTLBuffer> bias_buf, NSUInteger bias_off,
    uint32_t bias_rs, uint32_t bias_cs, float alpha, float beta,
    id<MTLBuffer> c_buf, NSUInteger c_off,
    int64_t m, int64_t k, int64_t n) {
  // Decode / small-M fused bias GEMV fast path.
  if (m <= 8) {
    if (dispatch_gemv_raw(dt, a_buf, a_off, lda, 0,
                          b_buf, b_off, tb, ldb, 0,
                          bias_buf, bias_off, true, bias_rs, bias_cs, alpha, beta,
                          c_buf, c_off, static_cast<uint32_t>(n), 0, m, k, n, 1)) {
      return true;
    }
  }

  // Strict IEEE-754 FP32 fused addmm: software-pipelined simdgroup_float8x8
  // kernel inside the concurrent Metal compute encoder (zero MPSGraph).
  const bool use_tf32 = mps_allow_tf32(dt) && has_mpp();
  if (dt == DType::Float32 && !use_tf32 && m >= 64 && n >= 32 && k >= 16) {
    const bool use_nt_64x32 =
        tb && (n % 64 != 0) && (n % 32 == 0) && (k % 32 == 0);
    const uint32_t sg_bm = 64u;
    const uint32_t sg_bn = use_nt_64x32 ? 32u : 64u;
    const uint32_t sg_bk = use_nt_64x32 ? 32u : 16u;
    const bool sg_aligned =
        (m % sg_bm == 0) && (n % sg_bn == 0) && (k % sg_bk == 0) &&
        ((a_off & 15u) == 0u) && ((b_off & 15u) == 0u) &&
        ((c_off & 15u) == 0u) && ((lda & 3u) == 0u) && ((ldb & 3u) == 0u) &&
        ((static_cast<uint32_t>(n) & 3u) == 0u);
    if (sg_aligned) {
      const uint32_t tb_bit = tb ? 1u : 0u;
      const uint64_t key = kKeyFamAddmmSGFp32Al | (uint64_t(tb_bit) << 24) |
                           (uint64_t(sg_bm) << 16) | (uint64_t(sg_bn) << 8) |
                           uint64_t(sg_bk);
      MTLComputePipelineState_t sg_pso = get_cached_blas_pso(key, [&]() {
        return std::string("addmm_sg_fp32_al_") + (tb ? "nt" : "nn") + "_" +
               std::to_string(sg_bm) + "_" + std::to_string(sg_bn) + "_" +
               std::to_string(sg_bk);
      });
      if (sg_pso != nil) {
        const uint64_t tiles_n =
            (static_cast<uint64_t>(n) + sg_bn - 1) / sg_bn;
        const uint64_t tiles_m =
            (static_cast<uint64_t>(m) + sg_bm - 1) / sg_bm;
        const uint32_t sw_log =
            choose_gemm_swizzle_log(tiles_m, tiles_n, /*is_nn=*/(!tb));
        uint64_t grid_x = 0, grid_y = 0;
        compute_gemm_grid(tiles_m, tiles_n, sw_log, grid_x, grid_y);

        HostAddMMMPPParams params{};
        params.m = static_cast<uint32_t>(m);
        params.k = static_cast<uint32_t>(k);
        params.n = static_cast<uint32_t>(n);
        params.lda = lda;
        params.ldb = ldb;
        params.ldc = static_cast<uint32_t>(n);
        params.bias_row_stride = bias_rs;
        params.bias_col_stride = bias_cs;
        params.alpha = alpha;
        params.beta = beta;
        params.swizzle_log = sw_log;
        params.pad1 = 0u;

        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:sg_pso];
            [encoder setBuffer:a_buf offset:a_off atIndex:0];
            [encoder setBuffer:b_buf offset:b_off atIndex:1];
            [encoder setBuffer:bias_buf offset:bias_off atIndex:2];
            [encoder setBuffer:c_buf offset:c_off atIndex:3];
            [encoder setBytes:&params length:sizeof(params) atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        });
        return true;
      }
    }
  }

  // Compute-bound strict IEEE FP32 addmm fallback for unaligned shapes.
  if (dt == DType::Float32 && !use_tf32 && alpha == 1.0f && beta == 1.0f &&
      bias_rs == 0u && bias_cs == 1u && m >= 128 && n >= 128 && k >= 128 &&
      a_off == 0 && b_off == 0 && bias_off == 0 && c_off == 0 &&
      lda == static_cast<uint32_t>(k) &&
      ldb == static_cast<uint32_t>(tb ? k : n)) {
    const double work =
        static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    if (work >= 33554432.0) {
      if (try_mps_graph_addmm_fp32(a_buf, b_buf, tb, bias_buf, c_buf, m, k, n)) {
        return true;
      }
    }
  }

  if (!has_mpp()) {
    return false;
  }

  // Thin-M prefill / small-batch decode fused bias fast path.
  if (m >= 9 && m <= 64 && n >= 64 && k >= 128 &&
      (dt == DType::Float16 || dt == DType::BFloat16)) {
    if (dispatch_mpp_thin_gemm_raw(
            dt, a_buf, a_off, lda, 0,
            b_buf, b_off, tb, ldb, 0,
            bias_buf, bias_off, true, bias_rs, bias_cs, alpha, beta,
            c_buf, c_off, static_cast<uint32_t>(n), 0, m, k, n, 1)) {
      return true;
    }
  }

  const uint64_t core_count = cached_mps_core_count();
  auto tile_count = [&](uint32_t tm, uint32_t tn) -> uint64_t {
    return ((static_cast<uint64_t>(m) + tm - 1) / tm) *
           ((static_cast<uint64_t>(n) + tn - 1) / tn);
  };

  // Register-tiled 16x32x16 cooperative NAX AddMM for opt-in TF32 FP32
  // (float32MatmulPrecision != HIGHEST).
  if (use_tf32 && m >= 32 && n >= 32 && k >= 32) {
    const bool use_128 =
        (m >= 128 && n >= 128 && tile_count(128, 128) >= core_count * 2);
    const uint32_t rbm = use_128 ? 128u : 64u;
    const uint32_t rbn = use_128 ? 128u : 64u;
    const uint32_t rbk = (use_128 && k >= 512) ? 512u : 64u;
    const uint32_t rnsg = use_128 ? 16u : 4u;
    const bool is_al_v4 =
        (m % rbm == 0) && (n % rbn == 0) && (k % rbk == 0) &&
        ((a_off & 15u) == 0u) && ((b_off & 15u) == 0u) &&
        ((c_off & 15u) == 0u) && ((lda & 3u) == 0u) && ((ldb & 3u) == 0u) &&
        ((static_cast<uint32_t>(n) & 3u) == 0u);
    const uint32_t dt_id = 4u;
    const uint32_t tb_bit = tb ? 1u : 0u;
    const uint64_t fam = is_al_v4 ? kKeyFamAddmmNaxRegAl : kKeyFamAddmmNaxReg;
    const uint64_t key = fam | (uint64_t(dt_id) << 32) |
                         (uint64_t(tb_bit) << 24) | (uint64_t(rbm) << 16) |
                         (uint64_t(rbn) << 8) | uint64_t(rbk >> 4);
    MTLComputePipelineState_t rpso = get_cached_blas_pso(key, [&]() {
      return std::string(is_al_v4 ? "addmm_nax_reg_al_tf32_"
                                  : "addmm_nax_reg_tf32_") +
             (tb ? "nt" : "nn") + "_" + std::to_string(rbm) + "_" +
             std::to_string(rbn) + "_" + std::to_string(rbk);
    });
    if (rpso != nil) {
      const uint64_t tiles_n = (static_cast<uint64_t>(n) + rbn - 1) / rbn;
      const uint64_t tiles_m = (static_cast<uint64_t>(m) + rbm - 1) / rbm;
      const uint32_t sw_log =
          choose_gemm_swizzle_log(tiles_m, tiles_n, /*is_nn=*/(!tb));
      uint64_t grid_x = 0, grid_y = 0;
      compute_gemm_grid(tiles_m, tiles_n, sw_log, grid_x, grid_y);
      HostAddMMMPPParams params{};
      params.m = static_cast<uint32_t>(m);
      params.k = static_cast<uint32_t>(k);
      params.n = static_cast<uint32_t>(n);
      params.lda = lda;
      params.ldb = ldb;
      params.ldc = static_cast<uint32_t>(n);
      params.bias_row_stride = bias_rs;
      params.bias_col_stride = bias_cs;
      params.alpha = alpha;
      params.beta = beta;
      params.swizzle_log = sw_log;
      params.pad1 = 0u;
      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          auto encoder = stream->commandEncoder();
          [encoder setComputePipelineState:rpso];
          [encoder setBuffer:a_buf offset:a_off atIndex:0];
          [encoder setBuffer:b_buf offset:b_off atIndex:1];
          [encoder setBuffer:bias_buf offset:bias_off atIndex:2];
          [encoder setBuffer:c_buf offset:c_off atIndex:3];
          [encoder setBytes:&params length:sizeof(params) atIndex:4];
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
                  threadsPerThreadgroup:MTLSizeMake(rnsg * 32, 1, 1)];
        }
      });
      return true;
    }
  }

  uint32_t bm = 64, bn = 64, nsg = 4;
  if (m <= 32 || n <= 32 || tile_count(64, 64) < core_count ||
      ((m <= 64 || n <= 64) && tile_count(64, 64) < core_count * 2)) {
    bm = 32;
    bn = 32;
    nsg = 2;
  } else if (dt != DType::Float32 && m >= 256 && n >= 256 && k >= 256 &&
             tile_count(128, 128) >= core_count * 2) {
    bm = 128;
    bn = 128;
    nsg = 8;
  } else if (m >= 128 && n >= 128) {
    const uint32_t cand_bm = (n > m) ? 128u : 64u;
    const uint32_t cand_bn = (n > m) ? 64u : 128u;
    if (tile_count(cand_bm, cand_bn) >= core_count * 2) {
      bm = cand_bm;
      bn = cand_bn;
      nsg = 8;
    }
  } else if (m >= 64 && n >= 128 && tile_count(64, 128) >= core_count) {
    bm = 64;
    bn = 128;
    nsg = 4;
  }

  const uint32_t dt_id = blas_dtype_id(dt);
  const uint32_t tb_bit = tb ? 1u : 0u;
  auto lookup_addmm = [&](uint32_t tm, uint32_t tn, uint32_t tnsg) {
    const uint64_t key = kKeyFamAddmmMPP | (uint64_t(dt_id) << 32) |
                         (uint64_t(tb_bit) << 24) | (uint64_t(tm) << 16) |
                         (uint64_t(tn) << 8) | uint64_t(tnsg);
    return get_cached_blas_pso(key, [&]() {
      return "addmm_mpp_" + scalarToMetalTypeString(dt) + "_" +
             (tb ? "nt" : "nn") + "_" + std::to_string(tm) + "_" +
             std::to_string(tn) + "_" + std::to_string(tnsg);
    });
  };

  MTLComputePipelineState_t pso = lookup_addmm(bm, bn, nsg);
  if (pso == nil && (bm != 64 || bn != 64 || nsg != 4)) {
    bm = 64;
    bn = 64;
    nsg = 4;
    pso = lookup_addmm(bm, bn, nsg);
  }
  if (pso == nil) {
    return false;
  }

  const uint64_t tiles_n = (static_cast<uint64_t>(n) + bn - 1) / bn;
  const uint64_t tiles_m = (static_cast<uint64_t>(m) + bm - 1) / bm;
  const uint32_t sw_log =
      choose_gemm_swizzle_log(tiles_m, tiles_n, /*is_nn=*/(!tb));
  uint64_t grid_x = 0, grid_y = 0;
  compute_gemm_grid(tiles_m, tiles_n, sw_log, grid_x, grid_y);

  HostAddMMMPPParams params{};
  params.m = static_cast<uint32_t>(m);
  params.k = static_cast<uint32_t>(k);
  params.n = static_cast<uint32_t>(n);
  params.lda = lda;
  params.ldb = ldb;
  params.ldc = static_cast<uint32_t>(n);
  params.bias_row_stride = bias_rs;
  params.bias_col_stride = bias_cs;
  params.alpha = alpha;
  params.beta = beta;
  params.swizzle_log = sw_log;
  params.pad1 = 0u;

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:a_buf offset:a_off atIndex:0];
      [encoder setBuffer:b_buf offset:b_off atIndex:1];
      [encoder setBuffer:bias_buf offset:bias_off atIndex:2];
      [encoder setBuffer:c_buf offset:c_off atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
              threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
    }
  });
  return true;
}

bool try_mpp_addmm(const Tensor& input, const Tensor& mat1, const Tensor& mat2,
                   Tensor& output, float beta, float alpha) {
  const DType dt = mat1.dtype();
  if (!is_mpp_gemm_dtype(dt) || input.dtype() != dt || mat2.dtype() != dt ||
      output.dtype() != dt) {
    return false;
  }
  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  const int64_t n = mat2.size(1);
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (m <= 0 || k <= 0 || n <= 0 || m > kInt32Max || k > kInt32Max ||
      n > kInt32Max) {
    return false;
  }
  if (!has_mpp() && m > 8) {
    return false;
  }

  MatrixView2D va = prepare_matrix_2d(mat1);
  MatrixView2D vb = prepare_matrix_2d(mat2);
  if (va.transposed) {
    // Only NN/NT are instantiated for addmm; materialize A if transposed.
    Tensor mat1_c = materializeForGraph(mat1);
    va = prepare_matrix_2d(mat1_c);
  }

  // Resolve bias broadcast strides without materializing an expanded copy.
  Tensor bias_c = materializeForGraph(input);
  uint32_t bias_rs = 0;
  uint32_t bias_cs = 0;
  if (bias_c.numel() == 1) {
    bias_rs = 0;
    bias_cs = 0;
  } else if (bias_c.dim() == 1 && bias_c.size(0) == n) {
    bias_rs = 0;
    bias_cs = 1;
  } else if (bias_c.dim() == 2) {
    const int64_t bm_dim = bias_c.size(0);
    const int64_t bn_dim = bias_c.size(1);
    if ((bm_dim != 1 && bm_dim != m) || (bn_dim != 1 && bn_dim != n)) {
      return false;
    }
    bias_rs = (bm_dim == 1) ? 0 : static_cast<uint32_t>(bn_dim);
    bias_cs = (bn_dim == 1) ? 0 : 1;
  } else {
    return false;
  }

  id<MTLBuffer> bias_buf = mtlBufferOf(bias_c);
  id<MTLBuffer> c_buf = mtlBufferOf(output);
  return dispatch_mpp_addmm_raw(
      dt, va.buffer, va.byte_offset, va.ld,
      vb.buffer, vb.byte_offset, vb.transposed, vb.ld,
      bias_buf, 0, bias_rs, bias_cs, alpha, beta,
      c_buf, 0, m, k, n);
}

bool try_mpp_mm_plus_mm(const Tensor& a1, const Tensor& b1,
                        const Tensor& a2, const Tensor& b2,
                        Tensor& output) {
  const DType dt = a1.dtype();
  if (!has_mpp() || !is_mpp_gemm_dtype(dt) || b1.dtype() != dt ||
      a2.dtype() != dt || b2.dtype() != dt || output.dtype() != dt) {
    return false;
  }
  const int64_t m = a1.size(0);
  const int64_t k1 = a1.size(1);
  const int64_t k2 = a2.size(1);
  const int64_t n = b1.size(1);
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (m <= 0 || k1 <= 0 || k2 <= 0 || n <= 0 || m > kInt32Max ||
      k1 > kInt32Max || k2 > kInt32Max || n > kInt32Max) {
    return false;
  }

  const uint64_t key = kKeyFamMMPlusMM | uint64_t(blas_dtype_id(dt));
  MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
    return "mm_plus_mm_mpp_" + scalarToMetalTypeString(dt) + "_64_64_4";
  });
  if (pso == nil) {
    return false;
  }

  Tensor a1_c = materializeForGraph(a1);
  Tensor b1_c = materializeForGraph(b1);
  Tensor a2_c = materializeForGraph(a2);
  Tensor b2_c = materializeForGraph(b2);

  HostMMPlusMMMPPParams params{};
  params.m = static_cast<uint32_t>(m);
  params.k1 = static_cast<uint32_t>(k1);
  params.k2 = static_cast<uint32_t>(k2);
  params.n = static_cast<uint32_t>(n);
  params.lda1 = static_cast<uint32_t>(k1);
  params.ldb1 = static_cast<uint32_t>(n);
  params.lda2 = static_cast<uint32_t>(k2);
  params.ldb2 = static_cast<uint32_t>(n);
  params.ldc = static_cast<uint32_t>(n);

  const uint64_t grid_x = (static_cast<uint64_t>(n) + 63) / 64;
  const uint64_t grid_y = (static_cast<uint64_t>(m) + 63) / 64;
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, a1_c, b1_c, a2_c, b2_c, output, params);
      [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });
  return true;
}

// Single-entry thread-local memo for MPSGraph fallback matmul.
struct MatMulCall {
  std::vector<int64_t> a_shape;
  std::vector<int64_t> b_shape;
  std::vector<int64_t> out_shape;
  DType a_dtype = DType::Undefined;
  DType b_dtype = DType::Undefined;
  DType out_dtype = DType::Undefined;
  CachedGraph* entry = nullptr;
  MPSShape* a_shape_obj = nil;
  MPSShape* b_shape_obj = nil;
  MPSShape* out_shape_obj = nil;
  id<MTLBuffer> a_buf = nil;
  id<MTLBuffer> b_buf = nil;
  id<MTLBuffer> out_buf = nil;
  MPSGraphTensorData* a_data = nil;
  MPSGraphTensorData* b_data = nil;
  MPSGraphTensorData* out_data = nil;
  NSDictionary* feeds = nil;
  NSDictionary* results = nil;

  ~MatMulCall() { reset(); }

  void reset_views() {
    [a_buf release];
    [b_buf release];
    [out_buf release];
    [a_data release];
    [b_data release];
    [out_data release];
    [feeds release];
    [results release];
    a_buf = nil;
    b_buf = nil;
    out_buf = nil;
    a_data = nil;
    b_data = nil;
    out_data = nil;
    feeds = nil;
    results = nil;
  }

  void reset() {
    [a_shape_obj release];
    [b_shape_obj release];
    [out_shape_obj release];
    a_shape_obj = nil;
    b_shape_obj = nil;
    out_shape_obj = nil;
    reset_views();
    entry = nullptr;
  }
};

struct AddMMCall {
  std::vector<int64_t> out_shape;
  std::vector<int64_t> a_shape;
  std::vector<int64_t> b_shape;
  DType in_dtype = DType::Undefined;
  DType a_dtype = DType::Undefined;
  DType b_dtype = DType::Undefined;
  DType out_dtype = DType::Undefined;
  double beta = 0.0;
  double alpha = 0.0;
  CachedGraph* entry = nullptr;
  MPSShape* out_shape_obj = nil;
  MPSShape* a_shape_obj = nil;
  MPSShape* b_shape_obj = nil;
  id<MTLBuffer> in_buf = nil;
  id<MTLBuffer> a_buf = nil;
  id<MTLBuffer> b_buf = nil;
  id<MTLBuffer> out_buf = nil;
  MPSGraphTensorData* in_data = nil;
  MPSGraphTensorData* a_data = nil;
  MPSGraphTensorData* b_data = nil;
  MPSGraphTensorData* out_data = nil;
  NSDictionary* feeds = nil;
  NSDictionary* results = nil;

  ~AddMMCall() { reset(); }

  void reset_views() {
    [in_buf release];
    [a_buf release];
    [b_buf release];
    [out_buf release];
    [in_data release];
    [a_data release];
    [b_data release];
    [out_data release];
    [feeds release];
    [results release];
    in_buf = nil;
    a_buf = nil;
    b_buf = nil;
    out_buf = nil;
    in_data = nil;
    a_data = nil;
    b_data = nil;
    out_data = nil;
    feeds = nil;
    results = nil;
  }

  void reset() {
    [out_shape_obj release];
    [a_shape_obj release];
    [b_shape_obj release];
    out_shape_obj = nil;
    a_shape_obj = nil;
    b_shape_obj = nil;
    reset_views();
    entry = nullptr;
  }
};

void runMatMul(const Tensor& a, const Tensor& b,
               const std::vector<int64_t>& a_shape,
               const std::vector<int64_t>& b_shape,
               const std::vector<int64_t>& out_data_shape, Tensor& output) {
  thread_local MatMulCall memo;

  @autoreleasepool {
    MPSShape* aShape;
    MPSShape* bShape;
    MPSShape* outShape;
    CachedGraph* entry;
    if (memo.entry != nullptr && memo.a_shape == a_shape &&
        memo.b_shape == b_shape && memo.out_shape == out_data_shape &&
        memo.a_dtype == a.dtype() && memo.b_dtype == b.dtype() &&
        memo.out_dtype == output.dtype()) {
      aShape = memo.a_shape_obj;
      bShape = memo.b_shape_obj;
      outShape = memo.out_shape_obj;
      entry = memo.entry;
    } else {
      const std::string key =
          "matmul|" + shapeKey(a_shape) + "|" + shapeKey(b_shape) + "|" +
          shapeKey(out_data_shape) + "|" + dtypeKey(a.dtype()) + "|" +
          dtypeKey(b.dtype()) + "|" + dtypeKey(output.dtype());
      memo.reset();
      aShape = getMPSShape(a_shape);
      bShape = getMPSShape(b_shape);
      outShape = getMPSShape(out_data_shape);
      const MPSDataType a_dt = getMPSDataType(a.dtype());
      const MPSDataType b_dt = getMPSDataType(b.dtype());
      const MPSDataType out_dt = getMPSDataType(output.dtype());

      entry = findCachedGraph(key);
      if (entry == nullptr) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* at = [graph placeholderWithShape:aShape
                                              dataType:a_dt
                                                   name:@"a"];
        MPSGraphTensor* bt = [graph placeholderWithShape:bShape
                                              dataType:b_dt
                                                   name:@"b"];
        MPSGraphTensor* product =
            [graph matrixMultiplicationWithPrimaryTensor:at
                                         secondaryTensor:bt
                                                    name:nil];
        MPSGraphTensor* result = ([product dataType] == out_dt)
            ? product
            : [graph castTensor:product toType:out_dt name:@"cast_out"];
        entry = new CachedGraph{graph, [at retain], [bt retain], nil,
                                [result retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }
      memo.a_shape = a_shape;
      memo.b_shape = b_shape;
      memo.out_shape = out_data_shape;
      memo.a_dtype = a.dtype();
      memo.b_dtype = b.dtype();
      memo.out_dtype = output.dtype();
      memo.entry = entry;
      memo.a_shape_obj = [aShape retain];
      memo.b_shape_obj = [bShape retain];
      memo.out_shape_obj = [outShape retain];
    }

    id<MTLBuffer> aBuf = mtlBufferOf(a);
    id<MTLBuffer> bBuf = mtlBufferOf(b);
    id<MTLBuffer> outBuf = mtlBufferOf(output);
    if (memo.feeds != nil && memo.a_buf == aBuf && memo.b_buf == bBuf &&
        memo.out_buf == outBuf) {
      getCurrentMPSStream()->executeMPSGraph(entry->graph, memo.feeds,
                                            memo.results,
                                            SyncType::COMMIT_ADAPTIVE);
      return;
    }

    const MPSDataType a_dt = getMPSDataType(a.dtype());
    const MPSDataType b_dt = getMPSDataType(b.dtype());
    const MPSDataType out_dt = getMPSDataType(output.dtype());
    MPSGraphTensorData* aData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:aBuf
                                                shape:aShape
                                             dataType:a_dt] autorelease];
    MPSGraphTensorData* bData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:bBuf
                                                shape:bShape
                                             dataType:b_dt] autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:outBuf
                                                shape:outShape
                                             dataType:out_dt] autorelease];
    NSDictionary* feeds = @{entry->input0 : aData, entry->input1 : bData};
    NSDictionary* results = @{entry->result : outData};
    memo.reset_views();
    memo.a_buf = [aBuf retain];
    memo.b_buf = [bBuf retain];
    memo.out_buf = [outBuf retain];
    memo.a_data = [aData retain];
    memo.b_data = [bData retain];
    memo.out_data = [outData retain];
    memo.feeds = [feeds retain];
    memo.results = [results retain];
    getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                          SyncType::COMMIT_ADAPTIVE);
  }
}

void check_matmul_dtypes(const Tensor& a, const Tensor& b) {
  if (a.dtype() != b.dtype()) {
    TP_THROW(RuntimeError,
             "matmul: expected both inputs to have the same dtype");
  }
}

bool is_mps_gpu_complex_dtype(DType dt) {
  return dt == DType::ComplexFloat || dt == DType::ComplexHalf;
}

// Zero-copy split of a ComplexFloat / ComplexHalf MPS tensor into real and
// imaginary component views (resolving any lazy conjugate bit on the fly).
std::pair<Tensor, Tensor> complex_split_re_im(const Tensor& z) {
  const auto sizes = static_cast<std::vector<int64_t>>(z.shape());
  std::vector<int64_t> strides = z.strides();
  for (auto& s : strides) {
    s *= 2;
  }
  const size_t off = z.unsafeGetTensorImpl()->storage_offset() * 2;
  const DType rdt = toRealValueType(z.dtype());
  Tensor re(z.unsafeGetTensorImpl()->storage(), sizes, strides, rdt, off);
  Tensor im(z.unsafeGetTensorImpl()->storage(), sizes, strides, rdt, off + 1);
  if (z.is_conj()) {
    im = im.neg();
  }
  return {re, im};
}

// Packs contiguous real and imaginary components into an interleaved complex
// MPS tensor on GPU without host synchronization.
Tensor complex_pack_re_im(const Tensor& re, const Tensor& im, DType cdt) {
  const auto out_shape = static_cast<std::vector<int64_t>>(re.shape());
  if (re.numel() == 0) {
    return Tensor(out_shape, cdt, re.device());
  }
  Tensor stacked =
      materializeForGraph(tensorplay::tpx::ops::stack({re, im}, -1));
  const auto out_strides =
      SizesAndStrides::compute_contiguous_strides(out_shape);
  return Tensor(stacked.unsafeGetTensorImpl()->storage(), out_shape,
                out_strides, cdt, 0);
}

std::vector<int64_t> broadcast_batch_dims(
    const std::vector<int64_t>& a_batch,
    const std::vector<int64_t>& b_batch) {
  const size_t nd = std::max(a_batch.size(), b_batch.size());
  std::vector<int64_t> out(nd, 1);
  for (size_t i = 0; i < nd; ++i) {
    const int64_t da =
        (i < nd - a_batch.size()) ? 1 : a_batch[i - (nd - a_batch.size())];
    const int64_t db =
        (i < nd - b_batch.size()) ? 1 : b_batch[i - (nd - b_batch.size())];
    if (da == db) {
      out[i] = da;
    } else if (da == 1) {
      out[i] = db;
    } else if (db == 1) {
      out[i] = da;
    } else {
      TP_THROW(RuntimeError,
               "matmul: batch dimensions are not broadcastable (", da,
               " vs ", db, ")");
    }
  }
  return out;
}

} // namespace

Tensor mm_kernel(const Tensor& self, const Tensor& mat2) {
  if (!self.device().is_mps() || !mat2.device().is_mps()) {
    TP_THROW(RuntimeError, "mm(): tensors must be on the MPS device");
  }
  if (self.dim() != 2 || mat2.dim() != 2) {
    TP_THROW(RuntimeError, "mm(): expected 2-D matrices");
  }
  if (self.size(1) != mat2.size(0)) {
    TP_THROW(RuntimeError,
             "mm(): mat1 and mat2 shapes cannot be multiplied (",
             self.size(0), "x", self.size(1), " and ", mat2.size(0), "x",
             mat2.size(1), ")");
  }
  check_matmul_dtypes(self, mat2);
  const std::vector<int64_t> out_shape = {self.size(0), mat2.size(1)};
  Tensor output = Tensor(out_shape, self.dtype(), self.device());
  if (output.numel() == 0) {
    return output;
  }
  if (self.size(1) == 0) {
    fill_kernel(output, 0);
    return output;
  }
  if (is_mps_gpu_complex_dtype(self.dtype())) {
    const auto a_ri = complex_split_re_im(self);
    const auto b_ri = complex_split_re_im(mat2);
    Tensor re = mm_kernel(a_ri.first, b_ri.first)
                    .sub(mm_kernel(a_ri.second, b_ri.second));
    Tensor im = mm_kernel(a_ri.first, b_ri.second)
                    .add(mm_kernel(a_ri.second, b_ri.first));
    return complex_pack_re_im(re, im, self.dtype());
  }
  if (try_mpp_gemm_2d(self, mat2, output)) {
    return output;
  }
  Tensor a = materializeForGraph(self);
  Tensor b = materializeForGraph(mat2);
  runMatMul(a, b, static_cast<std::vector<int64_t>>(a.shape()),
            static_cast<std::vector<int64_t>>(b.shape()),
            static_cast<std::vector<int64_t>>(output.shape()), output);
  return output;
}

Tensor bmm_kernel(const Tensor& self, const Tensor& batch2) {
  if (!self.device().is_mps() || !batch2.device().is_mps()) {
    TP_THROW(RuntimeError, "bmm(): tensors must be on the MPS device");
  }
  if (self.dim() != 3 || batch2.dim() != 3) {
    TP_THROW(RuntimeError, "bmm(): expected 3-D tensors");
  }
  if (self.size(0) != batch2.size(0)) {
    TP_THROW(RuntimeError, "bmm(): batch dimensions must match");
  }
  if (self.size(2) != batch2.size(1)) {
    TP_THROW(RuntimeError, "bmm(): mat1 and mat2 shapes cannot be multiplied");
  }
  check_matmul_dtypes(self, batch2);
  const std::vector<int64_t> out_shape = {self.size(0), self.size(1),
                                           batch2.size(2)};
  Tensor output = Tensor(out_shape, self.dtype(), self.device());
  if (output.numel() == 0) {
    return output;
  }
  if (self.size(2) == 0) {
    fill_kernel(output, 0);
    return output;
  }
  if (is_mps_gpu_complex_dtype(self.dtype())) {
    const auto a_ri = complex_split_re_im(self);
    const auto b_ri = complex_split_re_im(batch2);
    Tensor re = bmm_kernel(a_ri.first, b_ri.first)
                    .sub(bmm_kernel(a_ri.second, b_ri.second));
    Tensor im = bmm_kernel(a_ri.first, b_ri.second)
                    .add(bmm_kernel(a_ri.second, b_ri.first));
    return complex_pack_re_im(re, im, self.dtype());
  }
  if (try_mpp_gemm_3d(self, batch2, output)) {
    return output;
  }
  Tensor a = materializeForGraph(self);
  Tensor b = materializeForGraph(batch2);
  runMatMul(a, b, static_cast<std::vector<int64_t>>(a.shape()),
            static_cast<std::vector<int64_t>>(b.shape()),
            static_cast<std::vector<int64_t>>(output.shape()), output);
  return output;
}

Tensor dot_kernel(const Tensor& self_in, const Tensor& other_in) {
  if (!self_in.device().is_mps() || !other_in.device().is_mps()) {
    TP_THROW(RuntimeError, "dot(): tensors must be on the MPS device");
  }
  if (self_in.dim() != 1 || other_in.dim() != 1) {
    TP_THROW(RuntimeError, "dot(): 1D tensors expected");
  }
  if (self_in.numel() != other_in.numel()) {
    TP_THROW(RuntimeError, "dot(): inconsistent tensor size");
  }
  check_matmul_dtypes(self_in, other_in);
  Tensor output = Tensor({}, self_in.dtype(), self_in.device());
  if (self_in.numel() == 0) {
    fill_kernel(output, 0);
    return output;
  }
  if (is_mps_gpu_complex_dtype(self_in.dtype())) {
    const auto a_ri = complex_split_re_im(self_in);
    const auto b_ri = complex_split_re_im(other_in);
    Tensor re = dot_kernel(a_ri.first, b_ri.first)
                    .sub(dot_kernel(a_ri.second, b_ri.second));
    Tensor im = dot_kernel(a_ri.first, b_ri.second)
                    .add(dot_kernel(a_ri.second, b_ri.first));
    return complex_pack_re_im(re, im, self_in.dtype());
  }
  Tensor a = materializeForGraph(self_in);
  Tensor b = materializeForGraph(other_in);
  const int64_t k = a.numel();
  if (dispatch_mpp_gemm_raw(a.dtype(), mtlBufferOf(a), 0, false,
                            static_cast<uint32_t>(k), 0,
                            mtlBufferOf(b), 0, false, 1, 0,
                            mtlBufferOf(output), 0, 1, 0, 1, k, 1, 1)) {
    return output;
  }
  // LRU-cached MPSGraph mul + reductionSum fallback (supports Int64/Int32
  // safely, where MPSGraph matrixMultiplication aborts on integral dtypes).
  const std::vector<int64_t> shape = {k};
  const std::string key = graphKey("dot", {shapeKey(shape), dtypeKey(a.dtype())});
  @autoreleasepool {
    MPSShape* mpsShape = getMPSShape(shape);
    const MPSDataType dt = getMPSDataType(a.dtype());
    CachedGraph* entry = findCachedGraph(key);
    if (!entry) {
      MPSGraph* graph = [[MPSGraph alloc] init];
      MPSGraphTensor* at =
          [graph placeholderWithShape:mpsShape dataType:dt name:@"a"];
      MPSGraphTensor* bt =
          [graph placeholderWithShape:mpsShape dataType:dt name:@"b"];
      MPSGraphTensor* prod = [graph multiplicationWithPrimaryTensor:at
                                                   secondaryTensor:bt
                                                              name:nil];
      MPSGraphTensor* sum =
          [graph reductionSumWithTensor:prod axes:nil name:nil];
      entry = new CachedGraph{graph, [at retain], [bt retain], nil,
                              [sum retain]};
      storeCachedGraph(key, entry);
      entry = findCachedGraph(key);
    }
    MPSGraphTensorData* aData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(a)
                                                shape:mpsShape
                                             dataType:dt] autorelease];
    MPSGraphTensorData* bData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(b)
                                                shape:mpsShape
                                             dataType:dt] autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(output)
                                                shape:@[ @1 ]
                                             dataType:dt] autorelease];
    NSDictionary* feeds = @{entry->input0 : aData, entry->input1 : bData};
    NSDictionary* results = @{entry->result : outData};
    getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                           SyncType::COMMIT_ADAPTIVE);
  }
  return output;
}

Tensor mv_kernel(const Tensor& self, const Tensor& vec) {
  if (!self.device().is_mps() || !vec.device().is_mps()) {
    TP_THROW(RuntimeError, "mv(): tensors must be on the MPS device");
  }
  if (self.dim() != 2 || vec.dim() != 1) {
    TP_THROW(RuntimeError, "mv(): expected matrix (2-D) * vector (1-D)");
  }
  if (self.size(1) != vec.size(0)) {
    TP_THROW(RuntimeError, "mv(): shapes cannot be multiplied");
  }
  check_matmul_dtypes(self, vec);
  const std::vector<int64_t> out_shape = {self.size(0)};
  Tensor output = Tensor(out_shape, self.dtype(), self.device());
  if (output.numel() == 0) {
    return output;
  }
  if (self.size(1) == 0) {
    fill_kernel(output, 0);
    return output;
  }
  if (is_mps_gpu_complex_dtype(self.dtype())) {
    const auto a_ri = complex_split_re_im(self);
    const auto v_ri = complex_split_re_im(vec);
    Tensor re = mv_kernel(a_ri.first, v_ri.first)
                    .sub(mv_kernel(a_ri.second, v_ri.second));
    Tensor im = mv_kernel(a_ri.first, v_ri.second)
                    .add(mv_kernel(a_ri.second, v_ri.first));
    return complex_pack_re_im(re, im, self.dtype());
  }
  Tensor vec_c = materializeForGraph(vec);
  if (is_mpp_gemm_dtype(self.dtype())) {
    // View A[M, K] @ x[K] as x[1, K] @ A^T so row-major A hits gemv_nt
    // directly with 128-bit coalesced reads along K (zero matrix copy).
    MatrixView2D va = prepare_matrix_2d(self);
    id<MTLBuffer> x_buf = mtlBufferOf(vec_c);
    id<MTLBuffer> y_buf = mtlBufferOf(output);
    const int64_t out_m = self.size(0);
    const int64_t k = self.size(1);
    if (dispatch_gemv_raw(self.dtype(), x_buf, 0, static_cast<uint32_t>(k), 0,
                          va.buffer, va.byte_offset, !va.transposed, va.ld, 0,
                          nil, 0, false, 0, 0, 1.0f, 0.0f,
                          y_buf, 0, static_cast<uint32_t>(out_m), 0,
                          1, k, out_m, 1)) {
      return output;
    }
  }
  Tensor vec2d = vec_c.reshape({vec.size(0), 1});
  Tensor out2d = output.reshape({self.size(0), 1});
  if (try_mpp_gemm_2d(self, vec2d, out2d)) {
    return output;
  }
  Tensor a = materializeForGraph(self);
  runMatMul(a, vec2d, {self.size(0), self.size(1)}, {vec.size(0), 1},
            {self.size(0), 1}, output);
  return output;
}

Tensor matmul_kernel(const Tensor& self, const Tensor& other) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, "matmul(): tensors must be on the MPS device");
  }
  if (self.dim() == 0 || other.dim() == 0) {
    TP_THROW(RuntimeError,
             "matmul(): both arguments must be at least 1-dimensional");
  }
  check_matmul_dtypes(self, other);

  const int64_t d1 = self.dim();
  const int64_t d2 = other.dim();

  if (d1 == 1 && d2 == 1) {
    return dot_kernel(self, other);
  }
  if (d1 == 2 && d2 == 2) {
    return mm_kernel(self, other);
  }
  if (d1 == 2 && d2 == 1) {
    return mv_kernel(self, other);
  }
  if (d1 == 1 && d2 == 2) {
    if (self.size(0) != other.size(0)) {
      TP_THROW(RuntimeError, "matmul(): shapes cannot be multiplied");
    }
    const std::vector<int64_t> out_shape = {other.size(1)};
    Tensor output = Tensor(out_shape, self.dtype(), self.device());
    if (output.numel() == 0) {
      return output;
    }
    if (self.size(0) == 0) {
      fill_kernel(output, 0);
      return output;
    }
    if (is_mps_gpu_complex_dtype(self.dtype())) {
      Tensor a2d_c = materializeForGraph(self).reshape({1, self.size(0)});
      return mm_kernel(a2d_c, other).reshape(out_shape);
    }
    Tensor a2d = materializeForGraph(self).reshape({1, self.size(0)});
    Tensor out2d = output.reshape({1, other.size(1)});
    if (try_mpp_gemm_2d(a2d, other, out2d)) {
      return output;
    }
    Tensor b = materializeForGraph(other);
    runMatMul(a2d, b, {1, self.size(0)},
              static_cast<std::vector<int64_t>>(b.shape()),
              {1, other.size(1)}, output);
    return output;
  }

  // Fast path: ND (N >= 3) @ 2D (standard linear projection x @ W.T).
  // Flattens leading batch dims directly into M with zero weight expansion.
  if (d1 >= 3 && d2 == 2) {
    const int64_t k = self.size(d1 - 1);
    if (k != other.size(0)) {
      TP_THROW(RuntimeError, "matmul(): shapes cannot be multiplied (", k,
               " vs ", other.size(0), ")");
    }
    const int64_t n = other.size(1);
    const auto self_sizes = self.sizes();
    std::vector<int64_t> out_shape(self_sizes.begin(), self_sizes.end());
    out_shape.back() = n;
    int64_t flat_m = 1;
    for (int64_t i = 0; i < d1 - 1; ++i) {
      flat_m *= self.size(i);
    }
    Tensor self_2d =
        (self.is_contiguous() ? self : materializeForGraph(self))
            .reshape({flat_m, k});
    Tensor out_2d = mm_kernel(self_2d, other);
    return out_2d.reshape(out_shape);
  }

  // Fast path: ND (N >= 3) @ 1D.
  if (d1 >= 3 && d2 == 1) {
    const int64_t k = self.size(d1 - 1);
    if (k != other.size(0)) {
      TP_THROW(RuntimeError, "matmul(): shapes cannot be multiplied");
    }
    const auto self_sizes = self.sizes();
    std::vector<int64_t> out_shape(self_sizes.begin(), self_sizes.end() - 1);
    int64_t flat_m = 1;
    for (int64_t i = 0; i < d1 - 1; ++i) {
      flat_m *= self.size(i);
    }
    Tensor self_2d = materializeForGraph(self).reshape({flat_m, k});
    Tensor out_1d = mv_kernel(self_2d, other);
    return out_1d.reshape(out_shape);
  }

  // Fast path: 3D @ 3D with matching batch size.
  if (d1 == 3 && d2 == 3 && self.size(0) == other.size(0)) {
    return bmm_kernel(self, other);
  }

  // General N-D x M-D batched matmul (including 4D+ attention/transformers
  // and broadcast batch dimensions, plus 1D x ND).
  const bool squeeze_left = (d1 == 1);
  const bool squeeze_right = (d2 == 1);
  Tensor a = squeeze_left ? self.reshape({1, self.size(0)}) : self;
  Tensor b = squeeze_right ? other.reshape({other.size(0), 1}) : other;

  const int64_t m = a.size(a.dim() - 2);
  const int64_t k = a.size(a.dim() - 1);
  const int64_t n = b.size(b.dim() - 1);
  if (b.size(b.dim() - 2) != k) {
    TP_THROW(RuntimeError, "matmul(): shapes cannot be multiplied (", k,
             " vs ", b.size(b.dim() - 2), ")");
  }

  const auto a_sizes = a.sizes();
  const auto b_sizes = b.sizes();
  std::vector<int64_t> a_batch(a_sizes.begin(), a_sizes.end() - 2);
  std::vector<int64_t> b_batch(b_sizes.begin(), b_sizes.end() - 2);
  std::vector<int64_t> out_batch = broadcast_batch_dims(a_batch, b_batch);

  int64_t total_batch = 1;
  for (int64_t d : out_batch) {
    total_batch *= d;
  }

  std::vector<int64_t> out_shape = out_batch;
  if (!squeeze_left) out_shape.push_back(m);
  if (!squeeze_right) out_shape.push_back(n);

  if (total_batch == 0 || m == 0 || n == 0) {
    return Tensor(out_shape, self.dtype(), self.device());
  }
  if (k == 0) {
    Tensor zero_out = Tensor(out_shape, self.dtype(), self.device());
    fill_kernel(zero_out, 0);
    return zero_out;
  }

  // Zero-copy fast path for 4D+ batched matmul (e.g. multi-head attention
  // Q @ K^T and backward dQ/dK/dV) when batch dims are contiguous relative to
  // the inner matrix (or broadcast from size 1) and inner dims are row- or
  // column-major without materializing a transposed copy.
  if (is_mpp_gemm_dtype(self.dtype()) && (has_mpp() || m <= 8)) {
    auto try_view_nd = [&](const Tensor& t,
                           const std::vector<int64_t>& t_batch,
                           int64_t r, int64_t c,
                           MatrixView3D& out_v) -> bool {
      void* raw_buf = getMTLBufferFromPointer(t.impl()->storage().data());
      if (!raw_buf) return false;
      const int64_t nd = t.dim();
      const int64_t sr = t.stride(nd - 2);
      const int64_t sc = t.stride(nd - 1);
      bool transposed = false;
      uint32_t ld = 0;
      if ((r == 1 && sc == 1 && c <= std::numeric_limits<int32_t>::max()) ||
          (c == 1 && sr == 1 && r <= std::numeric_limits<int32_t>::max()) ||
          (sc == 1 && sr >= c && sr <= std::numeric_limits<int32_t>::max())) {
        transposed = false;
        ld = static_cast<uint32_t>(r == 1 ? c : (c == 1 ? 1 : sr));
      } else if (sr == 1 && sc >= r && sc <= std::numeric_limits<int32_t>::max()) {
        transposed = true;
        ld = static_cast<uint32_t>(sc);
      } else {
        return false;
      }

      uint64_t bstride = 0;
      if (t_batch.empty()) {
        bstride = 0;
      } else {
        int64_t t_total_batch = 1;
        for (int64_t d : t_batch) t_total_batch *= d;
        if (t_total_batch == 1) {
          bstride = 0;
        } else {
          if (t_batch != out_batch) return false;
          // Verify leading batch dims form a single contiguous stride progression.
          int64_t expected = -1;
          for (int64_t i = static_cast<int64_t>(t_batch.size()) - 1; i >= 0; --i) {
            if (t_batch[i] == 1) continue;
            const int64_t st = t.stride(i);
            if (st < 0) return false;
            if (expected < 0) {
              bstride = static_cast<uint64_t>(st);
              expected = st * t_batch[i];
            } else if (st == expected) {
              expected *= t_batch[i];
            } else {
              return false;
            }
          }
        }
      }
      out_v.backing = t;
      out_v.buffer = (__bridge id<MTLBuffer>)raw_buf;
      out_v.byte_offset =
          static_cast<NSUInteger>(t.storage_offset()) * static_cast<size_t>(t.itemsize());
      out_v.transposed = transposed;
      out_v.ld = ld;
      out_v.batch_stride = bstride;
      return true;
    };

    MatrixView3D va_nd, vb_nd;
    if (try_view_nd(a, a_batch, m, k, va_nd) &&
        try_view_nd(b, b_batch, k, n, vb_nd)) {
      Tensor output = Tensor(out_shape, self.dtype(), self.device());
      if (dispatch_mpp_gemm_raw(
              self.dtype(), va_nd.buffer, va_nd.byte_offset, va_nd.transposed,
              va_nd.ld, va_nd.batch_stride, vb_nd.buffer, vb_nd.byte_offset,
              vb_nd.transposed, vb_nd.ld, vb_nd.batch_stride,
              mtlBufferOf(output), 0, static_cast<uint32_t>(n),
              static_cast<uint64_t>(m) * static_cast<uint64_t>(n),
              m, k, n, total_batch)) {
        return output;
      }
    }
  }

  std::vector<int64_t> a_exp_shape = out_batch;
  a_exp_shape.push_back(m);
  a_exp_shape.push_back(k);
  std::vector<int64_t> b_exp_shape = out_batch;
  b_exp_shape.push_back(k);
  b_exp_shape.push_back(n);

  // Preserve zero-copy transposed 2D inner views when batch shapes already match.
  auto flatten_to_3d = [&](const Tensor& t,
                           const std::vector<int64_t>& target_shape,
                           int64_t r, int64_t c) -> Tensor {
    const auto t_sizes = t.sizes();
    const bool same_shape =
        (t_sizes.size() == target_shape.size()) &&
        std::equal(t_sizes.begin(), t_sizes.end(), target_shape.begin());
    if (same_shape) {
      // Check if all batch dims are contiguous relative to the inner matrix so
      // we can view directly as [total_batch, r, c] without copying.
      Tensor c_t = t;
      try {
        return c_t.reshape({total_batch, r, c});
      } catch (...) {
        return materializeForGraph(t).reshape({total_batch, r, c});
      }
    }
    return materializeForGraph(t.expand(target_shape))
        .reshape({total_batch, r, c});
  };

  Tensor a3d = flatten_to_3d(a, a_exp_shape, m, k);
  Tensor b3d = flatten_to_3d(b, b_exp_shape, k, n);
  Tensor out3d = bmm_kernel(a3d, b3d);
  return out3d.reshape(out_shape);
}

Tensor addmm_kernel(const Tensor& input, const Tensor& mat1,
                    const Tensor& mat2, const Scalar& beta,
                    const Scalar& alpha) {
  if (!input.device().is_mps() || !mat1.device().is_mps() ||
      !mat2.device().is_mps()) {
    TP_THROW(RuntimeError, "addmm(): tensors must be on the MPS device");
  }
  check_matmul_dtypes(mat1, mat2);
  if (mat1.dim() != 2 || mat2.dim() != 2) {
    TP_THROW(RuntimeError, "addmm(): expected both matrices to be 2-D");
  }
  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  const int64_t n = mat2.size(1);
  if (mat2.size(0) != k) {
    TP_THROW(RuntimeError, "addmm(): shapes cannot be multiplied");
  }
  const std::vector<int64_t> out_shape = {m, n};
  const DType prod_dtype = mat1.dtype();
  const DType out_dtype = promoteTypes(input.dtype(), prod_dtype);

  Tensor output = Tensor(out_shape, out_dtype, input.device());
  if (output.numel() == 0) {
    return output;
  }

  if (is_mps_gpu_complex_dtype(out_dtype)) {
    Tensor prod;
    if (k == 0) {
      prod = Tensor(out_shape, out_dtype, input.device());
      fill_kernel(prod, 0);
    } else {
      prod = mm_kernel(
          mat1.dtype() == out_dtype ? mat1 : mat1.to(out_dtype),
          mat2.dtype() == out_dtype ? mat2 : mat2.to(out_dtype));
    }
    const auto p_ri = complex_split_re_im(prod);
    const complex<double> a_c = alpha.isComplex()
        ? alpha.to<complex<double>>()
        : complex<double>(alpha.toDouble(), 0.0);
    const complex<double> b_c = beta.isComplex()
        ? beta.to<complex<double>>()
        : complex<double>(beta.toDouble(), 0.0);
    Tensor out_re = p_ri.first.mul(Scalar(a_c.real()));
    Tensor out_im = p_ri.second.mul(Scalar(a_c.real()));
    if (a_c.imag() != 0.0) {
      out_re = out_re.sub(p_ri.second.mul(Scalar(a_c.imag())));
      out_im = out_im.add(p_ri.first.mul(Scalar(a_c.imag())));
    }
    if (b_c.real() != 0.0 || b_c.imag() != 0.0) {
      Tensor inp_e = (input.dtype() == out_dtype ? input : input.to(out_dtype))
                         .expand(out_shape);
      const auto i_ri = complex_split_re_im(inp_e);
      if (b_c.real() != 0.0) {
        out_re = out_re.add(i_ri.first.mul(Scalar(b_c.real())));
        out_im = out_im.add(i_ri.second.mul(Scalar(b_c.real())));
      }
      if (b_c.imag() != 0.0) {
        out_re = out_re.sub(i_ri.second.mul(Scalar(b_c.imag())));
        out_im = out_im.add(i_ri.first.mul(Scalar(b_c.imag())));
      }
    }
    return complex_pack_re_im(out_re, out_im, out_dtype);
  }

  const double beta_v = beta.toDouble();
  const double alpha_v = alpha.toDouble();

  if (k == 0) {
    if (beta_v == 0.0) {
      fill_kernel(output, 0);
      return output;
    }
    Tensor base = input;
    if (base.dtype() != out_dtype) base = base.to(out_dtype);
    base = base.expand(out_shape);
    return (beta_v == 1.0) ? materializeForGraph(base) : base.mul(beta);
  }

  // Fused single-pass Metal 4 MPP addmm (zero bias expansion, zero temp buffer).
  if (try_mpp_addmm(input, mat1, mat2, output, static_cast<float>(beta_v),
                    static_cast<float>(alpha_v))) {
    return output;
  }

  const std::vector<int64_t> a_shape = {m, k};
  const std::vector<int64_t> b_shape = {k, n};

  Tensor mat1_c = materializeForGraph(mat1);
  Tensor mat2_c = materializeForGraph(mat2);
  Tensor input_c = materializeForGraph(input);
  const std::vector<int64_t> input_shape =
      static_cast<std::vector<int64_t>>(input_c.shape());
  if (input_shape != out_shape) {
    if (input_c.numel() == 1) {
      input_c = input_c.reshape(std::vector<int64_t>{1, 1});
    }
    input_c = materializeForGraph(input_c.expand(out_shape));
  }

  thread_local AddMMCall memo;

  @autoreleasepool {
    MPSShape* outMPSShape;
    MPSShape* aMPSShape;
    MPSShape* bMPSShape;
    CachedGraph* entry;
    if (memo.entry != nullptr && memo.out_shape == out_shape &&
        memo.a_shape == a_shape && memo.b_shape == b_shape &&
        memo.in_dtype == input_c.dtype() &&
        memo.a_dtype == mat1_c.dtype() && memo.b_dtype == mat2_c.dtype() &&
        memo.out_dtype == out_dtype && memo.beta == beta_v &&
        memo.alpha == alpha_v) {
      outMPSShape = memo.out_shape_obj;
      aMPSShape = memo.a_shape_obj;
      bMPSShape = memo.b_shape_obj;
      entry = memo.entry;
    } else {
      const std::string key =
          "addmm|" + shapeKey(out_shape) + "|" + shapeKey(a_shape) + "|" +
          shapeKey(b_shape) + "|" + dtypeKey(input_c.dtype()) + "|" +
          dtypeKey(prod_dtype) + "|" + dtypeKey(out_dtype) + "|" +
          scalarKey(beta) + "|" + scalarKey(alpha);
      memo.reset();
      outMPSShape = getMPSShape(out_shape);
      aMPSShape = getMPSShape(a_shape);
      bMPSShape = getMPSShape(b_shape);
      const MPSDataType in_dt = getMPSDataType(input_c.dtype());
      const MPSDataType a_dt = getMPSDataType(mat1_c.dtype());
      const MPSDataType b_dt = getMPSDataType(mat2_c.dtype());
      const MPSDataType out_dt = getMPSDataType(out_dtype);

      entry = findCachedGraph(key);
      if (entry == nullptr) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* inp = [graph placeholderWithShape:outMPSShape
                                                 dataType:in_dt
                                                      name:@"input"];
        MPSGraphTensor* at = [graph placeholderWithShape:aMPSShape
                                                dataType:a_dt
                                                     name:@"a"];
        MPSGraphTensor* bt = [graph placeholderWithShape:bMPSShape
                                                dataType:b_dt
                                                     name:@"b"];
        MPSGraphTensor* product =
            [graph matrixMultiplicationWithPrimaryTensor:at
                                         secondaryTensor:bt
                                                    name:@"product"];
        MPSGraphTensor* scaled_input =
            ([inp dataType] == out_dt) ? inp
                                       : [graph castTensor:inp
                                                    toType:out_dt
                                                      name:@"cast_input"];
        MPSGraphTensor* scaled_prod =
            ([product dataType] == out_dt)
            ? product
            : [graph castTensor:product toType:out_dt name:@"cast_product"];
        if (beta_v != 1.0) {
          MPSGraphTensor* betaConst = [graph constantWithScalar:beta_v
                                                       dataType:out_dt];
          scaled_input = [graph multiplicationWithPrimaryTensor:scaled_input
                                                secondaryTensor:betaConst
                                                           name:@"scale_beta"];
        }
        if (alpha_v != 1.0) {
          MPSGraphTensor* alphaConst =
              [graph constantWithScalar:alpha_v dataType:out_dt];
          scaled_prod = [graph multiplicationWithPrimaryTensor:scaled_prod
                                               secondaryTensor:alphaConst
                                                          name:@"scale_alpha"];
        }
        MPSGraphTensor* result =
            [graph additionWithPrimaryTensor:scaled_input
                             secondaryTensor:scaled_prod
                                        name:@"sum"];
        entry = new CachedGraph{graph, [inp retain], [at retain], [bt retain],
                                [result retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }
      memo.out_shape = out_shape;
      memo.a_shape = a_shape;
      memo.b_shape = b_shape;
      memo.in_dtype = input_c.dtype();
      memo.a_dtype = mat1_c.dtype();
      memo.b_dtype = mat2_c.dtype();
      memo.out_dtype = out_dtype;
      memo.beta = beta_v;
      memo.alpha = alpha_v;
      memo.entry = entry;
      memo.out_shape_obj = [outMPSShape retain];
      memo.a_shape_obj = [aMPSShape retain];
      memo.b_shape_obj = [bMPSShape retain];
    }

    id<MTLBuffer> inBuf = mtlBufferOf(input_c);
    id<MTLBuffer> aBuf = mtlBufferOf(mat1_c);
    id<MTLBuffer> bBuf = mtlBufferOf(mat2_c);
    id<MTLBuffer> outBuf = mtlBufferOf(output);
    if (memo.feeds != nil && memo.in_buf == inBuf && memo.a_buf == aBuf &&
        memo.b_buf == bBuf && memo.out_buf == outBuf) {
      getCurrentMPSStream()->executeMPSGraph(entry->graph, memo.feeds,
                                            memo.results,
                                            SyncType::COMMIT_ADAPTIVE);
      return output;
    }

    const MPSDataType in_dt = getMPSDataType(input_c.dtype());
    const MPSDataType a_dt = getMPSDataType(mat1_c.dtype());
    const MPSDataType b_dt = getMPSDataType(mat2_c.dtype());
    const MPSDataType out_dt = getMPSDataType(out_dtype);
    MPSGraphTensorData* inData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:inBuf
                                                shape:outMPSShape
                                             dataType:in_dt] autorelease];
    MPSGraphTensorData* aData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:aBuf
                                                shape:aMPSShape
                                             dataType:a_dt] autorelease];
    MPSGraphTensorData* bData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:bBuf
                                                shape:bMPSShape
                                             dataType:b_dt] autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:outBuf
                                                shape:outMPSShape
                                             dataType:out_dt] autorelease];
    NSDictionary* feeds =
        @{entry->input0 : inData, entry->input1 : aData,
          entry->input2 : bData};
    NSDictionary* results = @{entry->result : outData};
    memo.reset_views();
    memo.in_buf = [inBuf retain];
    memo.a_buf = [aBuf retain];
    memo.b_buf = [bBuf retain];
    memo.out_buf = [outBuf retain];
    memo.in_data = [inData retain];
    memo.a_data = [aData retain];
    memo.b_data = [bData retain];
    memo.out_data = [outData retain];
    memo.feeds = [feeds retain];
    memo.results = [results retain];
    getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                          SyncType::COMMIT_ADAPTIVE);
  }
  return output;
}

Tensor mm_plus_mm_kernel(const Tensor& mat1, const Tensor& mat2,
                         const Tensor& mat3, const Tensor& mat4) {
  if (!mat1.device().is_mps() || !mat2.device().is_mps() ||
      !mat3.device().is_mps() || !mat4.device().is_mps()) {
    TP_THROW(RuntimeError, "_mm_plus_mm(): tensors must be on the MPS device");
  }
  if (mat1.dim() != 2 || mat2.dim() != 2 || mat3.dim() != 2 ||
      mat4.dim() != 2) {
    TP_THROW(RuntimeError, "_mm_plus_mm(): expected 2-D matrices");
  }
  if (mat1.size(1) != mat2.size(0) || mat3.size(1) != mat4.size(0) ||
      mat1.size(0) != mat3.size(0) || mat2.size(1) != mat4.size(1)) {
    TP_THROW(RuntimeError, "_mm_plus_mm(): incompatible matrix shapes");
  }
  check_matmul_dtypes(mat1, mat2);
  check_matmul_dtypes(mat1, mat3);
  check_matmul_dtypes(mat3, mat4);

  Tensor output = Tensor({mat1.size(0), mat2.size(1)}, mat1.dtype(),
                         mat1.device());
  if (output.numel() == 0) {
    return output;
  }
  if (try_mpp_mm_plus_mm(mat1, mat2, mat3, mat4, output)) {
    return output;
  }
  return addmm_kernel(mm_kernel(mat1, mat2), mat3, mat4, Scalar(1), Scalar(1));
}

Tensor& mm_plus_mm_out_kernel(const Tensor& mat1, const Tensor& mat2,
                              const Tensor& mat3, const Tensor& mat4,
                              Tensor& out) {
  Tensor res = mm_plus_mm_kernel(mat1, mat2, mat3, mat4);
  if (out.sizes() != res.sizes()) {
    out.resize_(static_cast<std::vector<int64_t>>(res.shape()));
  }
  out.copy_(res);
  return out;
}

// ---------------------------------------------------------------------------
// Native Metal MoE Grouped GEMM (grouped_mm & _grouped_mm)
// ---------------------------------------------------------------------------

Tensor grouped_mm_kernel(const Tensor& self, const Tensor& mat2,
                         const Tensor& offs) {
  if (!self.device().is_mps() || !mat2.device().is_mps() ||
      !offs.device().is_mps()) {
    TP_THROW(RuntimeError, "grouped_mm(): tensors must be on the MPS device");
  }
  if (self.dim() != 2 || mat2.dim() != 3) {
    TP_THROW(RuntimeError,
             "grouped_mm(): expected 2D self and 3D mat2, got ", self.dim(),
             "D and ", mat2.dim(), "D");
  }
  check_matmul_dtypes(self, mat2);
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const int64_t G = mat2.size(0);
  const int64_t N = mat2.size(2);
  if (mat2.size(1) != K) {
    TP_THROW(RuntimeError,
             "grouped_mm(): self.size(1) must match mat2.size(1): ", K,
             " vs ", mat2.size(1));
  }
  if (offs.dim() != 1 || offs.numel() != G) {
    TP_THROW(RuntimeError, "grouped_mm(): offs must be 1D of length ", G);
  }
  Tensor output = Tensor({M, N}, self.dtype(), self.device());
  if (M == 0 || N == 0 || G == 0) {
    return output;
  }
  if (K == 0) {
    fill_kernel(output, 0);
    return output;
  }

  Tensor offs_i32 = (offs.dtype() == DType::Int32)
      ? materializeForGraph(offs)
      : materializeForGraph(offs.to(DType::Int32));

  // Primary zero-D2H-sync Metal 4 grouped GEMM path with compact 2D row-tile
  // grid: grid_y = (M - 1) / bm + G, grid_z = 1 (eliminates empty TGs).
  if (has_mpp() && is_mpp_gemm_dtype(self.dtype())) {
    Tensor a_c = materializeForGraph(self);
    MatrixView3D vb = prepare_matrix_3d(mat2);
    const uint64_t core_count = cached_mps_core_count();
    const int64_t avg_m = M / std::max<int64_t>(G, 1);
    const bool use_tf32 = mps_allow_tf32(self.dtype());
    const bool try_reg_nax =
        (use_tf32 && K >= 32 && N >= 32) ||
        (!use_tf32 && self.dtype() != DType::Float32 && K >= 64 && N >= 64);

    if (try_reg_nax) {
      const uint32_t v4_mask = 4u * blas_dtype_bytes(self.dtype()) - 1u;
      const bool v4_strides_ok =
          ((K & 3) == 0) && ((N & 3) == 0) &&
          ((vb.ld & 3u) == 0u) && ((vb.batch_stride & 3u) == 0u) &&
          ((vb.byte_offset & v4_mask) == 0u);
      uint32_t rbm = 64u, rbn = 64u, rbk = 64u, rnsg = 4u;
      if (avg_m <= 24 && N >= 128) {
        rbm = 16u;
        rbn = 128u;
        rbk = 128u;
        rnsg = 4u;
      } else if (avg_m <= 48 && N >= 128) {
        rbm = 32u;
        rbn = 128u;
        rbk = 128u;
        rnsg = 4u;
      } else if (N >= 256 &&
                 (((static_cast<uint64_t>(M) + 63) / 64) *
                      ((static_cast<uint64_t>(N) + 127) / 128) >=
                  core_count * 2)) {
        rbm = 64u;
        rbn = 128u;
        rbk = (K >= 256 && (K % 256 == 0)) ? 256u : ((K >= 128) ? 128u : 64u);
        rnsg = 8u;
      } else {
        rbm = 64u;
        rbn = 64u;
        rbk = (K >= 128) ? 128u : 64u;
        rnsg = 4u;
      }
      const bool is_ak_v4 =
          v4_strides_ok && (N % rbn == 0) && (K % rbk == 0);
      const uint32_t dt_id = use_tf32 ? 4u : blas_dtype_id(self.dtype());
      const uint64_t fam =
          is_ak_v4 ? kKeyFamGrouped2D3DNaxAk : kKeyFamGrouped2D3DNax;
      const uint64_t key =
          fam | (uint64_t(dt_id) << 32) |
          (vb.transposed ? (1ULL << 24) : 0ULL) | (uint64_t(rbm) << 16) |
          (uint64_t(rbn) << 8) | uint64_t(rbk >> 4);
      MTLComputePipelineState_t rpso = get_cached_blas_pso(key, [&]() {
        const std::string dtag =
            use_tf32 ? "tf32" : scalarToMetalTypeString(self.dtype());
        return std::string(is_ak_v4 ? "grouped_mm_2d3d_nax_reg_ak_"
                                    : "grouped_mm_2d3d_nax_reg_") +
               dtag + "_" + (vb.transposed ? "nt" : "nn") + "_" +
               std::to_string(rbm) + "_" + std::to_string(rbn) + "_" +
               std::to_string(rbk);
      });
      if (rpso != nil) {
        HostGroupedMMMPPParams params{};
        params.total_m = static_cast<uint32_t>(M);
        params.k = static_cast<uint32_t>(K);
        params.n = static_cast<uint32_t>(N);
        params.num_groups = static_cast<uint32_t>(G);
        params.lda = static_cast<uint32_t>(K);
        params.ldb = vb.ld;
        params.ldc = static_cast<uint32_t>(N);
        params.b_group_stride = vb.batch_stride;

        const uint64_t grid_x = (static_cast<uint64_t>(N) + rbn - 1) / rbn;
        const uint64_t grid_y =
            (static_cast<uint64_t>(M - 1) / rbm) + static_cast<uint64_t>(G);
        id<MTLBuffer> a_buf = mtlBufferOf(a_c);
        id<MTLBuffer> offs_buf = mtlBufferOf(offs_i32);
        id<MTLBuffer> c_buf = mtlBufferOf(output);

        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:rpso];
            [encoder setBuffer:a_buf offset:0 atIndex:0];
            [encoder setBuffer:vb.buffer offset:vb.byte_offset atIndex:1];
            [encoder setBuffer:offs_buf offset:0 atIndex:2];
            [encoder setBuffer:c_buf offset:0 atIndex:3];
            [encoder setBytes:&params length:sizeof(params) atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
                    threadsPerThreadgroup:MTLSizeMake(rnsg * 32, 1, 1)];
          }
        });
        return output;
      }
    }

    uint32_t bm = 64u, bn = 64u, nsg = 4u;
    if (avg_m <= 32 || N <= 32) {
      bm = 32u;
      bn = (N >= 128) ? 64u : 32u;
      nsg = 2u;
    } else if (self.dtype() == DType::Float32 && N >= 128) {
      // 32x64 NSG=4 gives 16x32 per simdgroup (zero register spill, high core
      // occupancy and minimal wave quantization for strict IEEE FP32).
      bm = 32u;
      bn = 64u;
      nsg = 4u;
    } else if (N >= 256 &&
               (((static_cast<uint64_t>(M) + 63) / 64) *
                    ((static_cast<uint64_t>(N) + 127) / 128) >=
                core_count * 2)) {
      bm = 64u;
      bn = 128u;
      nsg = 8u;
    }
    const uint64_t key =
        kKeyFamGrouped2D3D | (uint64_t(blas_dtype_id(self.dtype())) << 32) |
        (vb.transposed ? (1ULL << 24) : 0ULL) | (uint64_t(bm) << 16) |
        (uint64_t(bn) << 8) | uint64_t(nsg);
    MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
      return "grouped_mm_2d3d_mpp_" + scalarToMetalTypeString(self.dtype()) +
             "_" + (vb.transposed ? "nt" : "nn") + "_" + std::to_string(bm) +
             "_" + std::to_string(bn) + "_" + std::to_string(nsg);
    });
    if (pso != nil) {
      HostGroupedMMMPPParams params{};
      params.total_m = static_cast<uint32_t>(M);
      params.k = static_cast<uint32_t>(K);
      params.n = static_cast<uint32_t>(N);
      params.num_groups = static_cast<uint32_t>(G);
      params.lda = static_cast<uint32_t>(K);
      params.ldb = vb.ld;
      params.ldc = static_cast<uint32_t>(N);
      params.b_group_stride = vb.batch_stride;

      const uint64_t grid_x = (static_cast<uint64_t>(N) + bn - 1) / bn;
      const uint64_t grid_y =
          (static_cast<uint64_t>(M - 1) / bm) + static_cast<uint64_t>(G);
      id<MTLBuffer> a_buf = mtlBufferOf(a_c);
      id<MTLBuffer> offs_buf = mtlBufferOf(offs_i32);
      id<MTLBuffer> c_buf = mtlBufferOf(output);

      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          auto encoder = stream->commandEncoder();
          [encoder setComputePipelineState:pso];
          [encoder setBuffer:a_buf offset:0 atIndex:0];
          [encoder setBuffer:vb.buffer offset:vb.byte_offset atIndex:1];
          [encoder setBuffer:offs_buf offset:0 atIndex:2];
          [encoder setBuffer:c_buf offset:0 atIndex:3];
          [encoder setBytes:&params length:sizeof(params) atIndex:4];
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
                  threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
        }
      });
      return output;
    }
  }

  // Zero-D2H-sync Metal 3.2 simdgroup_matrix fallback for non-MPP GPUs (M1-M4).
  if (is_mpp_gemm_dtype(self.dtype())) {
    Tensor a_c = materializeForGraph(self);
    MatrixView3D vb = prepare_matrix_3d(mat2);
    const uint64_t key =
        kKeyFamGrouped2D3DSG |
        (uint64_t(blas_dtype_id(self.dtype())) << 24) |
        (vb.transposed ? (1ULL << 16) : 0ULL);
    MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
      return "grouped_mm_2d3d_sg_" + scalarToMetalTypeString(self.dtype()) +
             "_" + (vb.transposed ? "nt" : "nn");
    });
    if (pso != nil) {
      HostGroupedMMMPPParams params{};
      params.total_m = static_cast<uint32_t>(M);
      params.k = static_cast<uint32_t>(K);
      params.n = static_cast<uint32_t>(N);
      params.num_groups = static_cast<uint32_t>(G);
      params.lda = static_cast<uint32_t>(K);
      params.ldb = vb.ld;
      params.ldc = static_cast<uint32_t>(N);
      params.b_group_stride = vb.batch_stride;

      const uint64_t grid_x = (static_cast<uint64_t>(N) + 31) / 32;
      const uint64_t grid_y = (static_cast<uint64_t>(M) + 31) / 32;
      id<MTLBuffer> a_buf = mtlBufferOf(a_c);
      id<MTLBuffer> offs_buf = mtlBufferOf(offs_i32);
      id<MTLBuffer> c_buf = mtlBufferOf(output);

      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          auto encoder = stream->commandEncoder();
          [encoder setComputePipelineState:pso];
          [encoder setBuffer:a_buf offset:0 atIndex:0];
          [encoder setBuffer:vb.buffer offset:vb.byte_offset atIndex:1];
          [encoder setBuffer:offs_buf offset:0 atIndex:2];
          [encoder setBuffer:c_buf offset:0 atIndex:3];
          [encoder setBytes:&params length:sizeof(params) atIndex:4];
          [encoder dispatchThreadgroups:MTLSizeMake(
                                            grid_x, grid_y,
                                            static_cast<NSUInteger>(G))
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      });
      return output;
    }
  }

  TP_THROW(NotImplementedError,
           "grouped_mm on MPS requires float32, float16, or bfloat16 tensors");
}

Tensor _grouped_mm_kernel(const Tensor& mat_a, const Tensor& mat_b,
                          const std::optional<Tensor>& offs,
                          const std::optional<Tensor>& bias,
                          std::optional<DType> out_dtype) {
  if (bias.has_value() && bias->defined()) {
    TP_THROW(RuntimeError, "_grouped_mm: bias is not supported");
  }
  check_matmul_dtypes(mat_a, mat_b);
  const DType target_dt = out_dtype.value_or(mat_a.dtype());

  Tensor res;
  if (mat_a.dim() == 2 && mat_b.dim() == 3) {
    if (!offs.has_value() || !offs->defined()) {
      TP_THROW(RuntimeError, "_grouped_mm(2D, 3D): offs is required");
    }
    res = grouped_mm_kernel(mat_a, mat_b, *offs);
  } else if (mat_a.dim() == 3 && mat_b.dim() == 2) {
    if (!offs.has_value() || !offs->defined()) {
      TP_THROW(RuntimeError, "_grouped_mm(3D, 2D): offs is required");
    }
    // (A_g @ B_g)^T = B_g^T @ A_g^T -> 2D x 3D grouped_mm
    Tensor out_t = grouped_mm_kernel(
        mat_b.transpose(0, 1), mat_a.transpose(1, 2), *offs);
    res = out_t.transpose(0, 1).contiguous();
  } else if (mat_a.dim() == 3 && mat_b.dim() == 3) {
    res = bmm_kernel(mat_a, mat_b);
  } else if (mat_a.dim() == 2 && mat_b.dim() == 2) {
    if (!offs.has_value() || !offs->defined()) {
      TP_THROW(RuntimeError, "_grouped_mm(2D, 2D): offs is required");
    }
    const int64_t M = mat_a.size(0);
    const int64_t K = mat_a.size(1);
    const int64_t N = mat_b.size(1);
    const int64_t G = offs->numel();
    if (mat_b.size(0) != K) {
      TP_THROW(RuntimeError, "_grouped_mm(2D, 2D): incompatible K dimensions");
    }
    res = Tensor({G, M, N}, mat_a.dtype(), mat_a.device());
    if (M == 0 || N == 0 || G == 0 || K == 0) {
      if (res.numel() > 0) {
        fill_kernel(res, 0);
      }
    } else {
      Tensor offs_i32 = (offs->dtype() == DType::Int32)
          ? materializeForGraph(*offs)
          : materializeForGraph(offs->to(DType::Int32));
      bool dispatched = false;
      if (has_mpp() && is_mpp_gemm_dtype(mat_a.dtype())) {
        MatrixView2D va = prepare_matrix_2d(mat_a);
        Tensor b_c = materializeForGraph(mat_b);
        const uint64_t core_count = cached_mps_core_count();
        const bool use_tf32 = mps_allow_tf32(mat_a.dtype());
        const bool try_reg_nax =
            (use_tf32 && M >= 32 && N >= 32) ||
            (!use_tf32 && mat_a.dtype() != DType::Float32 && M >= 64 &&
             N >= 64);

        if (try_reg_nax) {
          const int64_t avg_gk = K / std::max<int64_t>(G, 1);
          const bool use_wide =
              (M >= 64 && N >= 256) &&
              (((static_cast<uint64_t>(M) + 63) / 64) *
                   ((static_cast<uint64_t>(N) + 127) / 128) *
                   static_cast<uint64_t>(G) >=
               core_count * 2);
          const uint32_t rbm = 64u;
          const uint32_t rbn = use_wide ? 128u : 64u;
          const uint32_t rbk = (avg_gk >= 128) ? 128u : 64u;
          const uint32_t rnsg = use_wide ? 8u : 4u;
          const uint32_t v4_mask = 4u * blas_dtype_bytes(mat_a.dtype()) - 1u;
          const bool is_am_v4 =
              (M % rbm == 0) && (N % rbn == 0) &&
              ((N & 3) == 0) && ((va.ld & 3u) == 0u) &&
              ((va.byte_offset & v4_mask) == 0u);
          const uint32_t dt_id = use_tf32 ? 4u : blas_dtype_id(mat_a.dtype());
          const uint64_t fam =
              is_am_v4 ? kKeyFamGrouped2D2DNaxAm : kKeyFamGrouped2D2DNax;
          const uint64_t key =
              fam | (uint64_t(dt_id) << 32) |
              (va.transposed ? (1ULL << 24) : 0ULL) | (uint64_t(rbm) << 16) |
              (uint64_t(rbn) << 8) | uint64_t(rbk >> 4);
          MTLComputePipelineState_t rpso = get_cached_blas_pso(key, [&]() {
            const std::string dtag =
                use_tf32 ? "tf32" : scalarToMetalTypeString(mat_a.dtype());
            return std::string(is_am_v4 ? "grouped_mm_2d2d_nax_reg_am_"
                                        : "grouped_mm_2d2d_nax_reg_") +
                   dtag + "_" + (va.transposed ? "tn" : "nn") + "_" +
                   std::to_string(rbm) + "_" + std::to_string(rbn) + "_" +
                   std::to_string(rbk);
          });
          if (rpso != nil) {
            HostGroupedMMMPPParams params{};
            params.total_m = static_cast<uint32_t>(M);
            params.k = static_cast<uint32_t>(K);
            params.n = static_cast<uint32_t>(N);
            params.num_groups = static_cast<uint32_t>(G);
            params.lda = va.ld;
            params.ldb = static_cast<uint32_t>(N);
            params.ldc = static_cast<uint32_t>(N);
            const uint64_t grid_x = (static_cast<uint64_t>(N) + rbn - 1) / rbn;
            const uint64_t grid_y = (static_cast<uint64_t>(M) + rbm - 1) / rbm;
            id<MTLBuffer> b_buf = mtlBufferOf(b_c);
            id<MTLBuffer> offs_buf = mtlBufferOf(offs_i32);
            id<MTLBuffer> c_buf = mtlBufferOf(res);
            MPSStream* stream = getCurrentMPSStream();
            run_serialized(stream->queue(), ^() {
              @autoreleasepool {
                auto encoder = stream->commandEncoder();
                [encoder setComputePipelineState:rpso];
                [encoder setBuffer:va.buffer offset:va.byte_offset atIndex:0];
                [encoder setBuffer:b_buf offset:0 atIndex:1];
                [encoder setBuffer:offs_buf offset:0 atIndex:2];
                [encoder setBuffer:c_buf offset:0 atIndex:3];
                [encoder setBytes:&params length:sizeof(params) atIndex:4];
                [encoder dispatchThreadgroups:MTLSizeMake(
                                                  grid_x, grid_y,
                                                  static_cast<NSUInteger>(G))
                        threadsPerThreadgroup:MTLSizeMake(rnsg * 32, 1, 1)];
              }
            });
            dispatched = true;
          }
        }

        if (!dispatched) {
          uint32_t bm = 64u, bn = 64u, nsg = 4u;
          if (M <= 32 || N <= 32) {
            bm = 32u;
            bn = 32u;
            nsg = 2u;
          } else if (mat_a.dtype() == DType::Float32 && N >= 128) {
            bm = 32u;
            bn = 64u;
            nsg = 4u;
          } else if (N >= 256 &&
                     (((static_cast<uint64_t>(M) + 63) / 64) *
                          ((static_cast<uint64_t>(N) + 127) / 128) *
                          static_cast<uint64_t>(G) >=
                      core_count * 2)) {
            bm = 64u;
            bn = 128u;
            nsg = 8u;
          }
          const uint64_t key =
              kKeyFamGrouped2D2D |
              (uint64_t(blas_dtype_id(mat_a.dtype())) << 32) |
              (va.transposed ? (1ULL << 24) : 0ULL) | (uint64_t(bm) << 16) |
              (uint64_t(bn) << 8) | uint64_t(nsg);
          MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
            return "grouped_mm_2d2d_mpp_" +
                   scalarToMetalTypeString(mat_a.dtype()) + "_" +
                   (va.transposed ? "tn" : "nn") + "_" + std::to_string(bm) +
                   "_" + std::to_string(bn) + "_" + std::to_string(nsg);
          });
          if (pso != nil) {
            HostGroupedMMMPPParams params{};
            params.total_m = static_cast<uint32_t>(M);
            params.k = static_cast<uint32_t>(K);
            params.n = static_cast<uint32_t>(N);
            params.num_groups = static_cast<uint32_t>(G);
            params.lda = va.ld;
            params.ldb = static_cast<uint32_t>(N);
            params.ldc = static_cast<uint32_t>(N);
            const uint64_t grid_x = (static_cast<uint64_t>(N) + bn - 1) / bn;
            const uint64_t grid_y = (static_cast<uint64_t>(M) + bm - 1) / bm;
            id<MTLBuffer> b_buf = mtlBufferOf(b_c);
            id<MTLBuffer> offs_buf = mtlBufferOf(offs_i32);
            id<MTLBuffer> c_buf = mtlBufferOf(res);
            MPSStream* stream = getCurrentMPSStream();
            run_serialized(stream->queue(), ^() {
              @autoreleasepool {
                auto encoder = stream->commandEncoder();
                [encoder setComputePipelineState:pso];
                [encoder setBuffer:va.buffer offset:va.byte_offset atIndex:0];
                [encoder setBuffer:b_buf offset:0 atIndex:1];
                [encoder setBuffer:offs_buf offset:0 atIndex:2];
                [encoder setBuffer:c_buf offset:0 atIndex:3];
                [encoder setBytes:&params length:sizeof(params) atIndex:4];
                [encoder dispatchThreadgroups:MTLSizeMake(
                                                  grid_x, grid_y,
                                                  static_cast<NSUInteger>(G))
                        threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
              }
            });
            dispatched = true;
          }
        }
      }
      if (!dispatched && is_mpp_gemm_dtype(mat_a.dtype())) {
        fill_kernel(res, 0);
        const uint64_t key =
            kKeyFamGrouped2D2DSG |
            (uint64_t(blas_dtype_id(mat_a.dtype())) << 24);
        MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
          return "grouped_mm_2d2d_sg_" + scalarToMetalTypeString(mat_a.dtype());
        });
        if (pso != nil) {
          Tensor a_c = materializeForGraph(mat_a);
          Tensor b_c = materializeForGraph(mat_b);
          HostGroupedMMMPPParams params{};
          params.total_m = static_cast<uint32_t>(M);
          params.k = static_cast<uint32_t>(K);
          params.n = static_cast<uint32_t>(N);
          params.num_groups = static_cast<uint32_t>(G);
          params.lda = static_cast<uint32_t>(K);
          params.ldb = static_cast<uint32_t>(N);
          params.ldc = static_cast<uint32_t>(N);
          const uint64_t grid_x = (static_cast<uint64_t>(N) + 31) / 32;
          const uint64_t grid_y = (static_cast<uint64_t>(M) + 31) / 32;
          MPSStream* stream = getCurrentMPSStream();
          run_serialized(stream->queue(), ^() {
            @autoreleasepool {
              auto encoder = stream->commandEncoder();
              [encoder setComputePipelineState:pso];
              mtl_setArgs(encoder, a_c, b_c, offs_i32, res, params);
              [encoder dispatchThreadgroups:MTLSizeMake(
                                                grid_x, grid_y,
                                                static_cast<NSUInteger>(G))
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          });
          dispatched = true;
        }
      }
      if (!dispatched) {
        TP_THROW(NotImplementedError,
                 "_grouped_mm(2D, 2D) on MPS requires float32, float16, or bfloat16");
      }
    }
  } else {
    TP_THROW(RuntimeError,
             "_grouped_mm(): unsupported input ranks (", mat_a.dim(), "D and ",
             mat_b.dim(), "D)");
  }

  if (res.dtype() != target_dt) {
    return res.to(target_dt);
  }
  return res;
}

Tensor outer_kernel(const Tensor& self, const Tensor& vec2) {
  if (!self.device().is_mps() || !vec2.device().is_mps()) {
    TP_THROW(RuntimeError, "outer(): tensors must be on the MPS device");
  }
  if (self.dim() != 1 || vec2.dim() != 1) {
    TP_THROW(RuntimeError, "outer(): 1D tensors expected, got ", self.dim(),
             "D and ", vec2.dim(), "D");
  }
  const DType out_dt = promoteTypes(self.dtype(), vec2.dtype());
  if (is_mps_gpu_complex_dtype(out_dt)) {
    Tensor a = self.dtype() == out_dt ? self : self.to(out_dt);
    Tensor b = vec2.dtype() == out_dt ? vec2 : vec2.to(out_dt);
    const auto a_ri = complex_split_re_im(a);
    const auto b_ri = complex_split_re_im(b);
    Tensor re = a_ri.first.unsqueeze(1).mul(b_ri.first.unsqueeze(0))
                    .sub(a_ri.second.unsqueeze(1).mul(b_ri.second.unsqueeze(0)));
    Tensor im = a_ri.first.unsqueeze(1).mul(b_ri.second.unsqueeze(0))
                    .add(a_ri.second.unsqueeze(1).mul(b_ri.first.unsqueeze(0)));
    return complex_pack_re_im(re, im, out_dt);
  }
  return self.unsqueeze(1).mul(vec2.unsqueeze(0));
}

// ---------------------------------------------------------------------------
// Extended BLAS, Matmul Backward, IntMM, Linear Combination & Trilinear Ops
// ---------------------------------------------------------------------------

namespace {

Tensor transpose_last_two_mps(const Tensor& input) {
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, "matmul backward: expected a matrix operand");
  }
  return input.transpose(-2, -1);
}

Tensor adjoint_last_two_mps(const Tensor& input) {
  Tensor transposed = transpose_last_two_mps(input);
  if (is_mps_gpu_complex_dtype(input.dtype())) {
    const auto ri = complex_split_re_im(transposed);
    return complex_pack_re_im(ri.first, ri.second.neg(), input.dtype());
  }
  return transposed;
}

Tensor sum_to_shape_mps(const Tensor& input,
                        const std::vector<int64_t>& target_shape) {
  const auto source_shape = static_cast<std::vector<int64_t>>(input.shape());
  if (target_shape.size() > source_shape.size()) {
    TP_THROW(RuntimeError, "matmul backward: target rank exceeds source rank");
  }
  const int64_t leading = static_cast<int64_t>(source_shape.size()) -
                          static_cast<int64_t>(target_shape.size());
  std::vector<int64_t> reduce_dims;
  for (int64_t dim = 0; dim < leading; ++dim) {
    reduce_dims.push_back(dim);
  }
  for (size_t dim = 0; dim < target_shape.size(); ++dim) {
    const int64_t source_dim = source_shape[leading + static_cast<int64_t>(dim)];
    if (target_shape[dim] != 1 && target_shape[dim] != source_dim) {
      TP_THROW(RuntimeError, "matmul backward: incompatible gradient shape");
    }
    if (target_shape[dim] == 1 && source_dim != 1) {
      reduce_dims.push_back(leading + static_cast<int64_t>(dim));
    }
  }
  if (reduce_dims.empty() && source_shape == target_shape) {
    return input;
  }
  if (!reduce_dims.empty() && is_mps_gpu_complex_dtype(input.dtype())) {
    const auto ri = complex_split_re_im(input);
    Tensor re = ri.first.sum(reduce_dims, true).reshape(target_shape);
    Tensor im = ri.second.sum(reduce_dims, true).reshape(target_shape);
    return complex_pack_re_im(re, im, input.dtype());
  }
  Tensor reduced = reduce_dims.empty() ? input : input.sum(reduce_dims, true);
  return reduced.reshape(target_shape);
}

Tensor scale_add_mps(const Tensor& base_in, const Tensor& product,
                     DType out_dtype, const Scalar& beta, const Scalar& alpha) {
  const auto shape = static_cast<std::vector<int64_t>>(product.shape());
  if (is_mps_gpu_complex_dtype(out_dtype)) {
    Tensor prod_c = product.dtype() == out_dtype ? product : product.to(out_dtype);
    const auto p_ri = complex_split_re_im(prod_c);
    const complex<double> a_c = alpha.isComplex()
        ? alpha.to<complex<double>>()
        : complex<double>(alpha.toDouble(), 0.0);
    const complex<double> b_c = beta.isComplex()
        ? beta.to<complex<double>>()
        : complex<double>(beta.toDouble(), 0.0);
    Tensor out_re = p_ri.first.mul(Scalar(a_c.real()));
    Tensor out_im = p_ri.second.mul(Scalar(a_c.real()));
    if (a_c.imag() != 0.0) {
      out_re = out_re.sub(p_ri.second.mul(Scalar(a_c.imag())));
      out_im = out_im.add(p_ri.first.mul(Scalar(a_c.imag())));
    }
    if (b_c.real() != 0.0 || b_c.imag() != 0.0) {
      Tensor b_exp = (base_in.dtype() == out_dtype ? base_in : base_in.to(out_dtype))
                         .expand(shape);
      const auto b_ri = complex_split_re_im(b_exp);
      if (b_c.real() != 0.0) {
        out_re = out_re.add(b_ri.first.mul(Scalar(b_c.real())));
        out_im = out_im.add(b_ri.second.mul(Scalar(b_c.real())));
      }
      if (b_c.imag() != 0.0) {
        out_re = out_re.sub(b_ri.second.mul(Scalar(b_c.imag())));
        out_im = out_im.add(b_ri.first.mul(Scalar(b_c.imag())));
      }
    }
    return complex_pack_re_im(out_re, out_im, out_dtype);
  }
  return blas_composite::scale_add(base_in, product, out_dtype, beta, alpha);
}

Tensor sumproduct_pair_mps(const Tensor& left_, const Tensor& right_,
                           const std::vector<int64_t>& sum_dims_,
                           bool keepdim) {
  if (left_.dim() != right_.dim()) {
    TP_THROW(RuntimeError, "number of dimensions must match");
  }
  if (sum_dims_.empty()) {
    return left_.mul(right_);
  }
  const int64_t dim = left_.dim();
  std::vector<bool> sum_dims(static_cast<size_t>(dim), false);
  for (const auto i : sum_dims_) sum_dims[static_cast<size_t>(i)] = true;

  std::vector<int64_t> lro, lo, ro;
  int64_t lro_size = 1, lo_size = 1, ro_size = 1, sum_size = 1;
  Tensor left = left_;
  Tensor right = right_;
  for (int64_t i = 0; i < dim; ++i) {
    const bool sl = left.size(i) != 1;
    const bool sr = right.size(i) != 1;
    if (sum_dims[static_cast<size_t>(i)]) {
      if (sl && sr) {
        if (left.size(i) != right.size(i)) {
          TP_THROW(RuntimeError, "non-broadcast dimensions must match");
        }
        sum_size *= left.size(i);
      } else if (sl) {
        left = left.sum({i}, true);
      } else if (sr) {
        right = right.sum({i}, true);
      }
    } else if (sl && sr) {
      if (left.size(i) != right.size(i)) {
        TP_THROW(RuntimeError, "non-broadcast dimensions must match");
      }
      lro.push_back(i);
      lro_size *= left.size(i);
    } else if (sl) {
      lo.push_back(i);
      lo_size *= left.size(i);
    } else {
      ro.push_back(i);
      ro_size *= right.size(i);
    }
  }

  const bool swap_lo_ro = !lo.empty() && !ro.empty() && ro.back() < lo.front();
  if (swap_lo_ro) {
    std::swap(left, right);
    std::swap(lo, ro);
    std::swap(lo_size, ro_size);
  }

  const int64_t out_num_dim =
      static_cast<int64_t>(lro.size() + lo.size() + sum_dims_.size() + ro.size());
  std::vector<int64_t> out_size;
  out_size.reserve(static_cast<size_t>(out_num_dim));
  for (const auto d : lro) out_size.push_back(left.size(d));
  for (const auto d : lo) out_size.push_back(left.size(d));
  for (size_t k = 0; k < sum_dims_.size(); ++k) out_size.push_back(1);
  for (const auto d : ro) out_size.push_back(right.size(d));

  std::vector<int64_t> lperm(lro);
  lperm.insert(lperm.end(), lo.begin(), lo.end());
  lperm.insert(lperm.end(), sum_dims_.begin(), sum_dims_.end());
  lperm.insert(lperm.end(), ro.begin(), ro.end());

  std::vector<int64_t> rperm(lro);
  rperm.insert(rperm.end(), sum_dims_.begin(), sum_dims_.end());
  rperm.insert(rperm.end(), ro.begin(), ro.end());
  rperm.insert(rperm.end(), lo.begin(), lo.end());

  std::vector<int64_t> operm(static_cast<size_t>(out_num_dim), -1);
  int64_t idx = 0;
  for (const auto d : lro) operm[static_cast<size_t>(d)] = idx++;
  for (const auto d : lo) operm[static_cast<size_t>(d)] = idx++;
  for (const auto d : sum_dims_) operm[static_cast<size_t>(d)] = idx++;
  for (const auto d : ro) operm[static_cast<size_t>(d)] = idx++;

  left = left.permute(lperm).reshape({lro_size, lo_size, sum_size});
  right = right.permute(rperm).reshape({lro_size, sum_size, ro_size});
  Tensor result = tensorplay::tpx::ops::bmm(left, right);
  result = result.reshape(out_size).permute(operm);
  if (!keepdim) {
    std::vector<int64_t> sizes = static_cast<std::vector<int64_t>>(result.shape());
    for (int64_t j = dim - 1; j >= 0; --j) {
      if (sum_dims[static_cast<size_t>(j)]) sizes.erase(sizes.begin() + j);
    }
    result = result.reshape(sizes);
  }
  return result;
}

Tensor decode_fp8_to_float_mps(const Tensor& t) {
  Tensor tc = materializeForGraph(t);
  Tensor out = Tensor(static_cast<std::vector<int64_t>>(tc.shape()),
                      DType::Float32, tc.device());
  const uint64_t n = static_cast<uint64_t>(tc.numel());
  if (n == 0) {
    return out;
  }
  const bool is_e5m2 = (tc.dtype() == DType::Float8_e5m2);
  if (tc.dtype() != DType::Float8_e4m3fn && !is_e5m2) {
    TP_THROW(NotImplementedError,
             "_scaled_grouped_mm: unsupported float8 dtype ",
             toString(tc.dtype()), " on MPS");
  }
  const uint64_t key = kKeyFamFp8ToFloat | (is_e5m2 ? 1ULL : 0ULL);
  MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
    return std::string(is_e5m2 ? "fp8_e5m2_to_float" : "fp8_e4m3fn_to_float");
  });
  TP_CHECK(pso != nil, "Missing Metal FP8 decode kernel");
  id<MTLBuffer> src_buf = mtlBufferOf(tc);
  id<MTLBuffer> dst_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:src_buf offset:0 atIndex:0];
      [encoder setBuffer:dst_buf offset:0 atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor reshape_left_scale_mps(const Tensor& scale, bool is_3d,
                              int64_t G, int64_t M) {
  const Tensor sc = materializeForGraph(scale);
  if (sc.numel() == 1) {
    return is_3d ? sc.reshape({1, 1, 1}) : sc.reshape({1, 1});
  }
  if (!is_3d) {
    if ((sc.dim() == 1 && sc.size(0) == M) ||
        (sc.dim() == 2 && sc.size(0) == M && sc.size(1) == 1)) {
      return sc.reshape({M, 1});
    }
  } else {
    if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == M) ||
        (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == M && sc.size(2) == 1)) {
      return sc.reshape({G, M, 1});
    }
    if ((sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == M) ||
        (sc.dim() == 2 && sc.size(0) == M && sc.size(1) == 1) ||
        (sc.dim() == 3 && sc.size(0) == 1 && sc.size(1) == M && sc.size(2) == 1) ||
        (sc.dim() == 1 && sc.size(0) == M)) {
      return sc.reshape({1, M, 1});
    }
    if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
        (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1) ||
        (sc.dim() == 1 && sc.size(0) == G)) {
      return sc.reshape({G, 1, 1});
    }
  }
  TP_THROW(ValueError,
           "_scaled_grouped_mm: incompatible scale_a shape for mat_a");
}

Tensor reshape_right_scale_mps(const Tensor& scale, bool is_3d,
                               int64_t G, int64_t N) {
  const Tensor sc = materializeForGraph(scale);
  if (sc.numel() == 1) {
    return is_3d ? sc.reshape({1, 1, 1}) : sc.reshape({1, 1});
  }
  if (!is_3d) {
    if ((sc.dim() == 1 && sc.size(0) == N) ||
        (sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == N)) {
      return sc.reshape({1, N});
    }
  } else {
    if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == N) ||
        (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == N)) {
      return sc.reshape({G, 1, N});
    }
    if ((sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == N) ||
        (sc.dim() == 3 && sc.size(0) == 1 && sc.size(1) == 1 && sc.size(2) == N) ||
        (sc.dim() == 1 && sc.size(0) == N)) {
      return sc.reshape({1, 1, N});
    }
    if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
        (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1) ||
        (sc.dim() == 1 && sc.size(0) == G)) {
      return sc.reshape({G, 1, 1});
    }
  }
  TP_THROW(ValueError,
           "_scaled_grouped_mm: incompatible scale_b shape for mat_b");
}

Tensor reshape_2d2d_scale_mps(const Tensor& scale, int64_t G, int64_t free_dim,
                              bool is_left) {
  const Tensor sc = materializeForGraph(scale);
  if (sc.numel() == 1) {
    return sc.reshape({1, 1, 1});
  }
  const bool per_group_rowwise =
      (sc.dim() == 2 && sc.size(0) == G && sc.size(1) == free_dim) ||
      (sc.dim() == 1 && G > 1 && sc.size(0) == G * free_dim) ||
      (is_left && sc.dim() == 3 && sc.size(0) == G &&
       sc.size(1) == free_dim && sc.size(2) == 1) ||
      (!is_left && sc.dim() == 3 && sc.size(0) == G &&
       sc.size(1) == 1 && sc.size(2) == free_dim);
  if (per_group_rowwise) {
    return is_left ? sc.reshape({G, free_dim, 1})
                   : sc.reshape({G, 1, free_dim});
  }
  const bool shared_rowwise =
      (sc.dim() == 1 && sc.size(0) == free_dim) ||
      (sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == free_dim) ||
      (is_left && sc.dim() == 2 && sc.size(0) == free_dim && sc.size(1) == 1) ||
      (is_left && sc.dim() == 3 && sc.size(0) == 1 &&
       sc.size(1) == free_dim && sc.size(2) == 1) ||
      (!is_left && sc.dim() == 3 && sc.size(0) == 1 &&
       sc.size(1) == 1 && sc.size(2) == free_dim);
  if (shared_rowwise) {
    return is_left ? sc.reshape({1, free_dim, 1})
                   : sc.reshape({1, 1, free_dim});
  }
  const bool per_group_tensorwise =
      (sc.dim() == 1 && sc.size(0) == G) ||
      (sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
      (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1);
  if (per_group_tensorwise) {
    return sc.reshape({G, 1, 1});
  }
  TP_THROW(ValueError,
           "_scaled_grouped_mm: incompatible scale shape for 2D x 2D grouped GEMM");
}

} // namespace

Tensor& mm_out_kernel(const Tensor& self, const Tensor& mat2, Tensor& out) {
  return write_out(out, mm_kernel(self, mat2));
}

Tensor& bmm_out_kernel(const Tensor& self, const Tensor& mat2, Tensor& out) {
  return write_out(out, bmm_kernel(self, mat2));
}

Tensor& addmm_out_kernel(const Tensor& self, const Tensor& mat1,
                         const Tensor& mat2, const Scalar& beta,
                         const Scalar& alpha, Tensor& out) {
  return write_out(out, addmm_kernel(self, mat1, mat2, beta, alpha));
}

Tensor& addmm_inplace_kernel(Tensor& self, const Tensor& mat1,
                             const Tensor& mat2, const Scalar& beta,
                             const Scalar& alpha) {
  MpsBlasNoGradGuard no_grad;
  Tensor res = addmm_kernel(self, mat1, mat2, beta, alpha);
  self.copy_(res);
  return self;
}

Tensor& matmul_out_kernel(const Tensor& self, const Tensor& other, Tensor& out) {
  if (out.defined() && out.device() != self.device()) {
    TP_THROW(DeviceMismatchError,
             "matmul: out tensor must be on the same device as the inputs");
  }
  if (GradMode::is_enabled() &&
      (self.requires_grad() || other.requires_grad() ||
       (out.defined() && out.requires_grad()))) {
    TP_THROW(RuntimeError,
             "matmul(): functions with out=... arguments do not support "
             "automatic differentiation when an argument requires grad.");
  }
  return write_out(out, matmul_kernel(self, other));
}

Tensor matmul_backward_self_kernel(const Tensor& grad_output,
                                   const Tensor& self, const Tensor& other) {
  const bool self_vec = (self.dim() == 1);
  const bool other_vec = (other.dim() == 1);
  Tensor self_mat = self_vec ? self.unsqueeze(0) : self;
  Tensor other_mat = other_vec ? other.unsqueeze(-1) : other;
  Tensor grad_mat = grad_output;
  if (self_vec && other_vec) {
    grad_mat = grad_output.unsqueeze(0).unsqueeze(0);
  } else if (self_vec) {
    grad_mat = grad_output.unsqueeze(-2);
  } else if (other_vec) {
    grad_mat = grad_output.unsqueeze(-1);
  }
  if (grad_mat.dtype() != other_mat.dtype()) {
    grad_mat = grad_mat.to(other_mat.dtype());
  }
  Tensor grad = matmul_kernel(grad_mat, adjoint_last_two_mps(other_mat));
  grad = sum_to_shape_mps(grad,
                          static_cast<std::vector<int64_t>>(self_mat.shape()));
  if (self_vec) {
    grad = grad.squeeze(0);
  }
  if (grad.dtype() != self.dtype()) {
    grad = grad.to(self.dtype());
  }
  return grad;
}

Tensor matmul_backward_other_kernel(const Tensor& grad_output,
                                    const Tensor& self, const Tensor& other) {
  const bool self_vec = (self.dim() == 1);
  const bool other_vec = (other.dim() == 1);
  Tensor self_mat = self_vec ? self.unsqueeze(0) : self;
  Tensor other_mat = other_vec ? other.unsqueeze(-1) : other;
  Tensor grad_mat = grad_output;
  if (self_vec && other_vec) {
    grad_mat = grad_output.unsqueeze(0).unsqueeze(0);
  } else if (self_vec) {
    grad_mat = grad_output.unsqueeze(-2);
  } else if (other_vec) {
    grad_mat = grad_output.unsqueeze(-1);
  }
  if (grad_mat.dtype() != self_mat.dtype()) {
    grad_mat = grad_mat.to(self_mat.dtype());
  }
  Tensor grad = matmul_kernel(adjoint_last_two_mps(self_mat), grad_mat);
  grad = sum_to_shape_mps(grad,
                          static_cast<std::vector<int64_t>>(other_mat.shape()));
  if (other_vec) {
    grad = grad.squeeze(-1);
  }
  if (grad.dtype() != other.dtype()) {
    grad = grad.to(other.dtype());
  }
  return grad;
}

Tensor baddbmm_kernel(const Tensor& self, const Tensor& batch1,
                      const Tensor& batch2, const Scalar& beta,
                      const Scalar& alpha) {
  if (!self.device().is_mps() || !batch1.device().is_mps() ||
      !batch2.device().is_mps()) {
    TP_THROW(RuntimeError, "baddbmm(): tensors must be on the MPS device");
  }
  if (batch1.dim() != 3 || batch2.dim() != 3) {
    TP_THROW(RuntimeError, "baddbmm(): batch1 and batch2 must be 3D tensors");
  }
  if (batch1.size(0) != batch2.size(0) || batch1.size(2) != batch2.size(1)) {
    TP_THROW(RuntimeError, "baddbmm(): incompatible shapes (",
             batch1.size(0), "x", batch1.size(1), "x", batch1.size(2),
             " and ", batch2.size(0), "x", batch2.size(1), "x",
             batch2.size(2), ")");
  }
  if (self.dtype() != batch1.dtype() || batch1.dtype() != batch2.dtype()) {
    TP_THROW(RuntimeError, "baddbmm(): input dtypes must match");
  }
  const DType dt = batch1.dtype();
  const int64_t B = batch1.size(0);
  const int64_t M = batch1.size(1);
  const int64_t K = batch1.size(2);
  const int64_t N = batch2.size(2);
  const std::vector<int64_t> out_shape = {B, M, N};
  if (B == 0 || M == 0 || N == 0) {
    return Tensor(out_shape, dt, self.device());
  }
  if (K == 0) {
    if (blas_composite::scalar_equals(beta, 0.0)) {
      Tensor z = Tensor(out_shape, dt, self.device());
      fill_kernel(z, 0);
      return z;
    }
    Tensor base = self.expand(out_shape);
    if (blas_composite::scalar_equals(beta, 1.0)) {
      return materializeForGraph(base);
    }
    return is_mps_gpu_complex_dtype(dt)
        ? scale_add_mps(base, Tensor::zeros(out_shape, dt, self.device()),
                        dt, beta, Scalar(0))
        : base.mul(beta);
  }
  Tensor prod = bmm_kernel(batch1, batch2);
  return scale_add_mps(self, prod, dt, beta, alpha);
}

Tensor& baddbmm_out_kernel(const Tensor& self, const Tensor& batch1,
                           const Tensor& batch2, const Scalar& beta,
                           const Scalar& alpha, Tensor& out) {
  return write_out(out, baddbmm_kernel(self, batch1, batch2, beta, alpha));
}

Tensor& baddbmm_inplace_kernel(Tensor& self, const Tensor& batch1,
                               const Tensor& batch2, const Scalar& beta,
                               const Scalar& alpha) {
  MpsBlasNoGradGuard no_grad;
  Tensor res = baddbmm_kernel(self, batch1, batch2, beta, alpha);
  self.copy_(res);
  return self;
}

Tensor addbmm_kernel(const Tensor& self, const Tensor& batch1,
                     const Tensor& batch2, const Scalar& beta,
                     const Scalar& alpha) {
  if (!self.device().is_mps() || !batch1.device().is_mps() ||
      !batch2.device().is_mps()) {
    TP_THROW(RuntimeError, "addbmm(): tensors must be on the MPS device");
  }
  if (batch1.dim() != 3 || batch2.dim() != 3) {
    TP_THROW(RuntimeError, "addbmm(): batch1 and batch2 must be 3D tensors");
  }
  if (batch1.size(0) != batch2.size(0) || batch1.size(2) != batch2.size(1)) {
    TP_THROW(RuntimeError, "addbmm(): incompatible shapes");
  }
  const DType dt = promoteTypes(promoteTypes(batch1.dtype(), batch2.dtype()),
                                self.dtype());
  if (dt == DType::Bool) {
    TP_THROW(NotImplementedError, "\"addbmm\" not implemented for 'Bool'");
  }
  blas_composite::check_scalar(dt, beta, "beta");
  blas_composite::check_scalar(dt, alpha, "alpha");
  const int64_t B = batch1.size(0);
  const int64_t M = batch1.size(1);
  const int64_t K = batch1.size(2);
  const int64_t N = batch2.size(2);
  const std::vector<int64_t> out_shape = {M, N};
  if (M == 0 || N == 0) {
    return Tensor(out_shape, dt, self.device());
  }
  if (B == 0 || K == 0) {
    if (blas_composite::scalar_equals(beta, 0.0)) {
      Tensor z = Tensor(out_shape, dt, self.device());
      fill_kernel(z, 0);
      return z;
    }
    Tensor base = (self.dtype() == dt ? self : self.to(dt)).expand(out_shape);
    if (blas_composite::scalar_equals(beta, 1.0)) {
      return materializeForGraph(base);
    }
    return scale_add_mps(base, Tensor::zeros(out_shape, dt, self.device()),
                         dt, beta, Scalar(0));
  }
  Tensor b1 = batch1.dtype() == dt ? batch1 : batch1.to(dt);
  Tensor b2 = batch2.dtype() == dt ? batch2 : batch2.to(dt);
  Tensor prod3d = bmm_kernel(b1, b2);
  Tensor prod;
  if (is_mps_gpu_complex_dtype(dt)) {
    const auto p_ri = complex_split_re_im(prod3d);
    prod = complex_pack_re_im(p_ri.first.sum({0}, false),
                              p_ri.second.sum({0}, false), dt);
  } else {
    prod = prod3d.sum({0}, false, dt);
  }
  return scale_add_mps(self, prod, dt, beta, alpha);
}

Tensor& addbmm_out_kernel(const Tensor& self, const Tensor& batch1,
                          const Tensor& batch2, const Scalar& beta,
                          const Scalar& alpha, Tensor& out) {
  return write_out(out, addbmm_kernel(self, batch1, batch2, beta, alpha));
}

Tensor& addbmm_inplace_kernel(Tensor& self, const Tensor& batch1,
                              const Tensor& batch2, const Scalar& beta,
                              const Scalar& alpha) {
  MpsBlasNoGradGuard no_grad;
  Tensor res = addbmm_kernel(self, batch1, batch2, beta, alpha);
  self.copy_(res);
  return self;
}

Tensor addmv_kernel(const Tensor& self, const Tensor& mat, const Tensor& vec,
                    const Scalar& beta, const Scalar& alpha) {
  if (!self.device().is_mps() || !mat.device().is_mps() ||
      !vec.device().is_mps()) {
    TP_THROW(RuntimeError, "addmv(): tensors must be on the MPS device");
  }
  if (mat.dim() != 2 || vec.dim() != 1) {
    TP_THROW(RuntimeError, "addmv(): expected 2-D mat and 1-D vec");
  }
  if (mat.size(1) != vec.size(0)) {
    TP_THROW(RuntimeError, "addmv(): shapes cannot be multiplied");
  }
  const DType dt =
      promoteTypes(promoteTypes(mat.dtype(), vec.dtype()), self.dtype());
  if (dt == DType::Bool) {
    TP_THROW(NotImplementedError, "\"addmv\" not implemented for 'Bool'");
  }
  blas_composite::check_scalar(dt, beta, "beta");
  blas_composite::check_scalar(dt, alpha, "alpha");

  const int64_t m = mat.size(0);
  const int64_t k = mat.size(1);
  if (m == 0) {
    return Tensor({0}, dt, self.device());
  }
  if (k == 0) {
    if (blas_composite::scalar_equals(beta, 0.0)) {
      Tensor z = Tensor({m}, dt, self.device());
      fill_kernel(z, 0);
      return z;
    }
    Tensor base = (self.dtype() == dt ? self : self.to(dt)).expand({m});
    if (blas_composite::scalar_equals(beta, 1.0)) {
      return materializeForGraph(base);
    }
    return scale_add_mps(base, Tensor::zeros({m}, dt, self.device()),
                         dt, beta, Scalar(0));
  }

  // Single-dispatch fused Metal GEMV fast path for float32/float16/bfloat16.
  if (is_mpp_gemm_dtype(dt) && !alpha.isComplex() && !beta.isComplex()) {
    Tensor mat_t = (mat.dtype() == dt) ? mat : mat.to(dt);
    Tensor vec_c = materializeForGraph(vec.dtype() == dt ? vec : vec.to(dt));
    Tensor bias_c = materializeForGraph(self.dtype() == dt ? self : self.to(dt));
    if (bias_c.numel() == 1 || (bias_c.dim() == 1 && bias_c.size(0) == m)) {
      const uint32_t bias_cs = (bias_c.numel() == 1) ? 0u : 1u;
      MatrixView2D va = prepare_matrix_2d(mat_t);
      Tensor output = Tensor({m}, dt, self.device());
      if (dispatch_gemv_raw(
              dt, mtlBufferOf(vec_c), 0, static_cast<uint32_t>(k), 0,
              va.buffer, va.byte_offset, !va.transposed, va.ld, 0,
              mtlBufferOf(bias_c), 0, true, 0u, bias_cs,
              static_cast<float>(alpha.toDouble()),
              static_cast<float>(beta.toDouble()),
              mtlBufferOf(output), 0, static_cast<uint32_t>(m), 0,
              1, k, m, 1)) {
        return output;
      }
    }
  }

  Tensor prod = mv_kernel(mat.dtype() == dt ? mat : mat.to(dt),
                          vec.dtype() == dt ? vec : vec.to(dt));
  return scale_add_mps(self, prod, dt, beta, alpha);
}

Tensor& addmv_out_kernel(const Tensor& self, const Tensor& mat,
                         const Tensor& vec, const Scalar& beta,
                         const Scalar& alpha, Tensor& out) {
  return write_out(out, addmv_kernel(self, mat, vec, beta, alpha));
}

Tensor& addmv_inplace_kernel(Tensor& self, const Tensor& mat,
                             const Tensor& vec, const Scalar& beta,
                             const Scalar& alpha) {
  MpsBlasNoGradGuard no_grad;
  Tensor res = addmv_kernel(self, mat, vec, beta, alpha);
  self.copy_(res);
  return self;
}

Tensor addr_kernel(const Tensor& self, const Tensor& vec1, const Tensor& vec2,
                   const Scalar& beta, const Scalar& alpha) {
  if (!self.device().is_mps() || !vec1.device().is_mps() ||
      !vec2.device().is_mps()) {
    TP_THROW(RuntimeError, "addr(): tensors must be on the MPS device");
  }
  if (vec1.dim() != 1 || vec2.dim() != 1) {
    TP_THROW(RuntimeError, "addr(): expected 1-D vec1 and vec2");
  }
  const DType dt =
      promoteTypes(promoteTypes(vec1.dtype(), vec2.dtype()), self.dtype());
  blas_composite::check_scalar(dt, beta, "beta");
  blas_composite::check_scalar(dt, alpha, "alpha");

  const int64_t m = vec1.size(0);
  const int64_t n = vec2.size(0);
  const std::vector<int64_t> out_shape = {m, n};
  if (m == 0 || n == 0) {
    return Tensor(out_shape, dt, self.device());
  }

  // Single-dispatch fused Metal outer-product kernel for float/half/bfloat16.
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (is_mpp_gemm_dtype(dt) && !alpha.isComplex() && !beta.isComplex() &&
      m <= kInt32Max && n <= kInt32Max) {
    Tensor self_c = materializeForGraph(self.dtype() == dt ? self : self.to(dt));
    uint32_t s_rs = 0u;
    uint32_t s_cs = 0u;
    bool shape_ok = false;
    if (self_c.numel() == 1) {
      shape_ok = true;
    } else if (self_c.dim() == 1 && self_c.size(0) == n) {
      s_rs = 0u;
      s_cs = 1u;
      shape_ok = true;
    } else if (self_c.dim() == 2 &&
               (self_c.size(0) == 1 || self_c.size(0) == m) &&
               (self_c.size(1) == 1 || self_c.size(1) == n)) {
      s_rs = (self_c.size(0) == 1) ? 0u : static_cast<uint32_t>(self_c.size(1));
      s_cs = (self_c.size(1) == 1) ? 0u : 1u;
      shape_ok = true;
    }
    if (shape_ok) {
      const uint64_t key = kKeyFamAddr | uint64_t(blas_dtype_id(dt));
      MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
        return "addr_fused_" + scalarToMetalTypeString(dt);
      });
      if (pso != nil) {
        Tensor v1_c = materializeForGraph(vec1.dtype() == dt ? vec1 : vec1.to(dt));
        Tensor v2_c = materializeForGraph(vec2.dtype() == dt ? vec2 : vec2.to(dt));
        Tensor output = Tensor(out_shape, dt, self.device());
        HostAddrParams params{};
        params.m = static_cast<uint32_t>(m);
        params.n = static_cast<uint32_t>(n);
        params.self_row_stride = s_rs;
        params.self_col_stride = s_cs;
        params.alpha = static_cast<float>(alpha.toDouble());
        params.beta = static_cast<float>(beta.toDouble());
        id<MTLBuffer> s_buf = mtlBufferOf(self_c);
        id<MTLBuffer> v1_buf = mtlBufferOf(v1_c);
        id<MTLBuffer> v2_buf = mtlBufferOf(v2_c);
        id<MTLBuffer> o_buf = mtlBufferOf(output);
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:pso];
            [encoder setBuffer:s_buf offset:0 atIndex:0];
            [encoder setBuffer:v1_buf offset:0 atIndex:1];
            [encoder setBuffer:v2_buf offset:0 atIndex:2];
            [encoder setBuffer:o_buf offset:0 atIndex:3];
            [encoder setBytes:&params length:sizeof(params) atIndex:4];
            mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(n),
                              static_cast<NSUInteger>(m), 1);
          }
        });
        return output;
      }
    }
  }

  if (is_mps_gpu_complex_dtype(dt)) {
    Tensor prod = outer_kernel(vec1.dtype() == dt ? vec1 : vec1.to(dt),
                               vec2.dtype() == dt ? vec2 : vec2.to(dt));
    return scale_add_mps(self, prod, dt, beta, alpha);
  }
  return blas_composite::addr(self, vec1, vec2, beta, alpha);
}

Tensor& addr_out_kernel(const Tensor& self, const Tensor& vec1,
                        const Tensor& vec2, const Scalar& beta,
                        const Scalar& alpha, Tensor& out) {
  return write_out(out, addr_kernel(self, vec1, vec2, beta, alpha));
}

Tensor& addr_inplace_kernel(Tensor& self, const Tensor& vec1,
                            const Tensor& vec2, const Scalar& beta,
                            const Scalar& alpha) {
  MpsBlasNoGradGuard no_grad;
  Tensor res = addr_kernel(self, vec1, vec2, beta, alpha);
  self.copy_(res);
  return self;
}

Tensor& mv_out_kernel(const Tensor& self, const Tensor& vec, Tensor& out) {
  return write_out(out, mv_kernel(self, vec));
}

Tensor& dot_out_kernel(const Tensor& self, const Tensor& tensor, Tensor& out) {
  return write_out(out, dot_kernel(self, tensor));
}

Tensor& outer_out_kernel(const Tensor& self, const Tensor& vec2, Tensor& out) {
  return write_out(out, outer_kernel(self, vec2));
}

Tensor ger_kernel(const Tensor& self, const Tensor& vec2) {
  return outer_kernel(self, vec2);
}

Tensor& ger_out_kernel(const Tensor& self, const Tensor& vec2, Tensor& out) {
  return write_out(out, outer_kernel(self, vec2));
}

Tensor inner_kernel(const Tensor& self, const Tensor& other) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, "inner(): tensors must be on the MPS device");
  }
  if (self.dim() == 0 || other.dim() == 0) {
    const DType out_dt = promoteTypes(self.dtype(), other.dtype());
    if (is_mps_gpu_complex_dtype(out_dt)) {
      Tensor a = self.dtype() == out_dt ? self : self.to(out_dt);
      Tensor b = other.dtype() == out_dt ? other : other.to(out_dt);
      const auto a_ri = complex_split_re_im(a);
      const auto b_ri = complex_split_re_im(b);
      Tensor re = a_ri.first.mul(b_ri.first).sub(a_ri.second.mul(b_ri.second));
      Tensor im = a_ri.first.mul(b_ri.second).add(a_ri.second.mul(b_ri.first));
      return complex_pack_re_im(re, im, out_dt);
    }
    return self.mul(other);
  }
  const int64_t n = self.size(-1);
  if (other.size(-1) != n) {
    TP_THROW(RuntimeError,
             "inner(): last dimension must match on both inputs (", n, " vs ",
             other.size(-1), ")");
  }
  const DType dt = promoteTypes(self.dtype(), other.dtype());
  Tensor a = (self.dtype() == dt) ? self : self.to(dt);
  Tensor b = (other.dtype() == dt) ? other : other.to(dt);
  if (a.dim() == 1 && b.dim() == 1) {
    return dot_kernel(a, b);
  }
  int64_t rows_a = 1;
  std::vector<int64_t> out_shape;
  for (int64_t d = 0; d + 1 < a.dim(); ++d) {
    rows_a *= a.size(d);
    out_shape.push_back(a.size(d));
  }
  int64_t rows_b = 1;
  for (int64_t d = 0; d + 1 < b.dim(); ++d) {
    rows_b *= b.size(d);
    out_shape.push_back(b.size(d));
  }
  Tensor a2 = materializeForGraph(a).reshape({rows_a, n});
  Tensor b2 = materializeForGraph(b).reshape({rows_b, n});
  Tensor prod = mm_kernel(a2, b2.transpose(0, 1));
  return prod.reshape(out_shape);
}

Tensor& inner_out_kernel(const Tensor& self, const Tensor& other, Tensor& out) {
  return write_out(out, inner_kernel(self, other));
}

Tensor kron_kernel(const Tensor& self, const Tensor& other) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, "kron(): tensors must be on the MPS device");
  }
  const int64_t maxdim = std::max(self.dim(), other.dim());
  const int64_t pad_self = maxdim - self.dim();
  const int64_t pad_other = maxdim - other.dim();
  std::vector<int64_t> a_shape(static_cast<size_t>(2 * maxdim));
  std::vector<int64_t> b_shape(static_cast<size_t>(2 * maxdim));
  std::vector<int64_t> result_shape(static_cast<size_t>(maxdim));
  for (int64_t i = 0; i < maxdim; ++i) {
    a_shape[static_cast<size_t>(2 * i)] =
        (i >= pad_self) ? self.size(i - pad_self) : 1;
    a_shape[static_cast<size_t>(2 * i + 1)] = 1;
    b_shape[static_cast<size_t>(2 * i)] = 1;
    b_shape[static_cast<size_t>(2 * i + 1)] =
        (i >= pad_other) ? other.size(i - pad_other) : 1;
    result_shape[static_cast<size_t>(i)] =
        a_shape[static_cast<size_t>(2 * i)] *
        b_shape[static_cast<size_t>(2 * i + 1)];
  }
  const DType dt = promoteTypes(self.dtype(), other.dtype());
  Tensor a = materializeForGraph(self.dtype() == dt ? self : self.to(dt))
                 .reshape(a_shape);
  Tensor b = materializeForGraph(other.dtype() == dt ? other : other.to(dt))
                 .reshape(b_shape);
  if (is_mps_gpu_complex_dtype(dt)) {
    const auto a_ri = complex_split_re_im(a);
    const auto b_ri = complex_split_re_im(b);
    Tensor re = a_ri.first.mul(b_ri.first).sub(a_ri.second.mul(b_ri.second));
    Tensor im = a_ri.first.mul(b_ri.second).add(a_ri.second.mul(b_ri.first));
    return complex_pack_re_im(re, im, dt).reshape(result_shape);
  }
  return a.mul(b).reshape(result_shape);
}

Tensor& kron_out_kernel(const Tensor& self, const Tensor& other, Tensor& out) {
  return write_out(out, kron_kernel(self, other));
}

Tensor _int_mm_kernel(const Tensor& self, const Tensor& mat2) {
  if (!self.device().is_mps() || !mat2.device().is_mps()) {
    TP_THROW(RuntimeError, "_int_mm(): tensors must be on the MPS device");
  }
  TP_CHECK(self.dim() == 2 && mat2.dim() == 2,
           "_int_mm: expected two 2-D matrices, got ", self.dim(), "-D and ",
           mat2.dim(), "-D");
  TP_CHECK(self.size(1) == mat2.size(0),
           "_int_mm: cannot multiply ", self.size(0), "x", self.size(1),
           " with ", mat2.size(0), "x", mat2.size(1));
  TP_CHECK(self.dtype() == DType::Int8 || self.dtype() == DType::UInt8,
           "_int_mm: left operand must be int8 or uint8");
  TP_CHECK(mat2.dtype() == DType::Int8,
           "_int_mm: right operand must be int8");
  const int64_t M = self.size(0);
  const int64_t K = self.size(1);
  const int64_t N = mat2.size(1);
  Tensor output = Tensor({M, N}, DType::Int32, self.device());
  if (output.numel() == 0) {
    return output;
  }
  if (K == 0) {
    fill_kernel(output, 0);
    return output;
  }
  Tensor a_c = materializeForGraph(self);
  Tensor b_c = materializeForGraph(mat2);
  const bool is_u8 = (self.dtype() == DType::UInt8);
  const uint64_t key = kKeyFamIntMM | (is_u8 ? 1ULL : 0ULL);
  MTLComputePipelineState_t pso = get_cached_blas_pso(key, [&]() {
    return std::string(is_u8 ? "int_mm_tiled_u8" : "int_mm_tiled_i8");
  });
  TP_CHECK(pso != nil, "Missing Metal int_mm_tiled kernel");

  HostIntMMParams params{};
  params.m = static_cast<uint32_t>(M);
  params.k = static_cast<uint32_t>(K);
  params.n = static_cast<uint32_t>(N);
  params.pad0 = 0u;
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  id<MTLBuffer> c_buf = mtlBufferOf(output);
  const NSUInteger gx = static_cast<NSUInteger>((N + 15) / 16);
  const NSUInteger gy = static_cast<NSUInteger>((M + 15) / 16);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:a_buf offset:0 atIndex:0];
      [encoder setBuffer:b_buf offset:0 atIndex:1];
      [encoder setBuffer:c_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
  });
  return output;
}

Tensor& _int_mm_out_kernel(const Tensor& self, const Tensor& mat2, Tensor& out) {
  TP_CHECK(out.dtype() == DType::Int32,
           "_int_mm: expected an int32 destination");
  return write_out(out, _int_mm_kernel(self, mat2));
}

namespace {

void dispatch_linear_combination_mps(const Tensor& input,
                                     const Tensor& coefficients,
                                     Tensor& output, bool accumulate) {
  TP_CHECK(input.device().is_mps() && coefficients.device().is_mps() &&
               output.device().is_mps(),
           "_compute_linear_combination: tensors must be on the MPS device");
  TP_CHECK(input.dim() > 0 && coefficients.dim() == 2,
           "_compute_linear_combination expects an input axis and a 2-D coefficient matrix");
  const int64_t n_out = coefficients.size(0);
  const int64_t n_in = coefficients.size(1);
  TP_CHECK(input.size(0) == n_in,
           "_compute_linear_combination: coefficient columns must match input.size(0)");
  TP_CHECK_TYPE(coefficients.dtype() == toRealValueType(input.dtype()) &&
                    output.dtype() == input.dtype(),
                "_compute_linear_combination received incompatible dtypes");
  TP_CHECK(output.dim() == input.dim() && output.size(0) == n_out,
           "_compute_linear_combination received an incompatible output shape");
  for (int64_t axis = 1; axis < input.dim(); ++axis) {
    TP_CHECK(output.size(axis) == input.size(axis),
             "_compute_linear_combination received an incompatible output shape");
  }
  if (output.numel() == 0 || n_in == 0) {
    return;
  }

  const int64_t inner = output.numel() / n_out;
  constexpr int64_t kU32Max = static_cast<int64_t>(0xFFFFFFFFu);
  TP_CHECK(inner <= kU32Max && n_out <= kU32Max && n_in <= kU32Max,
           "_compute_linear_combination: tensor dimensions exceed 32-bit Metal grid");

  uint64_t dt_key = 0;
  std::string suffix;
  switch (input.dtype()) {
    case DType::Float32:      dt_key = 1; suffix = "float"; break;
    case DType::Float16:      dt_key = 2; suffix = "half"; break;
    case DType::BFloat16:     dt_key = 3; suffix = "bfloat"; break;
    case DType::Int32:        dt_key = 4; suffix = "int"; break;
    case DType::Int64:        dt_key = 5; suffix = "long"; break;
    case DType::ComplexFloat: dt_key = 6; suffix = "complex_float"; break;
    case DType::ComplexHalf:  dt_key = 7; suffix = "complex_half"; break;
    default:
      TP_THROW(NotImplementedError,
               "_compute_linear_combination: unsupported dtype ",
               toString(input.dtype()), " on MPS");
  }

  MTLComputePipelineState_t pso = get_cached_blas_pso(
      kKeyFamLinearComb | dt_key,
      [&]() { return "compute_linear_combination_" + suffix; });
  TP_CHECK(pso != nil, "Missing Metal compute_linear_combination kernel");

  Tensor in_c = materializeForGraph(input);
  Tensor coeff_c = materializeForGraph(coefficients);
  const bool direct_out = output.is_contiguous() && output.storage_offset() == 0;
  Tensor out_work = direct_out ? output
                               : (accumulate ? materializeForGraph(output)
                                             : Tensor(static_cast<std::vector<int64_t>>(output.shape()),
                                                      output.dtype(), output.device()));

  HostLinearCombParams params{};
  params.n_out = static_cast<uint32_t>(n_out);
  params.n_in = static_cast<uint32_t>(n_in);
  params.accumulate = accumulate ? 1u : 0u;
  params.pad0 = 0u;
  params.inner = static_cast<uint64_t>(inner);

  id<MTLBuffer> in_buf = mtlBufferOf(in_c);
  id<MTLBuffer> coeff_buf = mtlBufferOf(coeff_c);
  id<MTLBuffer> out_buf = mtlBufferOf(out_work);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:in_buf offset:0 atIndex:0];
      [encoder setBuffer:coeff_buf offset:0 atIndex:1];
      [encoder setBuffer:out_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(inner),
                        static_cast<NSUInteger>(n_out), 1);
    }
  });
  if (!direct_out) {
    output.copy_(out_work);
  }
}

} // namespace

Tensor compute_linear_combination_kernel(const Tensor& input,
                                         const Tensor& coefficients) {
  if (input.dim() <= 0 || input.numel() == 0) {
    TP_THROW(RuntimeError, "Empty tensor not supported");
  }
  std::vector<int64_t> out_shape = static_cast<std::vector<int64_t>>(input.shape());
  out_shape[0] = coefficients.size(0);
  Tensor output = Tensor(out_shape, input.dtype(), input.device());
  dispatch_linear_combination_mps(input, coefficients, output,
                                  /*accumulate=*/false);
  return output;
}

Tensor& compute_linear_combination_out_kernel(const Tensor& input,
                                              const Tensor& coefficients,
                                              Tensor& output) {
  dispatch_linear_combination_mps(input, coefficients, output,
                                  /*accumulate=*/true);
  return output;
}

Tensor _trilinear_kernel(const Tensor& i1_, const Tensor& i2_, const Tensor& i3_,
                         const std::vector<int64_t>& expand1_,
                         const std::vector<int64_t>& expand2_,
                         const std::vector<int64_t>& expand3_,
                         const std::vector<int64_t>& sumdim_,
                         int64_t unroll_dim) {
  const int64_t total_dim = i1_.dim() + static_cast<int64_t>(expand1_.size());
  TP_CHECK(unroll_dim >= 0 && unroll_dim < total_dim,
           "unroll_dim must be in [0, ", total_dim - 1, "]");
  auto to_mask = [](const std::vector<int64_t>& dims, int64_t total) {
    std::vector<bool> mask(static_cast<size_t>(total), false);
    for (int64_t d : dims) {
      TP_CHECK(d >= 0 && d < total, "dimension list entry out of range");
      mask[static_cast<size_t>(d)] = true;
    }
    return mask;
  };
  const std::vector<bool> expand1 = to_mask(expand1_, total_dim);
  const std::vector<bool> expand2 = to_mask(expand2_, total_dim);
  const std::vector<bool> expand3 = to_mask(expand3_, total_dim);
  const std::vector<bool> sumdim = to_mask(sumdim_, total_dim);

  Tensor i1 = i1_;
  Tensor i2 = i2_;
  Tensor i3 = i3_;
  std::vector<int64_t> output_size;
  std::vector<int64_t> sum_dims_12, sum_dims_23;
  output_size.reserve(static_cast<size_t>(total_dim));
  int64_t unroll_size = -1;
  for (int64_t i = 0; i < total_dim; ++i) {
    int64_t s = 0;
    if (expand1[static_cast<size_t>(i)]) {
      i1 = i1.unsqueeze(i);
    } else {
      s = i1.size(i);
    }
    if (expand2[static_cast<size_t>(i)]) {
      i2 = i2.unsqueeze(i);
    } else {
      s = i2.size(i);
    }
    if (expand3[static_cast<size_t>(i)]) {
      i3 = i3.unsqueeze(i);
      if (sumdim[static_cast<size_t>(i)] && (i != unroll_dim)) {
        sum_dims_12.push_back(i);
      }
    } else {
      s = i3.size(i);
      if (sumdim[static_cast<size_t>(i)] && (i != unroll_dim)) {
        sum_dims_23.push_back(i);
      }
    }
    output_size.push_back(sumdim[static_cast<size_t>(i)] ? 1 : s);
    if (i == unroll_dim) {
      unroll_size = s;
    }
  }
  const int64_t slicemul1 = expand1[static_cast<size_t>(unroll_dim)] ? 0 : 1;
  const int64_t slicemul2 = expand2[static_cast<size_t>(unroll_dim)] ? 0 : 1;
  const int64_t slicemul3 = expand3[static_cast<size_t>(unroll_dim)] ? 0 : 1;

  Tensor output = tensorplay::tpx::ops::zeros(output_size, i1.dtype(), i1.device());
  if (i1.numel() != 0 && i2.numel() != 0 && i3.numel() != 0) {
    if (!sumdim[static_cast<size_t>(unroll_dim)]) {
      for (int64_t k = 0; k < unroll_size; ++k) {
        Tensor buf = sumproduct_pair_mps(
            i1.narrow(unroll_dim, k * slicemul1, 1),
            i2.narrow(unroll_dim, k * slicemul2, 1), sum_dims_12, true);
        buf = sumproduct_pair_mps(
            buf, i3.narrow(unroll_dim, k * slicemul3, 1), sum_dims_23, true);
        output.narrow(unroll_dim, k, 1).add_(buf);
      }
    } else {
      for (int64_t k = 0; k < unroll_size; ++k) {
        Tensor buf = sumproduct_pair_mps(
            i1.narrow(unroll_dim, k * slicemul1, 1),
            i2.narrow(unroll_dim, k * slicemul2, 1), sum_dims_12, true);
        buf = sumproduct_pair_mps(
            buf, i3.narrow(unroll_dim, k * slicemul3, 1), sum_dims_23, true);
        output.add_(buf);
      }
    }
  }
  std::vector<int64_t> keep;
  for (int64_t i = 0; i < output.dim(); ++i) {
    if (!sumdim[static_cast<size_t>(i)]) {
      keep.push_back(output.size(i));
    }
  }
  return output.reshape(keep);
}

Tensor& _trilinear_out_kernel(const Tensor& i1, const Tensor& i2,
                              const Tensor& i3,
                              const std::vector<int64_t>& expand1,
                              const std::vector<int64_t>& expand2,
                              const std::vector<int64_t>& expand3,
                              const std::vector<int64_t>& sumdim,
                              int64_t unroll_dim, Tensor& out) {
  return write_out(out, _trilinear_kernel(i1, i2, i3, expand1, expand2, expand3,
                                          sumdim, unroll_dim));
}

std::tuple<Tensor, Tensor, Tensor> _trilinear_backward_kernel(
    const Tensor& grad_out,
    const Tensor& i1, const Tensor& i2, const Tensor& i3,
    const std::vector<int64_t>& expand1,
    const std::vector<int64_t>& expand2,
    const std::vector<int64_t>& expand3,
    const std::vector<int64_t>& sumdim,
    const std::array<bool, 3>& grad_mask) {
  Tensor grad_i1, grad_i2, grad_i3;
  if (grad_mask[0]) {
    grad_i1 = _trilinear_kernel(grad_out, i2, i3, sumdim, expand2, expand3,
                                expand1, 1);
  }
  if (grad_mask[1]) {
    grad_i2 = _trilinear_kernel(i1, grad_out, i3, expand1, sumdim, expand3,
                                expand2, 1);
  }
  if (grad_mask[2]) {
    grad_i3 = _trilinear_kernel(i1, i2, grad_out, expand1, expand2, sumdim,
                                expand3, 1);
  }
  return std::make_tuple(std::move(grad_i1), std::move(grad_i2),
                         std::move(grad_i3));
}

Tensor _scaled_grouped_mm_kernel(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& offs,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& scale_result,
    std::optional<DType> out_dtype,
    bool /*use_fast_accum*/) {
  TP_CHECK_VALUE(!bias.has_value() || !bias->defined(),
                 "_scaled_grouped_mm: bias is not supported");
  TP_CHECK(self.device().is_mps() && mat2.device().is_mps() &&
               scale_a.device().is_mps() && scale_b.device().is_mps() &&
               (!scale_result.has_value() || !scale_result->defined() ||
                scale_result->device().is_mps()),
           "_scaled_grouped_mm: all tensors must reside on MPS");
  TP_CHECK_VALUE(isFloat8Type(self.dtype()) && isFloat8Type(mat2.dtype()),
                 "_scaled_grouped_mm: self and mat2 must be float8 types, got ",
                 toString(self.dtype()), " and ", toString(mat2.dtype()));
  TP_CHECK_VALUE(
      scale_a.dtype() == DType::Float32 && scale_b.dtype() == DType::Float32,
      "_scaled_grouped_mm: scale_a and scale_b must be float32");
  TP_CHECK_VALUE(self.dim() == 2 || self.dim() == 3,
                 "_scaled_grouped_mm: self must be 2D or 3D");
  TP_CHECK_VALUE(mat2.dim() == 2 || mat2.dim() == 3,
                 "_scaled_grouped_mm: mat2 must be 2D or 3D");
  const bool a_is_2d = (self.dim() == 2);
  const bool b_is_2d = (mat2.dim() == 2);
  TP_CHECK_VALUE((offs.has_value() && offs->defined()) == (a_is_2d || b_is_2d),
                 "_scaled_grouped_mm: offs must be provided iff at least one operand is 2D");

  const DType resolved_out_dtype = out_dtype.value_or(DType::BFloat16);
  TP_CHECK_VALUE(is_mpp_gemm_dtype(resolved_out_dtype),
                 "_scaled_grouped_mm: unsupported out_dtype ",
                 toString(resolved_out_dtype));

  Tensor a_f = decode_fp8_to_float_mps(self);
  Tensor b_f = decode_fp8_to_float_mps(mat2);
  Tensor acc;
  if (a_is_2d && !b_is_2d) {
    a_f = a_f.mul(reshape_left_scale_mps(scale_a, false, 1, self.size(0)));
    b_f = b_f.mul(reshape_right_scale_mps(scale_b, true, mat2.size(0), mat2.size(2)));
    acc = _grouped_mm_kernel(a_f, b_f, offs, std::nullopt, DType::Float32);
  } else if (!a_is_2d && b_is_2d) {
    a_f = a_f.mul(reshape_left_scale_mps(scale_a, true, self.size(0), self.size(1)));
    b_f = b_f.mul(reshape_right_scale_mps(scale_b, false, 1, mat2.size(1)));
    acc = _grouped_mm_kernel(a_f, b_f, offs, std::nullopt, DType::Float32);
  } else if (a_is_2d && b_is_2d) {
    const int64_t G = offs->size(0);
    Tensor sa = reshape_2d2d_scale_mps(scale_a, G, self.size(0), true);
    Tensor sb = reshape_2d2d_scale_mps(scale_b, G, mat2.size(1), false);
    acc = _grouped_mm_kernel(a_f, b_f, offs, std::nullopt, DType::Float32);
    acc = acc.mul(sa).mul(sb);
  } else {
    a_f = a_f.mul(reshape_left_scale_mps(scale_a, true, self.size(0), self.size(1)));
    b_f = b_f.mul(reshape_right_scale_mps(scale_b, true, mat2.size(0), mat2.size(2)));
    acc = _grouped_mm_kernel(a_f, b_f, std::nullopt, std::nullopt, DType::Float32);
  }
  if (scale_result.has_value() && scale_result->defined()) {
    acc = acc.mul(scale_result->reshape({}));
  }
  return acc.dtype() == resolved_out_dtype ? acc : acc.to(resolved_out_dtype);
}

// Native MPS F.linear: flattens leading batch dims and dispatches a single
// fused addmm_kernel (with zero-copy transposed weight view) when bias is
// present, avoiding a separate broadcast add dispatch + full output allocation.
Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias_opt) {
  if (!input.device().is_mps() || !weight.device().is_mps()) {
    TP_THROW(RuntimeError, "linear(): tensors must be on the MPS device");
  }
  const int64_t input_dim = input.dim();
  if (input_dim == 0 || weight.dim() == 0) {
    TP_THROW(RuntimeError,
             "both arguments to linear need to be at least 1D, but they are ",
             input_dim, "D and ", weight.dim(), "D");
  }
  if (weight.dim() != 2) {
    TP_THROW(RuntimeError,
             "linear(): weight must be 2D (out_features, in_features), got ",
             weight.dim(), "D");
  }
  const int64_t n = weight.size(0);
  const int64_t k = weight.size(1);
  if (input.size(input_dim - 1) != k) {
    TP_THROW(RuntimeError, "mat1 and mat2 shapes cannot be multiplied (",
             input.size(input_dim - 1), " and ", k, ")");
  }

  const auto in_sizes = input.sizes();
  int64_t flat_m = 1;
  for (int64_t i = 0; i < input_dim - 1; ++i) {
    flat_m *= in_sizes[i];
  }

  // Zero-transpose direct fast path for contiguous linear inputs/weights:
  // skips weight.transpose(0, 1) dispatch, reshape views, and addmm_kernel
  // wrapper allocations on the common 1D/2D/3D nn.Linear hot path.
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const DType dt = input.dtype();
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (is_mpp_gemm_dtype(dt) && weight.dtype() == dt &&
      input.is_contiguous() && weight.is_contiguous() &&
      flat_m > 0 && n > 0 && k > 0 &&
      flat_m <= kInt32Max && n <= kInt32Max && k <= kInt32Max &&
      (!has_bias ||
       (bias_opt->dtype() == dt && bias_opt->is_contiguous() &&
        bias_opt->dim() == 1 && bias_opt->size(0) == n))) {
    void* raw_in = getMTLBufferFromPointer(input.impl()->storage().data());
    void* raw_w = getMTLBufferFromPointer(weight.impl()->storage().data());
    void* raw_b = has_bias
        ? getMTLBufferFromPointer(bias_opt->impl()->storage().data())
        : nullptr;
    if (raw_in && raw_w && (!has_bias || raw_b)) {
      std::vector<int64_t> out_shape;
      if (input_dim == 1) {
        out_shape = {n};
      } else if (input_dim == 2) {
        out_shape = {flat_m, n};
      } else {
        out_shape.assign(in_sizes.begin(), in_sizes.end());
        out_shape.back() = n;
      }
      Tensor output = Tensor(out_shape, dt, input.device());
      const size_t elem_bytes = static_cast<size_t>(input.itemsize());
      const NSUInteger in_off =
          static_cast<NSUInteger>(input.storage_offset()) * elem_bytes;
      const NSUInteger w_off =
          static_cast<NSUInteger>(weight.storage_offset()) * elem_bytes;
      id<MTLBuffer> in_buf = (__bridge id<MTLBuffer>)raw_in;
      id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)raw_w;
      id<MTLBuffer> c_buf = mtlBufferOf(output);
      const bool ok = has_bias
          ? dispatch_mpp_addmm_raw(
                dt, in_buf, in_off, static_cast<uint32_t>(k),
                w_buf, w_off, /*tb=*/true, static_cast<uint32_t>(k),
                (__bridge id<MTLBuffer>)raw_b,
                static_cast<NSUInteger>(bias_opt->storage_offset()) * elem_bytes,
                /*bias_rs=*/0u, /*bias_cs=*/1u, 1.0f, 1.0f,
                c_buf, 0, flat_m, k, n)
          : dispatch_mpp_gemm_raw(
                dt, in_buf, in_off, /*ta=*/false, static_cast<uint32_t>(k), 0,
                w_buf, w_off, /*tb=*/true, static_cast<uint32_t>(k), 0,
                c_buf, 0, static_cast<uint32_t>(n), 0,
                flat_m, k, n, 1);
      if (ok) {
        return output;
      }
    }
  }

  Tensor wt = weight.transpose(0, 1);
  Tensor in2 = (input_dim == 1)
                   ? (input.is_contiguous() ? input : materializeForGraph(input))
                         .reshape({1, k})
                   : (input_dim == 2
                          ? input
                          : (input.is_contiguous() ? input
                                                   : materializeForGraph(input))
                                .reshape({flat_m, k}));
  Tensor out2;
  if (bias_opt.has_value() && bias_opt->defined()) {
    out2 = addmm_kernel(*bias_opt, in2, wt, Scalar(1), Scalar(1));
  } else {
    out2 = mm_kernel(in2, wt);
  }
  if (input_dim == 1) {
    return out2.reshape({n});
  }
  if (input_dim == 2) {
    return out2;
  }
  std::vector<int64_t> out_shape(in_sizes.begin(), in_sizes.end());
  out_shape.back() = n;
  return out2.reshape(out_shape);
}

TENSORPLAY_LIBRARY_IMPL(MPS, BlasKernels) {
  m.impl("mm", mm_kernel);
  m.impl("mm.out", mm_out_kernel);
  m.impl("matmul", matmul_kernel);
  m.impl("matmul.out", matmul_out_kernel);
  m.impl("matmul_backward_self", matmul_backward_self_kernel);
  m.impl("matmul_backward_other", matmul_backward_other_kernel);
  m.impl("bmm", bmm_kernel);
  m.impl("bmm.out", bmm_out_kernel);
  m.impl("addmm", addmm_kernel);
  m.impl("addmm.out", addmm_out_kernel);
  m.impl("addmm_", addmm_inplace_kernel);
  m.impl("baddbmm", baddbmm_kernel);
  m.impl("baddbmm.out", baddbmm_out_kernel);
  m.impl("baddbmm_", baddbmm_inplace_kernel);
  m.impl("addbmm", addbmm_kernel);
  m.impl("addbmm.out", addbmm_out_kernel);
  m.impl("addbmm_", addbmm_inplace_kernel);
  m.impl("addmv", addmv_kernel);
  m.impl("addmv.out", addmv_out_kernel);
  m.impl("addmv_", addmv_inplace_kernel);
  m.impl("addr", addr_kernel);
  m.impl("addr.out", addr_out_kernel);
  m.impl("addr_", addr_inplace_kernel);
  m.impl("linear", linear_kernel);
  m.impl("mv", mv_kernel);
  m.impl("mv.out", mv_out_kernel);
  m.impl("dot", dot_kernel);
  m.impl("dot.out", dot_out_kernel);
  m.impl("outer", outer_kernel);
  m.impl("outer.out", outer_out_kernel);
  m.impl("ger", ger_kernel);
  m.impl("ger.out", ger_out_kernel);
  m.impl("inner", inner_kernel);
  m.impl("inner.out", inner_out_kernel);
  m.impl("kron", kron_kernel);
  m.impl("kron.out", kron_out_kernel);
  m.impl("_int_mm", _int_mm_kernel);
  m.impl("_int_mm.out", _int_mm_out_kernel);
  m.impl("_compute_linear_combination", compute_linear_combination_kernel);
  m.impl("_compute_linear_combination.out", compute_linear_combination_out_kernel);
  m.impl("_trilinear", _trilinear_kernel);
  m.impl("_trilinear.out", _trilinear_out_kernel);
  m.impl("_trilinear_backward", _trilinear_backward_kernel);
  m.impl("_mm_plus_mm", mm_plus_mm_kernel);
  m.impl("_mm_plus_mm.out", mm_plus_mm_out_kernel);
  m.impl("grouped_mm", grouped_mm_kernel);
  m.impl("_grouped_mm", _grouped_mm_kernel);
  m.impl("_scaled_grouped_mm", _scaled_grouped_mm_kernel);
}

} // namespace mps
} // namespace tensorplay
