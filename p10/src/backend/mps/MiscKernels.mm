#include "Tensor.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Context.h"
#include "GradMode.h"
#include "GatedDeltaKernels.h"
#include "TypePromotion.h"
#include "DTypeNames.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/OperationUtils.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace ops = tpx::ops;

namespace {

struct MpsNoGradGuard {
  bool prev;
  MpsNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~MpsNoGradGuard() {
    GradMode::set_enabled(prev);
  }
};

bool is_mps_float_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

id<MTLBuffer> buf_of(const Tensor& t) {
  void* b = getMTLBufferFromPointer(t.data_ptr());
  if (!b) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  return (__bridge id<MTLBuffer>)b;
}

std::pair<id<MTLBuffer>, NSUInteger> buf_and_offset(const Tensor& t) {
  const NSUInteger byte_offset =
      static_cast<NSUInteger>(t.storage_offset()) *
      static_cast<NSUInteger>(t.itemsize());
  void* b = getMTLBufferFromPointer(t.impl()->storage().data());
  if (!b && byte_offset == 0) {
    b = getMTLBufferFromPointer(t.data_ptr());
  }
  if (!b) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  return {(__bridge id<MTLBuffer>)b, byte_offset};
}

struct GdnStateParamsHost {
  uint32_t BH;
  uint32_t num_chunks;
  uint32_t chunk_idx;
  uint32_t state_elems;
};

struct RopeInterleavedParamsHost {
  uint32_t query_pairs;
  uint32_t key_pairs;
  uint32_t half_dim;
  uint32_t tokens;
  uint32_t query_heads;
  uint32_t key_heads;
  uint32_t table_rows;
  uint32_t position_offset;
  uint64_t q_batch_stride;
  uint64_t q_head_stride;
  uint64_t q_token_stride;
  uint64_t qo_batch_stride;
  uint64_t qo_head_stride;
  uint64_t qo_token_stride;
  uint64_t k_batch_stride;
  uint64_t k_head_stride;
  uint64_t k_token_stride;
  uint64_t ko_batch_stride;
  uint64_t ko_head_stride;
  uint64_t ko_token_stride;
};

struct RopeNeoxParamsHost {
  uint32_t pairs;
  uint32_t half_dim;
  uint32_t tokens;
  uint32_t heads;
  uint32_t negate_sin;
  uint32_t pad;
  uint64_t in_batch_stride;
  uint64_t in_head_stride;
  uint64_t in_token_stride;
  uint64_t out_batch_stride;
  uint64_t out_head_stride;
  uint64_t out_token_stride;
  uint64_t tbl_batch_stride;
  uint64_t tbl_token_stride;
};

struct RopeNeox3DParamsHost {
  uint32_t d_groups;
  uint32_t half_dim;
  uint32_t tokens;
  uint32_t batch_size;
  uint32_t heads;
  uint32_t head_groups;
  uint32_t heads_per_thr;
  uint32_t negate_sin;
  uint64_t in_batch_stride;
  uint64_t in_head_stride;
  uint64_t in_token_stride;
  uint64_t out_batch_stride;
  uint64_t out_head_stride;
  uint64_t out_token_stride;
  uint64_t tbl_batch_stride;
  uint64_t tbl_token_stride;
};

struct RopeNeoxQKParamsHost {
  uint32_t q_pairs;
  uint32_t k_pairs;
  uint32_t half_dim;
  uint32_t tokens;
  uint32_t q_heads;
  uint32_t k_heads;
  uint32_t negate_sin;
  uint32_t pad;
  uint64_t q_batch_stride;
  uint64_t q_head_stride;
  uint64_t q_token_stride;
  uint64_t qo_batch_stride;
  uint64_t qo_head_stride;
  uint64_t qo_token_stride;
  uint64_t k_batch_stride;
  uint64_t k_head_stride;
  uint64_t k_token_stride;
  uint64_t ko_batch_stride;
  uint64_t ko_head_stride;
  uint64_t ko_token_stride;
  uint64_t tbl_batch_stride;
  uint64_t tbl_token_stride;
};

struct RopeNeoxQK3DParamsHost {
  uint32_t d_groups;
  uint32_t half_dim;
  uint32_t tokens;
  uint32_t batch_size;
  uint32_t q_heads;
  uint32_t k_heads;
  uint32_t q_head_groups;
  uint32_t total_hg;
  uint32_t heads_per_thr;
  uint32_t negate_sin;
  uint64_t q_batch_stride;
  uint64_t q_head_stride;
  uint64_t q_token_stride;
  uint64_t qo_batch_stride;
  uint64_t qo_head_stride;
  uint64_t qo_token_stride;
  uint64_t k_batch_stride;
  uint64_t k_head_stride;
  uint64_t k_token_stride;
  uint64_t ko_batch_stride;
  uint64_t ko_head_stride;
  uint64_t ko_token_stride;
  uint64_t tbl_batch_stride;
  uint64_t tbl_token_stride;
};

struct SiluAndMul2DParamsHost {
  uint32_t rows;
  uint32_t half_width;
  uint32_t vec_cols;
  uint32_t pad;
};

static_assert(sizeof(RopeNeox3DParamsHost) == 96,
              "RopeNeox3DParamsHost ABI mismatch");
static_assert(sizeof(RopeNeoxQK3DParamsHost) == 152,
              "RopeNeoxQK3DParamsHost ABI mismatch");
static_assert(sizeof(SiluAndMul2DParamsHost) == 16,
              "SiluAndMul2DParamsHost ABI mismatch");

struct KvCacheUpdateParamsHost {
  uint32_t B;
  uint32_t Hkv;
  uint32_t T_new;
  uint32_t MaxT;
  uint32_t D;
  uint32_t per_batch;
  uint64_t k_s0;
  uint64_t k_s1;
  uint64_t k_s2;
  uint64_t v_s0;
  uint64_t v_s1;
  uint64_t v_s2;
};

struct GdnConv1dStepParamsHost {
  uint32_t B;
  uint32_t C;
  uint32_t K;
  uint32_t w_kind;
  uint32_t has_bias;
  uint32_t b_kind;
  uint32_t mask_kind;
  uint32_t pad;
};

struct GdnDecodeStepParamsHost {
  uint32_t H_k;
  uint32_t H_v;
  uint32_t key_repeat;
  uint32_t D_k;
  uint32_t D_v;
  uint32_t a_kind;
  uint32_t b_kind;
  uint32_t A_log_kind;
  uint32_t dt_bias_kind;
  uint32_t norm_w_kind;
  uint32_t mask_kind;
  uint32_t output_gate_sigmoid;
  float scale;
  float eps;
};

uint32_t gdn_float_kind_mps(DType dt, const char* label) {
  if (dt == DType::Float32) return 0u;
  if (dt == DType::Float16) return 1u;
  if (dt == DType::BFloat16) return 2u;
  TP_THROW(RuntimeError, std::string(label) + ": expected fp32/fp16/bf16");
}

uint32_t gdn_mask_kind_mps(const std::optional<Tensor>& active_mask,
                           Tensor& holder, int64_t B, const char* label) {
  if (!active_mask.has_value() || !active_mask->defined()) {
    return 0u;
  }
  TP_CHECK(active_mask->device().is_mps() && active_mask->numel() == B,
           std::string(label) + ": active_mask must be an MPS tensor with B elements");
  holder = materializeForGraph(*active_mask);
  switch (holder.dtype()) {
    case DType::Bool: return 1u;
    case DType::Int32: return 2u;
    case DType::Int64: return 3u;
    case DType::Float32: return 4u;
    case DType::Float16: return 5u;
    case DType::BFloat16: return 6u;
    default:
      TP_THROW(RuntimeError, std::string(label) + ": unsupported active_mask dtype");
  }
}

struct Upsample2dParamsHost {
  uint32_t NC;
  uint32_t in_H;
  uint32_t in_W;
  uint32_t out_H;
  uint32_t out_W;
  uint32_t align_corners;
  float scale_h;
  float scale_w;
};

struct GridSampler2dParamsHost {
  uint32_t N;
  uint32_t C;
  uint32_t in_H;
  uint32_t in_W;
  uint32_t out_H;
  uint32_t out_W;
  uint32_t interpolation_mode;
  uint32_t padding_mode;
  uint32_t align_corners;
  uint32_t pad;
};

struct GridSampler2dBwdParamsHost {
  uint32_t N;
  uint32_t C;
  uint32_t in_H;
  uint32_t in_W;
  uint32_t out_H;
  uint32_t out_W;
  uint32_t interpolation_mode;
  uint32_t padding_mode;
  uint32_t align_corners;
  uint32_t need_gi;
  uint32_t need_gg;
  uint32_t pad;
};

float compute_area_pixel_scale(int64_t in_size, int64_t out_size,
                               bool align_corners,
                               std::optional<double> scale) {
  if (align_corners) {
    if (out_size > 1) {
      return static_cast<float>(in_size - 1) / static_cast<float>(out_size - 1);
    }
    return 0.0f;
  }
  if (scale.has_value() && *scale > 0.0) {
    return static_cast<float>(1.0 / *scale);
  }
  return static_cast<float>(in_size) / static_cast<float>(out_size);
}

void launch_gdn_state_scale(const Tensor& src, Tensor& dst,
                            const Tensor& last_exp, int64_t BH, int64_t NC,
                            int64_t chunk_idx, int64_t state_elems) {
  const int64_t total = BH * state_elems;
  if (total <= 0) {
    return;
  }
  Tensor src_c = materializeForGraph(src);
  Tensor le_c = materializeForGraph(last_exp);
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_state_scale");
  GdnStateParamsHost params{static_cast<uint32_t>(BH),
                            static_cast<uint32_t>(NC),
                            static_cast<uint32_t>(chunk_idx),
                            static_cast<uint32_t>(state_elems)};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(src_c) offset:0 atIndex:0];
      [enc setBuffer:buf_of(dst) offset:0 atIndex:1];
      [enc setBuffer:buf_of(le_c) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
}

void launch_gdn_state_dot(const Tensor& d_state, const Tensor& state_c,
                          Tensor& grad_last_exp, int64_t BH, int64_t NC,
                          int64_t chunk_idx, int64_t state_elems) {
  if (BH <= 0) {
    return;
  }
  Tensor ds_c = materializeForGraph(d_state);
  Tensor sc_c = materializeForGraph(state_c);
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_state_dot");
  GdnStateParamsHost params{static_cast<uint32_t>(BH),
                            static_cast<uint32_t>(NC),
                            static_cast<uint32_t>(chunk_idx),
                            static_cast<uint32_t>(state_elems)};
  const uint32_t tptg = std::min<uint32_t>(
      256u, static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(ds_c) offset:0 atIndex:0];
      [enc setBuffer:buf_of(sc_c) offset:0 atIndex:1];
      [enc setBuffer:buf_of(grad_last_exp) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(BH), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
}

} // namespace

// ---------------------------------------------------------------------------
// logsumexp
// ---------------------------------------------------------------------------

Tensor logsumexp_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                         bool keepdim) {
  const bool integral = isIntegralType(self.dtype(), true);
  if (!isFloatingType(self.dtype()) && !integral) {
    TP_THROW(RuntimeError, "logsumexp(): Expected floating point type, got ",
             scalarTypeName(self.dtype()));
  }
  const DType out_dtype =
      integral ? globalContext().defaultDType() : self.dtype();
  Tensor x = integral ? self.to(out_dtype) : self;

  std::vector<int64_t> reduced_dims = dim;
  if (reduced_dims.empty()) {
    for (int64_t i = 0; i < self.dim(); ++i) {
      reduced_dims.push_back(i);
    }
  }
  const int64_t nd = self.dim();
  for (int64_t& d : reduced_dims) {
    if (d < 0) d += nd;
  }
  if (reduced_dims.size() == 1 && reduced_dims[0] == nd - 1) {
    std::vector<int64_t> out_shape =
        static_cast<std::vector<int64_t>>(x.shape());
    if (keepdim) {
      out_shape.back() = 1;
    } else {
      out_shape.pop_back();
    }
    if (auto fused = logsumexpRowShader(x, out_shape)) {
      return *fused;
    }
  }

  Tensor m = Tensor::amax(x, dim, true);
  Tensor shifted = x - m;
  Tensor s = shifted.exp().sum(dim, true);
  Tensor result = s.log() + m;
  if (out_dtype != result.dtype()) {
    result = result.to(out_dtype);
  }
  const double inf = std::numeric_limits<double>::infinity();
  Tensor inf_mask = m.abs().eq(Scalar(inf));
  result = Tensor::where(inf_mask, m, result);
  if (!keepdim) {
    result = result.squeeze(reduced_dims);
  }
  return result;
}

// ---------------------------------------------------------------------------
// norm / norm.dim / equal / item
// ---------------------------------------------------------------------------

Tensor norm_kernel(const Tensor& self, double p) {
  if (p == std::numeric_limits<double>::infinity()) {
    return self.abs().max();
  }
  if (p == -std::numeric_limits<double>::infinity()) {
    return self.abs().min();
  }
  if (p == 2.0) {
    if (auto squares = chunkedRowSquareSumShader(self, {})) {
      return squares->pow(Scalar(0.5));
    }
  }
  return self.abs().pow(Scalar(p)).sum().pow(Scalar(1.0 / p));
}

Tensor norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                       double p, bool keepdim) {
  if (p == std::numeric_limits<double>::infinity()) {
    return Tensor::amax(self.abs(), dim, keepdim);
  }
  if (p == -std::numeric_limits<double>::infinity()) {
    return Tensor::amin(self.abs(), dim, keepdim);
  }
  return self.abs().pow(Scalar(p)).sum(dim, keepdim).pow(Scalar(1.0 / p));
}

bool equal_kernel(const Tensor& self, const Tensor& src) {
  if (self.sizes() != src.sizes()) {
    return false;
  }
  if (self.numel() == 0) {
    return true;
  }
  return ops::item(ops::all(ops::eq(self, src))).to<bool>();
}

Scalar item_mps(const Tensor& self) {
  if (self.numel() != 1) {
    TP_THROW(ValueError, "item() only supported for 1-element tensors");
  }
  const auto& impl = self.unsafeGetTensorImpl();
  if (impl && !impl->is_sparse() && impl->quantizer() == nullptr) {
    void* raw = impl->storage().data();
    void* buf_ptr = raw ? getMTLBufferFromPointer(raw) : nullptr;
    if (buf_ptr != nullptr) {
      id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
      if ([buf storageMode] == MTLStorageModeShared) {
        MPSGuard device_guard(self.device());
        MPSStream* stream = getCurrentMPSStream();
        if (stream->isCapturing() || stream->hasPendingWork()) {
          synchronizeHostAccess();
        }
        switch (impl->dtype()) {
          case DType::Float32:
            return Scalar(static_cast<double>(*impl->data<float>()));
          case DType::Float64:
            return Scalar(*impl->data<double>());
          case DType::Float16:
            return Scalar(static_cast<float>(*impl->data<Half>()));
          case DType::BFloat16:
            return Scalar(static_cast<float>(*impl->data<BFloat16>()));
          case DType::Int8:
            return Scalar(static_cast<int64_t>(*impl->data<int8_t>()));
          case DType::Int16:
            return Scalar(static_cast<int64_t>(*impl->data<int16_t>()));
          case DType::Int32:
            return Scalar(static_cast<int64_t>(*impl->data<int32_t>()));
          case DType::Int64:
            return Scalar(*impl->data<int64_t>());
          case DType::UInt8:
            return Scalar(static_cast<uint64_t>(*impl->data<uint8_t>()));
          case DType::UInt16:
            return Scalar(static_cast<uint64_t>(*impl->data<uint16_t>()));
          case DType::UInt32:
            return Scalar(static_cast<uint64_t>(*impl->data<uint32_t>()));
          case DType::UInt64:
            return Scalar(*impl->data<uint64_t>());
          case DType::Bool:
            return Scalar(static_cast<bool>(*impl->data<bool>()));
          case DType::ComplexFloat:
            return Scalar(*impl->data<complex<float>>());
          case DType::ComplexDouble:
            return Scalar(*impl->data<complex<double>>());
          default:
            break;
        }
      }
    }
  }
  const Tensor host = self.to(Device(DeviceType::CPU));
  return host.item();
}

Tensor conj_mps(const Tensor& self) {
  if (isComplexType(self.dtype())) {
    return ops::conj_physical(self);
  }
  const TensorImpl* impl = self.unsafeGetTensorImpl().get();
  auto view_impl = make_intrusive<TensorImpl>(*impl);
  view_impl->set_is_view(true);
  view_impl->share_version_counter(*impl);
  return Tensor(std::move(view_impl));
}

void foreach_copy_inplace_mps(std::vector<Tensor> self,
                              const std::vector<Tensor>& src,
                              bool non_blocking) {
  TP_CHECK(self.size() == src.size(),
           "_foreach_copy_: expected equal-length tensor lists (got ",
           self.size(), " and ", src.size(), ")");
  for (size_t i = 0; i < self.size(); ++i) {
    self[i].copy_(src[i], non_blocking);
  }
}

// ---------------------------------------------------------------------------
// GatedDeltaNet (all 6 _gdn_* native Metal kernels)
// ---------------------------------------------------------------------------

Tensor gdn_chunk_decay_fwd_mps(const Tensor& g) {
  MpsNoGradGuard no_grad;
  TP_CHECK(g.device().is_mps() && g.dtype() == DType::Float32 && g.dim() >= 1,
           "_gdn_chunk_decay: expected MPS float32 tensor with dim >= 1");
  const int64_t C = g.size(-1);
  TP_CHECK(C > 0 && C <= 128,
           "_gdn_chunk_decay: chunk size must be in [1, 128]");
  Tensor gc = materializeForGraph(g);
  const int64_t num_mats = gc.numel() / C;
  const auto gc_shape = gc.shape();
  std::vector<int64_t> out_shape(gc_shape.begin(), gc_shape.end());
  out_shape.push_back(C);
  Tensor decay = Tensor::empty(out_shape, DType::Float32, gc.device());
  if (num_mats == 0) {
    return decay;
  }
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_chunk_decay_fwd");
  const uint32_t nm = static_cast<uint32_t>(num_mats);
  const uint32_t cu = static_cast<uint32_t>(C);
  const uint32_t tptg = std::min<uint32_t>(
      (C * C <= 64) ? 64u : ((C * C <= 128) ? 128u : 256u),
      static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(gc) offset:0 atIndex:0];
      [enc setBuffer:buf_of(decay) offset:0 atIndex:1];
      [enc setBytes:&nm length:sizeof(nm) atIndex:2];
      [enc setBytes:&cu length:sizeof(cu) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(nm, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
  return decay;
}

Tensor gdn_chunk_decay_bwd_mps(const Tensor& grad_decay, const Tensor& decay,
                               const Tensor& g) {
  MpsNoGradGuard no_grad;
  TP_CHECK(g.device().is_mps() && g.dtype() == DType::Float32,
           "_gdn_chunk_decay_backward: expected MPS float32 tensors");
  const int64_t C = g.size(-1);
  TP_CHECK(C > 0 && C <= 128,
           "_gdn_chunk_decay_backward: chunk size must be in [1, 128]");
  Tensor gc = materializeForGraph(g);
  Tensor dc = materializeForGraph(decay);
  Tensor gdc = materializeForGraph(grad_decay);
  const int64_t num_mats = gc.numel() / C;
  const auto gc_shape = gc.shape();
  Tensor grad_g = Tensor::empty(
      std::vector<int64_t>(gc_shape.begin(), gc_shape.end()), DType::Float32,
      gc.device());
  if (num_mats == 0) {
    return grad_g;
  }
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_chunk_decay_bwd");
  const uint32_t nm = static_cast<uint32_t>(num_mats);
  const uint32_t cu = static_cast<uint32_t>(C);
  const uint32_t tptg = (C <= 64) ? 64u : 128u;
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(gdc) offset:0 atIndex:0];
      [enc setBuffer:buf_of(dc) offset:0 atIndex:1];
      [enc setBuffer:buf_of(gc) offset:0 atIndex:2];
      [enc setBuffer:buf_of(grad_g) offset:0 atIndex:3];
      [enc setBytes:&nm length:sizeof(nm) atIndex:4];
      [enc setBytes:&cu length:sizeof(cu) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(nm, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
  return grad_g;
}

Tensor gdn_unit_lower_tri_inv_fwd_mps(const Tensor& strict_lower) {
  MpsNoGradGuard no_grad;
  TP_CHECK(strict_lower.device().is_mps() &&
               strict_lower.dtype() == DType::Float32 &&
               strict_lower.dim() >= 2,
           "_gdn_unit_lower_tri_inv: expected MPS float32 tensor with dim >= 2");
  const int64_t C = strict_lower.size(-1);
  TP_CHECK(strict_lower.size(-2) == C && C > 0 && C <= 64,
           "_gdn_unit_lower_tri_inv: last two dims must be square with C in [1, 64]");
  Tensor in_c = materializeForGraph(strict_lower);
  const int64_t num_mats = in_c.numel() / (C * C);
  const auto in_shape = in_c.shape();
  Tensor out = Tensor::empty(
      std::vector<int64_t>(in_shape.begin(), in_shape.end()), DType::Float32,
      in_c.device());
  if (num_mats == 0) {
    return out;
  }
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_unit_lower_tri_inv_fwd");
  const uint32_t nm = static_cast<uint32_t>(num_mats);
  const uint32_t cu = static_cast<uint32_t>(C);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:0];
      [enc setBuffer:buf_of(out) offset:0 atIndex:1];
      [enc setBytes:&nm length:sizeof(nm) atIndex:2];
      [enc setBytes:&cu length:sizeof(cu) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(nm, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
  });
  return out;
}

Tensor gdn_unit_lower_tri_inv_bwd_mps(const Tensor& grad_inv,
                                      const Tensor& inv) {
  MpsNoGradGuard no_grad;
  TP_CHECK(inv.device().is_mps() && inv.dtype() == DType::Float32 &&
               inv.dim() >= 2,
           "_gdn_unit_lower_tri_inv_backward: expected MPS float32 tensor with dim >= 2");
  const int64_t C = inv.size(-1);
  TP_CHECK(inv.size(-2) == C && C > 0 && C <= 64,
           "_gdn_unit_lower_tri_inv_backward: last two dims must be square with C in [1, 64]");
  Tensor inv_c = materializeForGraph(inv);
  Tensor ginv_c = materializeForGraph(grad_inv);
  const int64_t num_mats = inv_c.numel() / (C * C);
  const auto inv_shape = inv_c.shape();
  if (num_mats == 0) {
    return Tensor::empty(
        std::vector<int64_t>(inv_shape.begin(), inv_shape.end()),
        DType::Float32, inv_c.device());
  }
  // dL = tril((A^T @ dA) @ A^T, diagonal=-1)
  Tensor inv_3d = inv_c.reshape({num_mats, C, C});
  Tensor ginv_3d = ginv_c.reshape({num_mats, C, C});
  Tensor inv_t = inv_3d.transpose(1, 2).contiguous();
  Tensor tmp = ops::bmm(inv_t, ginv_3d);
  Tensor gl = ops::bmm(tmp, inv_t).reshape(
      std::vector<int64_t>(inv_shape.begin(), inv_shape.end()));
  gl = materializeForGraph(gl);

  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_mask_strict_lower_inplace");
  const uint32_t nm = static_cast<uint32_t>(num_mats);
  const uint32_t cu = static_cast<uint32_t>(C);
  const uint32_t tptg = (C * C <= 64) ? 64u : ((C * C <= 128) ? 128u : 256u);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(gl) offset:0 atIndex:0];
      [enc setBytes:&nm length:sizeof(nm) atIndex:1];
      [enc setBytes:&cu length:sizeof(cu) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(nm, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
  return gl;
}

std::tuple<Tensor, Tensor, Tensor, Tensor> gdn_chunk_scan_fwd_mps(
    const Tensor& value, const Tensor& k_cumdecay, const Tensor& q_scaled,
    const Tensor& attn_all, const Tensor& last_exp, const Tensor& k_decay_t,
    const Tensor& initial_state) {
  MpsNoGradGuard no_grad;
  const DType mat_dtype = value.dtype();
  TP_CHECK(value.device().is_mps() && is_mps_float_dtype(mat_dtype) &&
               value.dim() == 4,
           "_gdn_chunk_scan: value must be 4D MPS fp32/bf16/fp16 [BH, NC, C, Dv]");
  TP_CHECK(k_cumdecay.dtype() == mat_dtype && q_scaled.dtype() == mat_dtype &&
               attn_all.dtype() == mat_dtype && k_decay_t.dtype() == mat_dtype &&
               last_exp.dtype() == DType::Float32 &&
               initial_state.dtype() == DType::Float32,
           "_gdn_chunk_scan: dtype mismatch");

  Tensor val_c = materializeForGraph(value);
  Tensor kc_c = materializeForGraph(k_cumdecay);
  Tensor qs_c = materializeForGraph(q_scaled);
  Tensor att_c = materializeForGraph(attn_all);
  Tensor le_c = materializeForGraph(last_exp);
  Tensor kd_c = materializeForGraph(k_decay_t);
  Tensor st0_c = materializeForGraph(initial_state);

  const int64_t BH = val_c.size(0);
  const int64_t NC = val_c.size(1);
  const int64_t C = val_c.size(2);
  const int64_t Dv = val_c.size(3);
  const int64_t Dk = kc_c.size(3);
  const int64_t state_elems = Dk * Dv;

  Tensor states_hist =
      Tensor::empty({NC + 1, BH, Dk, Dv}, DType::Float32, val_c.device());
  Tensor st_cur = Tensor::empty({BH, Dk, Dv}, DType::Float32, val_c.device());
  st_cur.copy_(st0_c);
  states_hist.select(0, 0).copy_(st_cur);

  Tensor v_new_all = Tensor::empty({BH, NC, C, Dv}, mat_dtype, val_c.device());
  Tensor out = Tensor::empty({BH, NC, C, Dv}, mat_dtype, val_c.device());
  Tensor st_scaled = Tensor::empty({BH, Dk, Dv}, DType::Float32, val_c.device());

  const bool low_prec = (mat_dtype != DType::Float32);
  for (int64_t c = 0; c < NC; ++c) {
    Tensor val_s = val_c.select(1, c).contiguous();
    Tensor kc_s = kc_c.select(1, c).contiguous();
    Tensor qs_s = qs_c.select(1, c).contiguous();
    Tensor kd_s = kd_c.select(1, c).contiguous();

    Tensor st_gemm = low_prec ? st_cur.to(mat_dtype) : st_cur;
    Tensor v_new_c = ops::sub(val_s, ops::bmm(kc_s, st_gemm), Scalar(1));
    Tensor out_c = ops::bmm(qs_s, st_gemm);
    v_new_all.select(1, c).copy_(v_new_c);
    out.select(1, c).copy_(out_c);

    launch_gdn_state_scale(st_cur, st_scaled, le_c, BH, NC, c, state_elems);
    Tensor delta_s = ops::bmm(kd_s, v_new_c);
    if (low_prec) {
      delta_s = delta_s.to(DType::Float32);
    }
    st_cur = ops::add(st_scaled, delta_s, Scalar(1));
    states_hist.select(0, c + 1).copy_(st_cur);
  }

  const int64_t total_chunks = BH * NC;
  if (total_chunks > 0) {
    Tensor intra = ops::bmm(att_c.reshape({total_chunks, C, C}),
                            v_new_all.reshape({total_chunks, C, Dv}))
                       .reshape({BH, NC, C, Dv});
    out = ops::add(out, intra, Scalar(1));
  }

  Tensor final_state = states_hist.select(0, NC);
  return {out, final_state, states_hist, v_new_all};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
gdn_chunk_scan_bwd_mps(
    const Tensor& grad_out, const std::optional<Tensor>& grad_final_state,
    const Tensor& k_cumdecay, const Tensor& q_scaled, const Tensor& attn_all,
    const Tensor& last_exp, const Tensor& k_decay_t, const Tensor& states_hist,
    const Tensor& v_new_all) {
  MpsNoGradGuard no_grad;
  const DType mat_dtype = grad_out.dtype();
  TP_CHECK(grad_out.device().is_mps() && is_mps_float_dtype(mat_dtype) &&
               grad_out.dim() == 4,
           "_gdn_chunk_scan_backward: grad_out must be 4D MPS fp32/bf16/fp16");

  Tensor go_c = materializeForGraph(grad_out);
  Tensor kc_c = materializeForGraph(k_cumdecay);
  Tensor qs_c = materializeForGraph(q_scaled);
  Tensor att_c = materializeForGraph(attn_all);
  Tensor le_c = materializeForGraph(last_exp);
  Tensor kd_c = materializeForGraph(k_decay_t);
  Tensor sh_c = materializeForGraph(states_hist);
  Tensor vn_c = materializeForGraph(v_new_all);

  const int64_t BH = go_c.size(0);
  const int64_t NC = go_c.size(1);
  const int64_t C = go_c.size(2);
  const int64_t Dv = go_c.size(3);
  const int64_t Dk = kc_c.size(3);
  const int64_t total_chunks = BH * NC;
  const int64_t state_elems = Dk * Dv;

  Tensor grad_attn = Tensor::empty({BH, NC, C, C}, mat_dtype, go_c.device());
  Tensor grad_v_new = Tensor::empty({BH, NC, C, Dv}, mat_dtype, go_c.device());
  Tensor grad_kc = Tensor::empty({BH, NC, C, Dk}, mat_dtype, go_c.device());
  Tensor grad_qs = Tensor::empty({BH, NC, C, Dk}, mat_dtype, go_c.device());
  Tensor grad_le = Tensor::empty({BH, NC}, DType::Float32, go_c.device());
  Tensor grad_kd = Tensor::empty({BH, NC, Dk, C}, mat_dtype, go_c.device());

  Tensor d_state;
  if (grad_final_state.has_value() && grad_final_state->defined()) {
    Tensor gfs = grad_final_state->dtype() == DType::Float32
                     ? *grad_final_state
                     : grad_final_state->to(DType::Float32);
    d_state = Tensor::empty({BH, Dk, Dv}, DType::Float32, go_c.device());
    d_state.copy_(gfs);
  } else {
    d_state = Tensor::zeros({BH, Dk, Dv}, DType::Float32, go_c.device());
  }

  if (total_chunks > 0) {
    Tensor go_3d = go_c.reshape({total_chunks, C, Dv});
    Tensor vn_3d = vn_c.reshape({total_chunks, C, Dv});
    Tensor att_3d = att_c.reshape({total_chunks, C, C});
    grad_attn = ops::bmm(go_3d, vn_3d.transpose(1, 2).contiguous())
                    .reshape({BH, NC, C, C});
    grad_v_new = ops::bmm(att_3d.transpose(1, 2).contiguous(), go_3d)
                     .reshape({BH, NC, C, Dv});
  }

  const bool low_prec = (mat_dtype != DType::Float32);
  Tensor d_state_scaled =
      Tensor::empty({BH, Dk, Dv}, DType::Float32, go_c.device());

  for (int64_t c = NC - 1; c >= 0; --c) {
    Tensor st_cur = sh_c.select(0, c).contiguous();
    Tensor go_s = go_c.select(1, c).contiguous();
    Tensor vn_s = vn_c.select(1, c).contiguous();
    Tensor gvn_s = grad_v_new.select(1, c).contiguous();
    Tensor kc_s = kc_c.select(1, c).contiguous();
    Tensor qs_s = qs_c.select(1, c).contiguous();
    Tensor kd_s = kd_c.select(1, c).contiguous();

    Tensor st_gemm = low_prec ? st_cur.to(mat_dtype) : st_cur;
    Tensor dst_gemm = low_prec ? d_state.to(mat_dtype) : d_state;
    Tensor st_gemm_t = st_gemm.transpose(1, 2).contiguous();

    Tensor gvn_upd = ops::add(
        gvn_s, ops::bmm(kd_s.transpose(1, 2).contiguous(), dst_gemm), Scalar(1));
    grad_v_new.select(1, c).copy_(gvn_upd);

    grad_kd.select(1, c).copy_(
        ops::bmm(dst_gemm, vn_s.transpose(1, 2).contiguous()));

    launch_gdn_state_dot(d_state, st_cur, grad_le, BH, NC, c, state_elems);

    grad_qs.select(1, c).copy_(ops::bmm(go_s, st_gemm_t));
    grad_kc.select(1, c).copy_(ops::neg(ops::bmm(gvn_upd, st_gemm_t)));

    launch_gdn_state_scale(d_state, d_state_scaled, le_c, BH, NC, c,
                           state_elems);
    Tensor ds_q = ops::bmm(qs_s.transpose(1, 2).contiguous(), go_s);
    Tensor ds_k = ops::bmm(kc_s.transpose(1, 2).contiguous(), gvn_upd);
    if (low_prec) {
      ds_q = ds_q.to(DType::Float32);
      ds_k = ds_k.to(DType::Float32);
    }
    d_state = ops::sub(ops::add(d_state_scaled, ds_q, Scalar(1)), ds_k,
                       Scalar(1));
  }

  return {grad_v_new, grad_kc, grad_qs, grad_attn, grad_le, grad_kd, d_state};
}

// ---------------------------------------------------------------------------
// Fused RoPE (interleaved & NeoX)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> fused_rope_mps(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, int64_t position_offset) {
  TP_CHECK(query.device().is_mps() && key.device().is_mps() &&
               cos.device().is_mps() && sin.device().is_mps(),
           "fused_rope: all tensors must be on MPS");
  TP_CHECK(query.dtype() == key.dtype() && is_mps_float_dtype(query.dtype()),
           "fused_rope: query/key must share Float32/Float16/BFloat16 dtype");
  TP_CHECK(query.dim() == key.dim() && query.dim() >= 2,
           "fused_rope: query/key must have matching rank >= 2");
  TP_CHECK(position_offset >= 0,
           "fused_rope: position_offset must be non-negative");
  TP_CHECK(cos.dtype() == sin.dtype() &&
               (cos.dtype() == query.dtype() || cos.dtype() == DType::Float32),
           "fused_rope: cos/sin dtype must match query or be Float32");

  const int64_t orig_dim = query.dim();
  const int64_t D = query.size(-1);
  TP_CHECK((D & 1) == 0 && key.size(-1) == D,
           "fused_rope: head dim must be even and match between query and key");
  const int64_t half_dim = D / 2;
  const int64_t tokens = query.size(-2);
  TP_CHECK(key.size(-2) == tokens,
           "fused_rope: query and key must have the same token length");

  Tensor q4;
  Tensor k4;
  if (orig_dim == 2) {
    q4 = query.unsqueeze(0).unsqueeze(0);
    k4 = key.unsqueeze(0).unsqueeze(0);
  } else if (orig_dim == 3) {
    q4 = query.unsqueeze(1);
    k4 = key.unsqueeze(1);
  } else if (orig_dim == 4) {
    q4 = query;
    k4 = key;
  } else {
    Tensor q_flat = materializeForGraph(query);
    Tensor k_flat = materializeForGraph(key);
    const int64_t q_outer = (tokens * D > 0) ? (q_flat.numel() / (tokens * D)) : 0;
    const int64_t k_outer = (tokens * D > 0) ? (k_flat.numel() / (tokens * D)) : 0;
    q4 = q_flat.reshape({1, q_outer, tokens, D});
    k4 = k_flat.reshape({1, k_outer, tokens, D});
  }
  q4 = (q4.stride(3) == 1 && q4.storage_offset() == 0) ? q4 : q4.contiguous();
  k4 = (k4.stride(3) == 1 && k4.storage_offset() == 0) ? k4 : k4.contiguous();
  Tensor cos_c = materializeForGraph(cos);
  Tensor sin_c = materializeForGraph(sin);

  const int64_t B = q4.size(0);
  const int64_t qH = q4.size(1);
  const int64_t kH = k4.size(1);
  TP_CHECK(k4.size(0) == B && k4.size(2) == tokens && k4.size(3) == D,
           "fused_rope: query/key shape mismatch");

  const int64_t table_rows = (cos_c.dim() == 1) ? 1 : cos_c.size(0);
  TP_CHECK(cos_c.dim() == sin_c.dim() && (cos_c.dim() == 1 || cos_c.dim() == 2) &&
               cos_c.size(-1) == half_dim && sin_c.size(-1) == half_dim,
           "fused_rope: cos/sin must be 1D [D/2] or 2D [positions, D/2]");
  if (table_rows == 1) {
    TP_CHECK(position_offset == 0,
             "fused_rope: position_offset must be zero for a 1-row table");
  } else {
    TP_CHECK(position_offset <= table_rows && tokens <= table_rows - position_offset,
             "fused_rope: cos/sin table is shorter than requested positions");
  }
  Tensor q_out = Tensor::empty({B, qH, tokens, D}, query.dtype(), query.device());
  Tensor k_out = Tensor::empty({B, kH, tokens, D}, key.dtype(), key.device());

  const int64_t q_pairs = q_out.numel() / 2;
  const int64_t k_pairs = k_out.numel() / 2;
  const int64_t total_pairs = q_pairs + k_pairs;
  if (total_pairs > 0) {
    const std::string kernel =
        "fused_rope_interleaved_" + scalarToMetalTypeString(query.dtype()) +
        "_" + scalarToMetalTypeString(cos_c.dtype());
    auto pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
    RopeInterleavedParamsHost params{
        static_cast<uint32_t>(q_pairs),
        static_cast<uint32_t>(k_pairs),
        static_cast<uint32_t>(half_dim),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(qH),
        static_cast<uint32_t>(kH),
        static_cast<uint32_t>(table_rows),
        static_cast<uint32_t>(position_offset),
        static_cast<uint64_t>(q4.stride(0)),
        static_cast<uint64_t>(q4.stride(1)),
        static_cast<uint64_t>(q4.stride(2)),
        static_cast<uint64_t>(q_out.stride(0)),
        static_cast<uint64_t>(q_out.stride(1)),
        static_cast<uint64_t>(q_out.stride(2)),
        static_cast<uint64_t>(k4.stride(0)),
        static_cast<uint64_t>(k4.stride(1)),
        static_cast<uint64_t>(k4.stride(2)),
        static_cast<uint64_t>(k_out.stride(0)),
        static_cast<uint64_t>(k_out.stride(1)),
        static_cast<uint64_t>(k_out.stride(2))};
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf_of(q4) offset:0 atIndex:0];
        [enc setBuffer:buf_of(q_out) offset:0 atIndex:1];
        [enc setBuffer:buf_of(k4) offset:0 atIndex:2];
        [enc setBuffer:buf_of(k_out) offset:0 atIndex:3];
        [enc setBuffer:buf_of(cos_c) offset:0 atIndex:4];
        [enc setBuffer:buf_of(sin_c) offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total_pairs));
      }
    });
  }

  if (orig_dim == 2) {
    return {q_out.squeeze(0).squeeze(0), k_out.squeeze(0).squeeze(0)};
  }
  if (orig_dim == 3) {
    return {q_out.squeeze(1), k_out.squeeze(1)};
  }
  if (orig_dim > 4) {
    return {q_out.reshape(static_cast<std::vector<int64_t>>(query.shape())),
            k_out.reshape(static_cast<std::vector<int64_t>>(key.shape()))};
  }
  return {q_out, k_out};
}

namespace {

inline int rope_dtype_slot(DType dt) {
  if (dt == DType::Float32) return 0;
  if (dt == DType::Float16) return 1;
  if (dt == DType::BFloat16) return 2;
  return -1;
}

inline MTLSize rope_3d_tg_size(NSUInteger gx, NSUInteger gy, NSUInteger gz,
                               NSUInteger max_tptg) {
  // Single-token decode grids have small gx*gz (e.g. 16x1x12=192): cap at one
  // simdgroup (32 threads) so work spreads across multiple GPU cores instead of
  // running as a single threadgroup on 1 core.
  const NSUInteger target = (gy == 1u && gx * gz <= 256u) ? 32u : 256u;
  const NSUInteger cap = std::min<NSUInteger>(max_tptg, target);
  const NSUInteger tgX = std::min<NSUInteger>(gx, cap);
  const NSUInteger tgY =
      std::min<NSUInteger>(gy, std::max<NSUInteger>(1u, cap / tgX));
  const NSUInteger tgZ =
      std::min<NSUInteger>(gz, std::max<NSUInteger>(1u, cap / (tgX * tgY)));
  return MTLSizeMake(tgX, tgY, tgZ);
}

inline bool resolve_rope_table_strides(const Tensor& t,
                                       int64_t B,
                                       int64_t tokens,
                                       int64_t half_dim,
                                       int64_t D,
                                       int64_t& batch_stride,
                                       int64_t& token_stride,
                                       int64_t& elem_stride) {
  const int64_t nd = t.dim();
  if (nd == 2) {
    if (t.size(0) < tokens || (t.size(1) != half_dim && t.size(1) != D)) {
      return false;
    }
    batch_stride = 0;
    token_stride = t.stride(0);
    elem_stride = t.stride(1);
    return true;
  }
  if (nd == 3) {
    if ((t.size(0) != B && t.size(0) != 1) || t.size(1) < tokens ||
        (t.size(2) != half_dim && t.size(2) != D)) {
      return false;
    }
    batch_stride = (t.size(0) == 1) ? 0 : t.stride(0);
    token_stride = t.stride(1);
    elem_stride = t.stride(2);
    return true;
  }
  if (nd == 4) {
    if ((t.size(0) != B && t.size(0) != 1) || t.size(1) != 1 ||
        t.size(2) < tokens || (t.size(3) != half_dim && t.size(3) != D)) {
      return false;
    }
    batch_stride = (t.size(0) == 1) ? 0 : t.stride(0);
    token_stride = t.stride(2);
    elem_stride = t.stride(3);
    return true;
  }
  return false;
}

Tensor rope_neox_mps_impl(const Tensor& input, const Tensor& cos,
                          const Tensor& sin, bool negate_sin) {
  TP_CHECK(input.dim() == 4,
           "fused_rope_neox: input must be 4D [batch, heads, tokens, width]");
  TP_CHECK(is_mps_float_dtype(input.dtype()),
           "fused_rope_neox: MPS supports float32/float16/bfloat16");
  const int64_t B = input.size(0);
  const int64_t H = input.size(1);
  const int64_t tokens = input.size(2);
  const int64_t D = input.size(3);
  TP_CHECK((D & 1) == 0, "fused_rope_neox: head width must be even");
  const int64_t half_dim = D / 2;
  int64_t cos_bs = 0, cos_ts = 0, cos_es = 0;
  int64_t sin_bs = 0, sin_ts = 0, sin_es = 0;
  TP_CHECK(resolve_rope_table_strides(cos, B, tokens, half_dim, D, cos_bs,
                                      cos_ts, cos_es) &&
               resolve_rope_table_strides(sin, B, tokens, half_dim, D, sin_bs,
                                          sin_ts, sin_es),
           "fused_rope_neox: cos/sin must be [T, D/2], [B, T, D/2], or [B, 1, T, D/2]");
  TP_CHECK(cos.dtype() == sin.dtype() &&
               (cos.dtype() == input.dtype() || cos.dtype() == DType::Float32),
           "fused_rope_neox: cos/sin dtype must match input or be Float32");

  Tensor input_c = (input.stride(3) == 1) ? input : materializeForGraph(input);
  const bool same_tbl_strides =
      cos_es == 1 && sin_es == 1 && cos_bs == sin_bs && cos_ts == sin_ts;
  Tensor cos_c = same_tbl_strides ? cos : materializeForGraph(cos);
  Tensor sin_c = same_tbl_strides ? sin : materializeForGraph(sin);
  if (!same_tbl_strides) {
    resolve_rope_table_strides(cos_c, B, tokens, half_dim, D, cos_bs, cos_ts,
                               cos_es);
    resolve_rope_table_strides(sin_c, B, tokens, half_dim, D, sin_bs, sin_ts,
                               sin_es);
    if (cos_bs != sin_bs || cos_ts != sin_ts) {
      auto to_3d_contig = [&](const Tensor& t) -> Tensor {
        Tensor base = (t.dim() == 4) ? t.squeeze(1) : t;
        if (base.dim() == 2) {
          base = base.unsqueeze(0);
        }
        if (base.size(0) == 1 && B > 1) {
          base = base.expand({B, base.size(1), base.size(2)});
        }
        return materializeForGraph(base);
      };
      cos_c = to_3d_contig(cos_c);
      sin_c = to_3d_contig(sin_c);
      resolve_rope_table_strides(cos_c, B, tokens, half_dim, D, cos_bs, cos_ts,
                                 cos_es);
      resolve_rope_table_strides(sin_c, B, tokens, half_dim, D, sin_bs, sin_ts,
                                 sin_es);
      TP_CHECK(cos_bs == sin_bs && cos_ts == sin_ts,
               "fused_rope_neox: cos and sin shapes must match");
    }
  }
  Tensor output({B, H, tokens, D}, input.dtype(), input.device());
  if (output.numel() == 0) {
    return output;
  }

  auto in_bo = buf_and_offset(input_c);
  auto cos_bo = buf_and_offset(cos_c);
  auto sin_bo = buf_and_offset(sin_c);
  id<MTLBuffer> out_buf = buf_of(output);

  const int q_sl = rope_dtype_slot(input.dtype());
  const int c_sl = rope_dtype_slot(cos_c.dtype());
  const bool is_16b = (input.dtype() != DType::Float32);
  const uint64_t in_al = is_16b ? 7ull : 15ull;
  const uint64_t cos_al = (cos_c.dtype() != DType::Float32) ? 7ull : 15ull;
  const bool can_v8 =
      is_16b && ((half_dim & 7) == 0) &&
      ((input_c.stride(0) & 7) == 0) && ((input_c.stride(1) & 7) == 0) &&
      ((input_c.stride(2) & 7) == 0) &&
      ((cos_bs & 7) == 0) && ((cos_ts & 7) == 0) &&
      ((in_bo.second & 15u) == 0u) && ((cos_bo.second & 15u) == 0u) &&
      ((sin_bo.second & 15u) == 0u);
  const bool can_v4 =
      !can_v8 && ((half_dim & 3) == 0) &&
      ((input_c.stride(0) & 3) == 0) && ((input_c.stride(1) & 3) == 0) &&
      ((input_c.stride(2) & 3) == 0) &&
      ((cos_bs & 3) == 0) && ((cos_ts & 3) == 0) &&
      ((in_bo.second & in_al) == 0u) && ((cos_bo.second & cos_al) == 0u) &&
      ((sin_bo.second & cos_al) == 0u);

  MPSStream* stream = getCurrentMPSStream();
  if (can_v8 || can_v4) {
    const uint32_t vec_w = can_v8 ? 8u : 4u;
    const uint32_t d_groups = static_cast<uint32_t>(half_dim / vec_w);
    const uint32_t hpt =
        (tokens <= 4)
            ? 1u
            : ((!can_v8 && tokens >= 64 && H >= 4 && ((H & 3) == 0)) ? 4u : 2u);
    const uint32_t head_groups =
        static_cast<uint32_t>((H + static_cast<int64_t>(hpt) - 1) /
                              static_cast<int64_t>(hpt));
    static id<MTLComputePipelineState> rope_3d_cache[2][3][3] = {};
    static NSUInteger rope_3d_max_tg[2][3][3] = {};
    const int vs = can_v8 ? 0 : 1;
    id<MTLComputePipelineState> pso = rope_3d_cache[vs][q_sl][c_sl];
    if (pso == nil) {
      const std::string kernel =
          std::string(can_v8 ? "fused_rope_neox_3d8_"
                             : "fused_rope_neox_3d4_") +
          scalarToMetalTypeString(input.dtype()) + "_" +
          scalarToMetalTypeString(cos_c.dtype());
      pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          kernel);
      mpsRegisterPsoAccessMask((__bridge void*)pso, 0x0Du, 0x02u);
      rope_3d_max_tg[vs][q_sl][c_sl] = [pso maxTotalThreadsPerThreadgroup];
      rope_3d_cache[vs][q_sl][c_sl] = pso;
    }
    RopeNeox3DParamsHost params{
        d_groups,
        static_cast<uint32_t>(half_dim),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(B),
        static_cast<uint32_t>(H),
        head_groups,
        hpt,
        negate_sin ? 1u : 0u,
        static_cast<uint64_t>(input_c.stride(0)),
        static_cast<uint64_t>(input_c.stride(1)),
        static_cast<uint64_t>(input_c.stride(2)),
        static_cast<uint64_t>(output.stride(0)),
        static_cast<uint64_t>(output.stride(1)),
        static_cast<uint64_t>(output.stride(2)),
        static_cast<uint64_t>(cos_bs),
        static_cast<uint64_t>(cos_ts)};
    const NSUInteger gx = static_cast<NSUInteger>(d_groups);
    const NSUInteger gy = static_cast<NSUInteger>(tokens);
    const NSUInteger gz = static_cast<NSUInteger>(B * head_groups);
    const MTLSize tg =
        rope_3d_tg_size(gx, gy, gz, rope_3d_max_tg[vs][q_sl][c_sl]);
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_bo.first offset:in_bo.second atIndex:0];
    [enc setBuffer:out_buf offset:0 atIndex:1];
    [enc setBuffer:cos_bo.first offset:cos_bo.second atIndex:2];
    [enc setBuffer:sin_bo.first offset:sin_bo.second atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:tg];
    return output;
  }

  const int64_t pairs = B * H * tokens * half_dim;
  static id<MTLComputePipelineState> rope_1d_cache[3][3] = {};
  id<MTLComputePipelineState> pso = rope_1d_cache[q_sl][c_sl];
  if (pso == nil) {
    const std::string kernel =
        "fused_rope_neox_" + scalarToMetalTypeString(input.dtype()) + "_" +
        scalarToMetalTypeString(cos_c.dtype());
    pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        kernel);
    mpsRegisterPsoAccessMask((__bridge void*)pso, 0x0Du, 0x02u);
    rope_1d_cache[q_sl][c_sl] = pso;
  }
  RopeNeoxParamsHost params{
      static_cast<uint32_t>(pairs),
      static_cast<uint32_t>(half_dim),
      static_cast<uint32_t>(tokens),
      static_cast<uint32_t>(H),
      negate_sin ? 1u : 0u,
      0u,
      static_cast<uint64_t>(input_c.stride(0)),
      static_cast<uint64_t>(input_c.stride(1)),
      static_cast<uint64_t>(input_c.stride(2)),
      static_cast<uint64_t>(output.stride(0)),
      static_cast<uint64_t>(output.stride(1)),
      static_cast<uint64_t>(output.stride(2)),
      static_cast<uint64_t>(cos_bs),
      static_cast<uint64_t>(cos_ts)};
  {
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_bo.first offset:in_bo.second atIndex:0];
    [enc setBuffer:out_buf offset:0 atIndex:1];
    [enc setBuffer:cos_bo.first offset:cos_bo.second atIndex:2];
    [enc setBuffer:sin_bo.first offset:sin_bo.second atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(pairs));
  }
  return output;
}

} // namespace

Tensor fused_rope_neox_mps(const Tensor& input, const Tensor& cos,
                           const Tensor& sin) {
  return rope_neox_mps_impl(input, cos, sin, /*negate_sin=*/false);
}

Tensor fused_rope_neox_backward_mps(const Tensor& grad_out,
                                    const Tensor& /*input*/, const Tensor& cos,
                                    const Tensor& sin) {
  return rope_neox_mps_impl(grad_out, cos, sin, /*negate_sin=*/true);
}

// Single-launch Q+K NeoX rotary embedding (zero-div 3D vectorized fast path
// with zero-copy storage_offset binding and multi-head cos/sin reuse).
P10_API std::tuple<Tensor, Tensor> fused_rope_neox_qk_mps(
    const Tensor& query, const Tensor& key, const Tensor& cos,
    const Tensor& sin, bool negate_sin) {
  TP_CHECK(query.device().is_mps() && key.device().is_mps() &&
               cos.device().is_mps() && sin.device().is_mps(),
           "fused_rope_neox_qk: all tensors must be on MPS");
  TP_CHECK(query.dim() == 4 && key.dim() == 4,
           "fused_rope_neox_qk: query and key must be 4D [B, H, T, D]");
  TP_CHECK(query.dtype() == key.dtype() && is_mps_float_dtype(query.dtype()),
           "fused_rope_neox_qk: query/key must share fp32/fp16/bf16 dtype");
  const int64_t B = query.size(0);
  const int64_t qH = query.size(1);
  const int64_t kH = key.size(1);
  const int64_t tokens = query.size(2);
  const int64_t D = query.size(3);
  TP_CHECK((D & 1) == 0 && key.size(0) == B && key.size(2) == tokens &&
               key.size(3) == D,
           "fused_rope_neox_qk: shape mismatch");
  const int64_t half_dim = D / 2;
  int64_t cos_bs = 0, cos_ts = 0, cos_es = 0;
  int64_t sin_bs = 0, sin_ts = 0, sin_es = 0;
  TP_CHECK(resolve_rope_table_strides(cos, B, tokens, half_dim, D, cos_bs,
                                      cos_ts, cos_es) &&
               resolve_rope_table_strides(sin, B, tokens, half_dim, D, sin_bs,
                                          sin_ts, sin_es),
           "fused_rope_neox_qk: cos/sin must be [T, D/2], [B, T, D/2], or [B, 1, T, D/2]");
  TP_CHECK(cos.dtype() == sin.dtype() &&
               (cos.dtype() == query.dtype() || cos.dtype() == DType::Float32),
           "fused_rope_neox_qk: cos/sin dtype must match query or be Float32");

  // Accept any stride(3) == 1 view (including non-zero storage_offset slices
  // such as QKV splits) with zero copy and zero refcount churn on the hot path.
  Tensor q_tmp, k_tmp, cos_tmp, sin_tmp;
  const Tensor* qp = &query;
  if (query.stride(3) != 1) {
    q_tmp = materializeForGraph(query);
    qp = &q_tmp;
  }
  const Tensor* kp = &key;
  if (key.stride(3) != 1) {
    k_tmp = materializeForGraph(key);
    kp = &k_tmp;
  }
  const bool same_tbl_strides =
      cos_es == 1 && sin_es == 1 && cos_bs == sin_bs && cos_ts == sin_ts;
  const Tensor* cosp = &cos;
  const Tensor* sinp = &sin;
  if (!same_tbl_strides) {
    cos_tmp = materializeForGraph(cos);
    sin_tmp = materializeForGraph(sin);
    cosp = &cos_tmp;
    sinp = &sin_tmp;
    resolve_rope_table_strides(*cosp, B, tokens, half_dim, D, cos_bs, cos_ts,
                               cos_es);
    resolve_rope_table_strides(*sinp, B, tokens, half_dim, D, sin_bs, sin_ts,
                               sin_es);
    if (cos_bs != sin_bs || cos_ts != sin_ts) {
      auto to_3d_contig = [&](const Tensor& t) -> Tensor {
        Tensor base = (t.dim() == 4) ? t.squeeze(1) : t;
        if (base.dim() == 2) {
          base = base.unsqueeze(0);
        }
        if (base.size(0) == 1 && B > 1) {
          base = base.expand({B, base.size(1), base.size(2)});
        }
        return materializeForGraph(base);
      };
      cos_tmp = to_3d_contig(*cosp);
      sin_tmp = to_3d_contig(*sinp);
      cosp = &cos_tmp;
      sinp = &sin_tmp;
      resolve_rope_table_strides(*cosp, B, tokens, half_dim, D, cos_bs, cos_ts,
                                 cos_es);
      resolve_rope_table_strides(*sinp, B, tokens, half_dim, D, sin_bs, sin_ts,
                                 sin_es);
      TP_CHECK(cos_bs == sin_bs && cos_ts == sin_ts,
               "fused_rope_neox: cos and sin shapes must match");
    }
  }
  const Tensor& q_c = *qp;
  const Tensor& k_c = *kp;
  const Tensor& cos_c = *cosp;
  const Tensor& sin_c = *sinp;

  Tensor q_out({B, qH, tokens, D}, query.dtype(), query.device());
  Tensor k_out({B, kH, tokens, D}, key.dtype(), key.device());
  const int64_t q_pairs = B * qH * tokens * half_dim;
  const int64_t k_pairs = B * kH * tokens * half_dim;
  const int64_t total_pairs = q_pairs + k_pairs;
  if (total_pairs == 0) {
    return {q_out, k_out};
  }

  auto q_bo = buf_and_offset(q_c);
  auto k_bo = buf_and_offset(k_c);
  auto cos_bo = buf_and_offset(cos_c);
  auto sin_bo = buf_and_offset(sin_c);
  id<MTLBuffer> qo_buf = buf_of(q_out);
  id<MTLBuffer> ko_buf = buf_of(k_out);

  const int q_sl = rope_dtype_slot(query.dtype());
  const int c_sl = rope_dtype_slot(cos_c.dtype());
  const bool is_16b = (query.dtype() != DType::Float32);
  const uint64_t q_al = is_16b ? 7ull : 15ull;
  const uint64_t c_al = (cos_c.dtype() != DType::Float32) ? 7ull : 15ull;
  const bool can_v8 =
      is_16b && ((half_dim & 7) == 0) &&
      ((q_c.stride(0) & 7) == 0) && ((q_c.stride(1) & 7) == 0) &&
      ((q_c.stride(2) & 7) == 0) &&
      ((k_c.stride(0) & 7) == 0) && ((k_c.stride(1) & 7) == 0) &&
      ((k_c.stride(2) & 7) == 0) &&
      ((cos_bs & 7) == 0) && ((cos_ts & 7) == 0) &&
      ((q_bo.second & 15u) == 0u) && ((k_bo.second & 15u) == 0u) &&
      ((cos_bo.second & 15u) == 0u) && ((sin_bo.second & 15u) == 0u);
  const bool can_v4 =
      !can_v8 && ((half_dim & 3) == 0) &&
      ((q_c.stride(0) & 3) == 0) && ((q_c.stride(1) & 3) == 0) &&
      ((q_c.stride(2) & 3) == 0) &&
      ((k_c.stride(0) & 3) == 0) && ((k_c.stride(1) & 3) == 0) &&
      ((k_c.stride(2) & 3) == 0) &&
      ((cos_bs & 3) == 0) && ((cos_ts & 3) == 0) &&
      ((q_bo.second & q_al) == 0u) && ((k_bo.second & q_al) == 0u) &&
      ((cos_bo.second & c_al) == 0u) && ((sin_bo.second & c_al) == 0u);

  MPSStream* stream = getCurrentMPSStream();
  if (can_v8 || can_v4) {
    const uint32_t vec_w = can_v8 ? 8u : 4u;
    const uint32_t d_groups = static_cast<uint32_t>(half_dim / vec_w);
    const uint32_t hpt = (tokens <= 4) ? 1u : 2u;
    const uint32_t q_hg =
        static_cast<uint32_t>((qH + static_cast<int64_t>(hpt) - 1) /
                              static_cast<int64_t>(hpt));
    const uint32_t k_hg =
        static_cast<uint32_t>((kH + static_cast<int64_t>(hpt) - 1) /
                              static_cast<int64_t>(hpt));
    const uint32_t total_hg = q_hg + k_hg;
    static id<MTLComputePipelineState> rope_qk_3d_cache[2][3][3] = {};
    static NSUInteger rope_qk_3d_max_tg[2][3][3] = {};
    const int vs = can_v8 ? 0 : 1;
    id<MTLComputePipelineState> pso = rope_qk_3d_cache[vs][q_sl][c_sl];
    if (pso == nil) {
      const std::string kernel =
          std::string(can_v8 ? "fused_rope_neox_qk_3d8_"
                             : "fused_rope_neox_qk_3d4_") +
          scalarToMetalTypeString(query.dtype()) + "_" +
          scalarToMetalTypeString(cos_c.dtype());
      pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          kernel);
      mpsRegisterPsoAccessMask((__bridge void*)pso, 0x35u, 0x0Au);
      rope_qk_3d_max_tg[vs][q_sl][c_sl] = [pso maxTotalThreadsPerThreadgroup];
      rope_qk_3d_cache[vs][q_sl][c_sl] = pso;
    }
    RopeNeoxQK3DParamsHost params{
        d_groups,
        static_cast<uint32_t>(half_dim),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(B),
        static_cast<uint32_t>(qH),
        static_cast<uint32_t>(kH),
        q_hg,
        total_hg,
        hpt,
        negate_sin ? 1u : 0u,
        static_cast<uint64_t>(q_c.stride(0)),
        static_cast<uint64_t>(q_c.stride(1)),
        static_cast<uint64_t>(q_c.stride(2)),
        static_cast<uint64_t>(q_out.stride(0)),
        static_cast<uint64_t>(q_out.stride(1)),
        static_cast<uint64_t>(q_out.stride(2)),
        static_cast<uint64_t>(k_c.stride(0)),
        static_cast<uint64_t>(k_c.stride(1)),
        static_cast<uint64_t>(k_c.stride(2)),
        static_cast<uint64_t>(k_out.stride(0)),
        static_cast<uint64_t>(k_out.stride(1)),
        static_cast<uint64_t>(k_out.stride(2)),
        static_cast<uint64_t>(cos_bs),
        static_cast<uint64_t>(cos_ts)};
    const NSUInteger gx = static_cast<NSUInteger>(d_groups);
    const NSUInteger gy = static_cast<NSUInteger>(tokens);
    const NSUInteger gz = static_cast<NSUInteger>(B * total_hg);
    const MTLSize tg =
        rope_3d_tg_size(gx, gy, gz, rope_qk_3d_max_tg[vs][q_sl][c_sl]);
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:q_bo.first offset:q_bo.second atIndex:0];
    [enc setBuffer:qo_buf offset:0 atIndex:1];
    [enc setBuffer:k_bo.first offset:k_bo.second atIndex:2];
    [enc setBuffer:ko_buf offset:0 atIndex:3];
    [enc setBuffer:cos_bo.first offset:cos_bo.second atIndex:4];
    [enc setBuffer:sin_bo.first offset:sin_bo.second atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreads:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:tg];
    return {q_out, k_out};
  }

  static id<MTLComputePipelineState> rope_qk_cache[3][3] = {};
  id<MTLComputePipelineState> pso = rope_qk_cache[q_sl][c_sl];
  if (pso == nil) {
    const std::string kernel =
        "fused_rope_neox_qk_" + scalarToMetalTypeString(query.dtype()) + "_" +
        scalarToMetalTypeString(cos_c.dtype());
    pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        kernel);
    mpsRegisterPsoAccessMask((__bridge void*)pso, 0x35u, 0x0Au);
    rope_qk_cache[q_sl][c_sl] = pso;
  }
  RopeNeoxQKParamsHost params{
      static_cast<uint32_t>(q_pairs),
      static_cast<uint32_t>(k_pairs),
      static_cast<uint32_t>(half_dim),
      static_cast<uint32_t>(tokens),
      static_cast<uint32_t>(qH),
      static_cast<uint32_t>(kH),
      negate_sin ? 1u : 0u,
      0u,
      static_cast<uint64_t>(q_c.stride(0)),
      static_cast<uint64_t>(q_c.stride(1)),
      static_cast<uint64_t>(q_c.stride(2)),
      static_cast<uint64_t>(q_out.stride(0)),
      static_cast<uint64_t>(q_out.stride(1)),
      static_cast<uint64_t>(q_out.stride(2)),
      static_cast<uint64_t>(k_c.stride(0)),
      static_cast<uint64_t>(k_c.stride(1)),
      static_cast<uint64_t>(k_c.stride(2)),
      static_cast<uint64_t>(k_out.stride(0)),
      static_cast<uint64_t>(k_out.stride(1)),
      static_cast<uint64_t>(k_out.stride(2)),
      static_cast<uint64_t>(cos_bs),
      static_cast<uint64_t>(cos_ts)};
  {
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:q_bo.first offset:q_bo.second atIndex:0];
    [enc setBuffer:qo_buf offset:0 atIndex:1];
    [enc setBuffer:k_bo.first offset:k_bo.second atIndex:2];
    [enc setBuffer:ko_buf offset:0 atIndex:3];
    [enc setBuffer:cos_bo.first offset:cos_bo.second atIndex:4];
    [enc setBuffer:sin_bo.first offset:sin_bo.second atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total_pairs));
  }
  return {q_out, k_out};
}

// ---------------------------------------------------------------------------
// Graph-Safe In-Place KV Cache Update & Single-Token GDN Decode Step
// ---------------------------------------------------------------------------

P10_API void kv_cache_update_mps(Tensor& k_cache, Tensor& v_cache,
                                 const Tensor& k_new, const Tensor& v_new,
                                 const Tensor& cache_pos) {
  MpsNoGradGuard no_grad;
  TP_CHECK(k_cache.device().is_mps() && v_cache.device().is_mps() &&
               k_new.device().is_mps() && v_new.device().is_mps() &&
               cache_pos.device().is_mps(),
           "_kv_cache_update: all tensors must be on MPS");
  TP_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_new.dim() == 4 &&
               v_new.dim() == 4 && k_cache.stride(3) == 1 &&
               v_cache.stride(3) == 1,
           "_kv_cache_update: expected 4D [B, Hkv, T, D] with stride(3)==1");
  const int64_t B = k_new.size(0);
  const int64_t Hkv = k_new.size(1);
  const int64_t T_new = k_new.size(2);
  const int64_t D = k_new.size(3);
  const int64_t MaxT = k_cache.size(2);
  TP_CHECK(k_cache.size(0) == B && k_cache.size(1) == Hkv &&
               k_cache.size(3) == D && v_cache.size(0) == B &&
               v_cache.size(1) == Hkv && v_cache.size(2) == MaxT &&
               v_cache.size(3) == D && v_new.size(0) == B &&
               v_new.size(1) == Hkv && v_new.size(2) == T_new &&
               v_new.size(3) == D,
           "_kv_cache_update: shape mismatch");
  TP_CHECK(cache_pos.dtype() == DType::Int64 &&
               (cache_pos.numel() == 1 || cache_pos.numel() == B),
           "_kv_cache_update: cache_pos must be int64 with 1 or B elements");
  const DType dt = k_cache.dtype();
  TP_CHECK(is_mps_float_dtype(dt) && v_cache.dtype() == dt &&
               k_new.dtype() == dt && v_new.dtype() == dt,
           "_kv_cache_update: expected matching fp32/fp16/bf16 dtypes");

  const int64_t total = B * Hkv * T_new * D;
  if (total == 0) {
    return;
  }
  Tensor kn_c = materializeForGraph(k_new);
  Tensor vn_c = materializeForGraph(v_new);
  Tensor cp_c = materializeForGraph(cache_pos);
  const bool per_batch = (cp_c.numel() == B && B > 1);
  auto kc_bo = buf_and_offset(k_cache);
  auto vc_bo = buf_and_offset(v_cache);
  id<MTLBuffer> kc_buf = kc_bo.first;
  NSUInteger kc_off = kc_bo.second;
  id<MTLBuffer> vc_buf = vc_bo.first;
  NSUInteger vc_off = vc_bo.second;

  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "kv_cache_update_" + scalarToMetalTypeString(dt));
  KvCacheUpdateParamsHost params{
      static_cast<uint32_t>(B),
      static_cast<uint32_t>(Hkv),
      static_cast<uint32_t>(T_new),
      static_cast<uint32_t>(MaxT),
      static_cast<uint32_t>(D),
      per_batch ? 1u : 0u,
      static_cast<uint64_t>(k_cache.stride(0)),
      static_cast<uint64_t>(k_cache.stride(1)),
      static_cast<uint64_t>(k_cache.stride(2)),
      static_cast<uint64_t>(v_cache.stride(0)),
      static_cast<uint64_t>(v_cache.stride(1)),
      static_cast<uint64_t>(v_cache.stride(2))};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:kc_buf offset:kc_off atIndex:0];
      [enc setBuffer:vc_buf offset:vc_off atIndex:1];
      [enc setBuffer:buf_of(kn_c) offset:0 atIndex:2];
      [enc setBuffer:buf_of(vn_c) offset:0 atIndex:3];
      [enc setBuffer:buf_of(cp_c) offset:0 atIndex:4];
      [enc setBytes:&params length:sizeof(params) atIndex:5];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
}

P10_API Tensor gdn_conv1d_silu_step_mps(
    Tensor& conv_state, const Tensor& x, const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& active_mask) {
  MpsNoGradGuard no_grad;
  TP_CHECK(conv_state.device().is_mps() && conv_state.is_contiguous() &&
               conv_state.dim() == 3,
           "gdn_conv1d_silu_step_mps: conv_state must be contiguous 3D MPS [B, C, K-1]");
  const int64_t B = conv_state.size(0);
  const int64_t C = conv_state.size(1);
  const int64_t K = conv_state.size(2) + 1;
  TP_CHECK(K >= 1 && K <= 8,
           "gdn_conv1d_silu_step_mps: kernel size K must be in [1, 8]");
  const DType dt = conv_state.dtype();
  TP_CHECK(is_mps_float_dtype(dt),
           "gdn_conv1d_silu_step_mps: expected bf16/fp16/fp32 conv_state");
  TP_CHECK(x.device().is_mps() && x.dtype() == dt && x.numel() == B * C,
           "gdn_conv1d_silu_step_mps: x must match device/dtype and have B*C elements");

  Tensor xc = materializeForGraph(x);
  Tensor wc = materializeForGraph(weight);
  TP_CHECK(wc.device().is_mps() && wc.numel() == C * K,
           "gdn_conv1d_silu_step_mps: weight must have C*K elements");
  const uint32_t w_kind = gdn_float_kind_mps(wc.dtype(), "gdn_conv1d_silu_step_mps weight");

  Tensor bc;
  uint32_t has_bias = 0u;
  uint32_t b_kind = 0u;
  if (bias.has_value() && bias->defined()) {
    bc = materializeForGraph(*bias);
    TP_CHECK(bc.device().is_mps() && bc.numel() == C,
             "gdn_conv1d_silu_step_mps: bias must have C elements");
    b_kind = gdn_float_kind_mps(bc.dtype(), "gdn_conv1d_silu_step_mps bias");
    has_bias = 1u;
  }
  Tensor mask_holder;
  const uint32_t mask_kind =
      gdn_mask_kind_mps(active_mask, mask_holder, B, "gdn_conv1d_silu_step_mps");

  Tensor out = Tensor::empty({B, 1, C}, dt, conv_state.device());
  const int64_t total = B * C;
  if (total == 0) {
    return out;
  }
  const Tensor& bias_buf = (has_bias != 0u) ? bc : xc;
  const Tensor& mask_buf = (mask_kind != 0u) ? mask_holder : xc;
  auto cs_bo = buf_and_offset(conv_state);
  id<MTLBuffer> cs_buf = cs_bo.first;
  NSUInteger cs_off = cs_bo.second;

  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_conv1d_silu_step_" + scalarToMetalTypeString(dt));
  GdnConv1dStepParamsHost params{
      static_cast<uint32_t>(B),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(K),
      w_kind,
      has_bias,
      b_kind,
      mask_kind,
      0u};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:cs_buf offset:cs_off atIndex:0];
      [enc setBuffer:buf_of(xc) offset:0 atIndex:1];
      [enc setBuffer:buf_of(wc) offset:0 atIndex:2];
      [enc setBuffer:buf_of(bias_buf) offset:0 atIndex:3];
      [enc setBuffer:buf_of(mask_buf) offset:0 atIndex:4];
      [enc setBuffer:buf_of(out) offset:0 atIndex:5];
      [enc setBytes:&params length:sizeof(params) atIndex:6];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
  return out;
}

P10_API Tensor gdn_decode_step_mps(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a,
    const Tensor& b, const Tensor& A_log, const Tensor& dt_bias, Tensor& state,
    const Tensor& norm_weight, const Tensor& z,
    const std::optional<Tensor>& active_mask, double scale, double eps,
    bool output_gate_sigmoid) {
  MpsNoGradGuard no_grad;
  TP_CHECK(state.device().is_mps() && state.is_contiguous() &&
               state.dtype() == DType::Float32 && state.dim() == 4,
           "gdn_decode_step_mps: state must be contiguous 4D MPS float32 [B, Hv, Dk, Dv]");
  const int64_t B = state.size(0);
  const int64_t H_v = state.size(1);
  const int64_t D_k = state.size(2);
  const int64_t D_v = state.size(3);
  TP_CHECK(D_k >= 1 && D_k <= 128 && D_v >= 1 && D_v <= 128,
           "gdn_decode_step_mps: D_k and D_v must be in [1, 128]");
  TP_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && z.dim() == 3,
           "gdn_decode_step_mps: q/k [B, Hk, Dk], v/z [B, Hv, Dv] must be 3D");
  const int64_t H_k = q.size(1);
  TP_CHECK(q.size(0) == B && k.size(0) == B && v.size(0) == B && z.size(0) == B &&
               k.size(1) == H_k && q.size(2) == D_k && k.size(2) == D_k &&
               v.size(1) == H_v && v.size(2) == D_v && z.size(1) == H_v &&
               z.size(2) == D_v && H_k > 0 && (H_v % H_k) == 0,
           "gdn_decode_step_mps: input shape mismatch");
  const DType dt = q.dtype();
  TP_CHECK(is_mps_float_dtype(dt) && k.dtype() == dt && v.dtype() == dt &&
               z.dtype() == dt,
           "gdn_decode_step_mps: q, k, v, z must share bf16/fp16/fp32 dtype");

  Tensor qc = materializeForGraph(q);
  Tensor kc = materializeForGraph(k);
  Tensor vc = materializeForGraph(v);
  Tensor zc = materializeForGraph(z);
  Tensor ac = materializeForGraph(a);
  Tensor bc = materializeForGraph(b);
  Tensor A_c = materializeForGraph(A_log);
  Tensor dtb_c = materializeForGraph(dt_bias);
  Tensor nw_c = materializeForGraph(norm_weight);
  TP_CHECK(ac.numel() == B * H_v && bc.numel() == B * H_v &&
               A_c.numel() == H_v && dtb_c.numel() == H_v &&
               nw_c.numel() == D_v,
           "gdn_decode_step_mps: parameter element count mismatch");

  const uint32_t a_kind = gdn_float_kind_mps(ac.dtype(), "gdn_decode_step_mps a");
  const uint32_t b_kind = gdn_float_kind_mps(bc.dtype(), "gdn_decode_step_mps b");
  const uint32_t A_kind = gdn_float_kind_mps(A_c.dtype(), "gdn_decode_step_mps A_log");
  const uint32_t dtb_kind = gdn_float_kind_mps(dtb_c.dtype(), "gdn_decode_step_mps dt_bias");
  const uint32_t nw_kind = gdn_float_kind_mps(nw_c.dtype(), "gdn_decode_step_mps norm_weight");
  Tensor mask_holder;
  const uint32_t mask_kind =
      gdn_mask_kind_mps(active_mask, mask_holder, B, "gdn_decode_step_mps");

  Tensor out = Tensor::empty({B, H_v, D_v}, dt, state.device());
  const int64_t total_bh = B * H_v;
  if (total_bh == 0) {
    return out;
  }
  const Tensor& mask_buf = (mask_kind != 0u) ? mask_holder : qc;
  auto st_bo = buf_and_offset(state);
  id<MTLBuffer> st_buf = st_bo.first;
  NSUInteger st_off = st_bo.second;
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gdn_decode_step_" + scalarToMetalTypeString(dt));
  GdnDecodeStepParamsHost params{
      static_cast<uint32_t>(H_k),
      static_cast<uint32_t>(H_v),
      static_cast<uint32_t>(H_v / H_k),
      static_cast<uint32_t>(D_k),
      static_cast<uint32_t>(D_v),
      a_kind,
      b_kind,
      A_kind,
      dtb_kind,
      nw_kind,
      mask_kind,
      output_gate_sigmoid ? 1u : 0u,
      static_cast<float>(scale),
      static_cast<float>(eps)};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(qc) offset:0 atIndex:0];
      [enc setBuffer:buf_of(kc) offset:0 atIndex:1];
      [enc setBuffer:buf_of(vc) offset:0 atIndex:2];
      [enc setBuffer:buf_of(ac) offset:0 atIndex:3];
      [enc setBuffer:buf_of(bc) offset:0 atIndex:4];
      [enc setBuffer:buf_of(A_c) offset:0 atIndex:5];
      [enc setBuffer:buf_of(dtb_c) offset:0 atIndex:6];
      [enc setBuffer:st_buf offset:st_off atIndex:7];
      [enc setBuffer:buf_of(nw_c) offset:0 atIndex:8];
      [enc setBuffer:buf_of(zc) offset:0 atIndex:9];
      [enc setBuffer:buf_of(mask_buf) offset:0 atIndex:10];
      [enc setBuffer:buf_of(out) offset:0 atIndex:11];
      [enc setBytes:&params length:sizeof(params) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total_bh), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// Fused SwiGLU / silu_mul / silu_and_mul (+ backward)
// ---------------------------------------------------------------------------

Tensor silu_mul_mps(const Tensor& gate, const Tensor& up) {
  TP_CHECK(gate.device().is_mps() && up.device().is_mps(),
           "fused_swiglu: inputs must be on MPS");
  const DType dt = gate.dtype();
  TP_CHECK(dt == up.dtype() && is_mps_float_dtype(dt),
           "fused_swiglu: inputs must share Float32/Float16/BFloat16 dtype");
  const auto g_sz = gate.sizes();
  const auto u_sz = up.sizes();
  TP_CHECK(g_sz.size() == u_sz.size() &&
               std::equal(g_sz.begin(), g_sz.end(), u_sz.begin()),
           "fused_swiglu: shape mismatch");

  Tensor g_tmp, u_tmp;
  const Tensor* gp = &gate;
  if (!gate.is_contiguous()) {
    g_tmp = materializeForGraph(gate);
    gp = &g_tmp;
  }
  const Tensor* up_p = &up;
  if (!up.is_contiguous()) {
    u_tmp = materializeForGraph(up);
    up_p = &u_tmp;
  }
  const std::vector<int64_t> out_sizes(g_sz.begin(), g_sz.end());
  Tensor out(out_sizes, dt, gp->device());
  const int64_t numel = out.numel();
  if (numel == 0) {
    return out;
  }

  auto g_bo = buf_and_offset(*gp);
  auto u_bo = buf_and_offset(*up_p);
  id<MTLBuffer> out_buf = buf_of(out);
  const int sw_sl = rope_dtype_slot(dt);
  const bool is_16b = (dt != DType::Float32);
  const bool use_v8 = is_16b && ((numel & 7) == 0) &&
                      ((g_bo.second & 15u) == 0u) &&
                      ((u_bo.second & 15u) == 0u);
  const bool can_v4 = !use_v8 &&
                      ((g_bo.second & (is_16b ? 7u : 15u)) == 0u) &&
                      ((u_bo.second & (is_16b ? 7u : 15u)) == 0u);
  if (!use_v8 && !can_v4) {
    if (g_bo.second != 0u) {
      g_tmp = materializeForGraph(*gp);
      gp = &g_tmp;
      g_bo = buf_and_offset(*gp);
    }
    if (u_bo.second != 0u) {
      u_tmp = materializeForGraph(*up_p);
      up_p = &u_tmp;
      u_bo = buf_and_offset(*up_p);
    }
  }

  MPSStream* stream = getCurrentMPSStream();
  if (use_v8) {
    static id<MTLComputePipelineState> swiglu_v8_cache[3] = {nil, nil, nil};
    static NSUInteger swiglu_v8_max_tg[3] = {0, 0, 0};
    id<MTLComputePipelineState> pso = swiglu_v8_cache[sw_sl];
    if (pso == nil) {
      pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          "fused_swiglu_fwd_v8_" + scalarToMetalTypeString(dt));
      mpsRegisterPsoAccessMask((__bridge void*)pso, 0x06u, 0x01u);
      swiglu_v8_max_tg[sw_sl] = [pso maxTotalThreadsPerThreadgroup];
      swiglu_v8_cache[sw_sl] = pso;
    }
    const uint32_t vec8_n = static_cast<uint32_t>(numel / 8);
    const NSUInteger grid_n = std::max<NSUInteger>(static_cast<NSUInteger>(vec8_n), 1u);
    const NSUInteger tg_cap = std::min<NSUInteger>(
        swiglu_v8_max_tg[sw_sl],
        (grid_n <= 1536u) ? 32u : ((grid_n <= 4096u) ? 64u : 256u));
    const NSUInteger tg_n = std::min<NSUInteger>(grid_n, tg_cap);
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:out_buf offset:0 atIndex:0];
    [enc setBuffer:g_bo.first offset:g_bo.second atIndex:1];
    [enc setBuffer:u_bo.first offset:u_bo.second atIndex:2];
    [enc setBytes:&vec8_n length:sizeof(vec8_n) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(grid_n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_n, 1, 1)];
    return out;
  }

  static id<MTLComputePipelineState> swiglu_fwd_cache[3] = {nil, nil, nil};
  static NSUInteger swiglu_fwd_max_tg[3] = {0, 0, 0};
  id<MTLComputePipelineState> pso = swiglu_fwd_cache[sw_sl];
  if (pso == nil) {
    pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        "fused_swiglu_fwd_" + scalarToMetalTypeString(dt));
    mpsRegisterPsoAccessMask((__bridge void*)pso, 0x06u, 0x01u);
    swiglu_fwd_max_tg[sw_sl] = [pso maxTotalThreadsPerThreadgroup];
    swiglu_fwd_cache[sw_sl] = pso;
  }
  const uint32_t n = static_cast<uint32_t>(numel);
  const uint32_t threads = (n + 3u) / 4u;
  const NSUInteger grid_n = std::max<NSUInteger>(static_cast<NSUInteger>(threads), 1u);
  const NSUInteger tg_cap = std::min<NSUInteger>(
      swiglu_fwd_max_tg[sw_sl], (grid_n <= 4096u) ? 64u : 256u);
  const NSUInteger tg_n = std::min<NSUInteger>(grid_n, tg_cap);
  {
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:out_buf offset:0 atIndex:0];
    [enc setBuffer:g_bo.first offset:g_bo.second atIndex:1];
    [enc setBuffer:u_bo.first offset:u_bo.second atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(grid_n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_n, 1, 1)];
  }
  return out;
}

std::tuple<Tensor, Tensor> silu_mul_backward_mps(const Tensor& grad,
                                                 const Tensor& gate,
                                                 const Tensor& up) {
  TP_CHECK(grad.device().is_mps() && gate.device().is_mps() &&
               up.device().is_mps(),
           "fused_swiglu_backward: inputs must be on MPS");
  TP_CHECK(gate.dtype() == up.dtype() && grad.dtype() == gate.dtype() &&
               is_mps_float_dtype(gate.dtype()),
           "fused_swiglu_backward: dtype mismatch");
  Tensor dy_c = materializeForGraph(grad);
  Tensor g_c = materializeForGraph(gate);
  Tensor u_c = materializeForGraph(up);
  const auto g_sizes = g_c.sizes();
  const std::vector<int64_t> shp(g_sizes.begin(), g_sizes.end());
  Tensor dg(shp, g_c.dtype(), g_c.device());
  Tensor du(shp, u_c.dtype(), u_c.device());
  if (g_c.numel() == 0) {
    return {dg, du};
  }
  static id<MTLComputePipelineState> swiglu_bwd_cache[3] = {nil, nil, nil};
  const int sl = rope_dtype_slot(g_c.dtype());
  id<MTLComputePipelineState> pso = swiglu_bwd_cache[sl];
  if (pso == nil) {
    pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        "fused_swiglu_bwd_" + scalarToMetalTypeString(g_c.dtype()));
    mpsRegisterPsoAccessMask((__bridge void*)pso, 0x1Cu, 0x03u);
    swiglu_bwd_cache[sl] = pso;
  }
  const uint32_t n = static_cast<uint32_t>(g_c.numel());
  id<MTLBuffer> dg_buf = buf_of(dg);
  id<MTLBuffer> du_buf = buf_of(du);
  id<MTLBuffer> dy_buf = buf_of(dy_c);
  id<MTLBuffer> g_buf = buf_of(g_c);
  id<MTLBuffer> u_buf = buf_of(u_c);
  MPSStream* stream = getCurrentMPSStream();
  {
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:dg_buf offset:0 atIndex:0];
    [enc setBuffer:du_buf offset:0 atIndex:1];
    [enc setBuffer:dy_buf offset:0 atIndex:2];
    [enc setBuffer:g_buf offset:0 atIndex:3];
    [enc setBuffer:u_buf offset:0 atIndex:4];
    [enc setBytes:&n length:sizeof(n) atIndex:5];
    mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
  }
  return {dg, du};
}

Tensor silu_and_mul_mps(const Tensor& input) {
  const DType dt = input.dtype();
  TP_CHECK(input.device().is_mps() && is_mps_float_dtype(dt) &&
               input.dim() >= 1 && (input.size(-1) & 1) == 0,
           "silu_and_mul: expected even last dim on MPS float tensor");
  Tensor in_c =
      input.is_contiguous() ? input : materializeForGraph(input);
  const auto in_sizes = in_c.sizes();
  std::vector<int64_t> out_shape(in_sizes.begin(), in_sizes.end());
  out_shape.back() /= 2;
  Tensor out(out_shape, dt, in_c.device());
  const int64_t out_numel = out.numel();
  if (out_numel == 0) {
    return out;
  }

  auto in_bo = buf_and_offset(in_c);
  id<MTLBuffer> out_buf = buf_of(out);
  const int64_t hw = out_shape.back();
  const int64_t rows = out_numel / hw;
  const int sl = rope_dtype_slot(dt);
  const bool is_16b = (dt != DType::Float32);
  const bool use_2d_v8 =
      is_16b && ((hw & 7) == 0) && ((in_bo.second & 15u) == 0u);
  const bool use_2d_v4 =
      !use_2d_v8 && ((hw & 3) == 0) &&
      ((in_bo.second & (is_16b ? 7u : 15u)) == 0u);

  MPSStream* stream = getCurrentMPSStream();
  if (use_2d_v8 || use_2d_v4) {
    static id<MTLComputePipelineState> sam_2d_cache[2][3] = {};
    const int vs = use_2d_v8 ? 0 : 1;
    id<MTLComputePipelineState> pso = sam_2d_cache[vs][sl];
    if (pso == nil) {
      pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          std::string(use_2d_v8 ? "silu_and_mul_fwd_2d_v8_"
                                : "silu_and_mul_fwd_2d_v4_") +
          scalarToMetalTypeString(dt));
      mpsRegisterPsoAccessMask((__bridge void*)pso, 0x02u, 0x01u);
      sam_2d_cache[vs][sl] = pso;
    }
    const uint32_t vec_w = use_2d_v8 ? 8u : 4u;
    const uint32_t vec_cols = static_cast<uint32_t>(hw / vec_w);
    SiluAndMul2DParamsHost params{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hw),
        vec_cols,
        0u};
    const NSUInteger gx = static_cast<NSUInteger>(vec_cols);
    const NSUInteger gy = static_cast<NSUInteger>(rows);
    const MTLSize tg =
        rope_3d_tg_size(gx, gy, 1u, [pso maxTotalThreadsPerThreadgroup]);
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:out_buf offset:0 atIndex:0];
    [enc setBuffer:in_bo.first offset:in_bo.second atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:tg];
    return out;
  }

  static id<MTLComputePipelineState> sam_1d_cache[3] = {nil, nil, nil};
  id<MTLComputePipelineState> pso = sam_1d_cache[sl];
  if (pso == nil) {
    pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        "silu_and_mul_fwd_" + scalarToMetalTypeString(dt));
    mpsRegisterPsoAccessMask((__bridge void*)pso, 0x02u, 0x01u);
    sam_1d_cache[sl] = pso;
  }
  const uint32_t out_n = static_cast<uint32_t>(out_numel);
  const uint32_t hw_u = static_cast<uint32_t>(hw);
  {
    std::lock_guard<std::mutex> lock(stream->mutex());
    id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
    [enc setComputePipelineState:pso];
    [enc setBuffer:out_buf offset:0 atIndex:0];
    [enc setBuffer:in_bo.first offset:in_bo.second atIndex:1];
    [enc setBytes:&out_n length:sizeof(out_n) atIndex:2];
    [enc setBytes:&hw_u length:sizeof(hw_u) atIndex:3];
    mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(out_n));
  }
  return out;
}

Tensor silu_and_mul_backward_mps(const Tensor& grad, const Tensor& input) {
  TP_CHECK(grad.device().is_mps() && input.device().is_mps() &&
               grad.dtype() == input.dtype() &&
               is_mps_float_dtype(input.dtype()),
           "silu_and_mul_backward: expected matching MPS float tensors");
  Tensor dy_c = materializeForGraph(grad);
  Tensor in_c = materializeForGraph(input);
  Tensor grad_in = Tensor::empty(
      static_cast<std::vector<int64_t>>(in_c.shape()), in_c.dtype(),
      in_c.device());
  if (dy_c.numel() == 0) {
    return grad_in;
  }
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "silu_and_mul_bwd_" + scalarToMetalTypeString(in_c.dtype()));
  const uint32_t out_n = static_cast<uint32_t>(dy_c.numel());
  const uint32_t hw = static_cast<uint32_t>(in_c.size(-1) / 2);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(grad_in) offset:0 atIndex:0];
      [enc setBuffer:buf_of(dy_c) offset:0 atIndex:1];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:2];
      [enc setBytes:&out_n length:sizeof(out_n) atIndex:3];
      [enc setBytes:&hw length:sizeof(hw) atIndex:4];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(out_n));
    }
  });
  return grad_in;
}

// ---------------------------------------------------------------------------
// Vision Spatial Ops: upsample_{nearest,bilinear,bicubic}2d & grid_sampler_2d
// ---------------------------------------------------------------------------

namespace {

Tensor upsample2d_dispatch(const Tensor& self,
                           const std::vector<int64_t>& output_size,
                           bool align_corners, std::optional<double> scales_h,
                           std::optional<double> scales_w,
                           const char* kernel_prefix, bool is_nearest) {
  TP_CHECK(self.device().is_mps() && self.dim() == 4 &&
               output_size.size() == 2 && is_mps_float_dtype(self.dtype()),
           "upsample2d: expected 4D MPS float32/float16/bfloat16 tensor");
  const int64_t N = self.size(0);
  const int64_t C = self.size(1);
  const int64_t in_H = self.size(2);
  const int64_t in_W = self.size(3);
  const int64_t out_H = output_size[0];
  const int64_t out_W = output_size[1];
  Tensor in_c = materializeForGraph(self);
  Tensor out = Tensor::empty({N, C, out_H, out_W}, in_c.dtype(), in_c.device());
  if (out.numel() == 0) {
    return out;
  }
  const float sh = is_nearest
      ? (scales_h.has_value() && *scales_h > 0.0
             ? static_cast<float>(1.0 / *scales_h)
             : static_cast<float>(in_H) / static_cast<float>(out_H))
      : compute_area_pixel_scale(in_H, out_H, align_corners, scales_h);
  const float sw = is_nearest
      ? (scales_w.has_value() && *scales_w > 0.0
             ? static_cast<float>(1.0 / *scales_w)
             : static_cast<float>(in_W) / static_cast<float>(out_W))
      : compute_area_pixel_scale(in_W, out_W, align_corners, scales_w);

  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      std::string(kernel_prefix) + scalarToMetalTypeString(in_c.dtype()));
  Upsample2dParamsHost params{static_cast<uint32_t>(N * C),
                              static_cast<uint32_t>(in_H),
                              static_cast<uint32_t>(in_W),
                              static_cast<uint32_t>(out_H),
                              static_cast<uint32_t>(out_W),
                              align_corners ? 1u : 0u,
                              sh,
                              sw};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(out) offset:0 atIndex:0];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:1];
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(out.numel()));
    }
  });
  return out;
}

} // namespace

Tensor upsample_nearest2d_mps(const Tensor& self,
                              const std::vector<int64_t>& output_size,
                              std::optional<double> scales_h,
                              std::optional<double> scales_w) {
  return upsample2d_dispatch(self, output_size, /*align_corners=*/false,
                             scales_h, scales_w, "upsample_nearest2d_",
                             /*is_nearest=*/true);
}

Tensor upsample_bilinear2d_mps(const Tensor& self,
                               const std::vector<int64_t>& output_size,
                               bool align_corners,
                               std::optional<double> scales_h,
                               std::optional<double> scales_w) {
  return upsample2d_dispatch(self, output_size, align_corners, scales_h,
                             scales_w, "upsample_bilinear2d_",
                             /*is_nearest=*/false);
}

Tensor upsample_bicubic2d_mps(const Tensor& self,
                              const std::vector<int64_t>& output_size,
                              bool align_corners,
                              std::optional<double> scales_h,
                              std::optional<double> scales_w) {
  return upsample2d_dispatch(self, output_size, align_corners, scales_h,
                             scales_w, "upsample_bicubic2d_",
                             /*is_nearest=*/false);
}

Tensor grid_sampler_2d_mps(const Tensor& input, const Tensor& grid,
                           int64_t interpolation_mode, int64_t padding_mode,
                           bool align_corners) {
  TP_CHECK(input.device().is_mps() && grid.device().is_mps() &&
               input.dim() == 4 && grid.dim() == 4 &&
               input.size(0) == grid.size(0) && grid.size(3) == 2,
           "grid_sampler_2d: expected 4D MPS input and [N, H_out, W_out, 2] grid");
  TP_CHECK(input.dtype() == grid.dtype() && is_mps_float_dtype(input.dtype()),
           "grid_sampler_2d: expected matching float32/float16/bfloat16 dtypes");
  Tensor in_c = materializeForGraph(input);
  Tensor grid_c = materializeForGraph(grid);
  const int64_t N = in_c.size(0);
  const int64_t C = in_c.size(1);
  const int64_t out_H = grid_c.size(1);
  const int64_t out_W = grid_c.size(2);
  Tensor out = Tensor::empty({N, C, out_H, out_W}, in_c.dtype(), in_c.device());
  const int64_t total_pixels = N * out_H * out_W;
  if (total_pixels == 0 || C == 0) {
    return out;
  }
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "grid_sampler_2d_" + scalarToMetalTypeString(in_c.dtype()));
  GridSampler2dParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(in_c.size(2)),
      static_cast<uint32_t>(in_c.size(3)),
      static_cast<uint32_t>(out_H),
      static_cast<uint32_t>(out_W),
      static_cast<uint32_t>(interpolation_mode),
      static_cast<uint32_t>(padding_mode),
      align_corners ? 1u : 0u,
      0u};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(out) offset:0 atIndex:0];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:1];
      [enc setBuffer:buf_of(grid_c) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total_pixels));
    }
  });
  return out;
}

Tensor upsample_nearest2d_backward_mps(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TP_CHECK(grad_output.device().is_mps() && grad_output.dim() == 4 &&
               output_size.size() >= 2 && input_size.size() >= 2 &&
               is_mps_float_dtype(grad_output.dtype()),
           "upsample_nearest2d_backward: expected 4D MPS float32/float16/bfloat16 tensor");
  const int64_t N = grad_output.size(0);
  const int64_t C = grad_output.size(1);
  const int64_t out_H = output_size[output_size.size() - 2];
  const int64_t out_W = output_size[output_size.size() - 1];
  const int64_t in_H = input_size[input_size.size() - 2];
  const int64_t in_W = input_size[input_size.size() - 1];
  Tensor go_c = materializeForGraph(grad_output);
  Tensor grad_in =
      Tensor::empty({N, C, in_H, in_W}, go_c.dtype(), go_c.device());
  if (grad_in.numel() == 0) {
    return grad_in;
  }
  if (go_c.numel() == 0 || out_H == 0 || out_W == 0) {
    return Tensor::zeros({N, C, in_H, in_W}, go_c.dtype(), go_c.device());
  }
  // Backward nearest index uses out/in scale (not inverted).
  const float sh = (scales_h.has_value() && *scales_h > 0.0)
      ? static_cast<float>(*scales_h)
      : static_cast<float>(static_cast<double>(out_H) /
                           static_cast<double>(in_H));
  const float sw = (scales_w.has_value() && *scales_w > 0.0)
      ? static_cast<float>(*scales_w)
      : static_cast<float>(static_cast<double>(out_W) /
                           static_cast<double>(in_W));
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "upsample_nearest2d_bwd_" + scalarToMetalTypeString(go_c.dtype()));
  Upsample2dParamsHost params{static_cast<uint32_t>(N * C),
                              static_cast<uint32_t>(in_H),
                              static_cast<uint32_t>(in_W),
                              static_cast<uint32_t>(out_H),
                              static_cast<uint32_t>(out_W),
                              0u,
                              sh,
                              sw};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(grad_in) offset:0 atIndex:0];
      [enc setBuffer:buf_of(go_c) offset:0 atIndex:1];
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(grad_in.numel()));
    }
  });
  return grad_in;
}

namespace {

Tensor upsample2d_atomic_bwd_dispatch(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w,
    const char* kernel_prefix) {
  TP_CHECK(grad_output.device().is_mps() && grad_output.dim() == 4 &&
               output_size.size() >= 2 && input_size.size() >= 2 &&
               is_mps_float_dtype(grad_output.dtype()),
           "upsample2d_backward: expected 4D MPS float32/float16/bfloat16 tensor");
  const int64_t N = grad_output.size(0);
  const int64_t C = grad_output.size(1);
  const int64_t out_H = output_size[output_size.size() - 2];
  const int64_t out_W = output_size[output_size.size() - 1];
  const int64_t in_H = input_size[input_size.size() - 2];
  const int64_t in_W = input_size[input_size.size() - 1];
  const DType dt = grad_output.dtype();
  Tensor go_c = materializeForGraph(grad_output);
  if (go_c.numel() == 0 || in_H == 0 || in_W == 0 || out_H == 0 || out_W == 0) {
    return Tensor::zeros({N, C, in_H, in_W}, dt, go_c.device());
  }
  const float sh = compute_area_pixel_scale(in_H, out_H, align_corners, scales_h);
  const float sw = compute_area_pixel_scale(in_W, out_W, align_corners, scales_w);

  // Accumulate into FP32 via native hardware atomic<float>, then cast back for
  // half/bfloat16 to avoid CAS contention and preserve accumulation precision.
  Tensor grad_in_f32 =
      Tensor::zeros({N, C, in_H, in_W}, DType::Float32, go_c.device());
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      std::string(kernel_prefix) + scalarToMetalTypeString(dt));
  Upsample2dParamsHost params{static_cast<uint32_t>(N * C),
                              static_cast<uint32_t>(in_H),
                              static_cast<uint32_t>(in_W),
                              static_cast<uint32_t>(out_H),
                              static_cast<uint32_t>(out_W),
                              align_corners ? 1u : 0u,
                              sh,
                              sw};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(grad_in_f32) offset:0 atIndex:0];
      [enc setBuffer:buf_of(go_c) offset:0 atIndex:1];
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(go_c.numel()));
    }
  });
  return (dt == DType::Float32) ? grad_in_f32 : grad_in_f32.to(dt);
}

} // namespace

Tensor upsample_bilinear2d_backward_mps(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w) {
  return upsample2d_atomic_bwd_dispatch(
      grad_output, output_size, input_size, align_corners, scales_h, scales_w,
      "upsample_bilinear2d_bwd_");
}

Tensor upsample_bicubic2d_backward_mps(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w) {
  return upsample2d_atomic_bwd_dispatch(
      grad_output, output_size, input_size, align_corners, scales_h, scales_w,
      "upsample_bicubic2d_bwd_");
}

std::tuple<Tensor, Tensor> grid_sampler_2d_backward_mps(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid,
    int64_t interpolation_mode, int64_t padding_mode, bool align_corners,
    const std::vector<bool>& output_mask) {
  TP_CHECK(grad_output.device().is_mps() && input.device().is_mps() &&
               grid.device().is_mps() && input.dim() == 4 && grid.dim() == 4 &&
               input.size(0) == grid.size(0) && grid.size(3) == 2,
           "grid_sampler_2d_backward: expected 4D MPS tensors");
  TP_CHECK(input.dtype() == grid.dtype() && grad_output.dtype() == input.dtype() &&
               is_mps_float_dtype(input.dtype()),
           "grid_sampler_2d_backward: expected matching float32/float16/bfloat16 dtypes");
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t in_H = input.size(2);
  const int64_t in_W = input.size(3);
  const int64_t out_H = grid.size(1);
  const int64_t out_W = grid.size(2);
  const DType dt = input.dtype();
  const bool need_gi = !output_mask.empty() && output_mask[0];
  const bool need_gg = output_mask.size() > 1 && output_mask[1];

  Tensor go_c = materializeForGraph(grad_output);
  Tensor in_c = materializeForGraph(input);
  Tensor grid_c = materializeForGraph(grid);

  const int64_t total_pixels = N * out_H * out_W;
  Tensor grad_grid = Tensor::zeros({N, out_H, out_W, 2}, dt, input.device());
  if (total_pixels == 0 || C == 0 || (!need_gi && !need_gg)) {
    Tensor grad_in = Tensor::zeros({N, C, in_H, in_W}, dt, input.device());
    return {grad_in, grad_grid};
  }

  Tensor grad_in_f32 = need_gi
      ? Tensor::zeros({N, C, in_H, in_W}, DType::Float32, input.device())
      : Tensor::zeros({1}, DType::Float32, input.device());
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "grid_sampler_2d_bwd_" + scalarToMetalTypeString(dt));
  GridSampler2dBwdParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(in_H),
      static_cast<uint32_t>(in_W),
      static_cast<uint32_t>(out_H),
      static_cast<uint32_t>(out_W),
      static_cast<uint32_t>(interpolation_mode),
      static_cast<uint32_t>(padding_mode),
      align_corners ? 1u : 0u,
      need_gi ? 1u : 0u,
      need_gg ? 1u : 0u,
      0u};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(grad_in_f32) offset:0 atIndex:0];
      [enc setBuffer:buf_of(grad_grid) offset:0 atIndex:1];
      [enc setBuffer:buf_of(go_c) offset:0 atIndex:2];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:3];
      [enc setBuffer:buf_of(grid_c) offset:0 atIndex:4];
      [enc setBytes:&params length:sizeof(params) atIndex:5];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total_pixels));
    }
  });
  Tensor grad_in = need_gi
      ? ((dt == DType::Float32) ? grad_in_f32 : grad_in_f32.to(dt))
      : Tensor::empty({N, C, in_H, in_W}, dt, input.device());
  return {grad_in, grad_grid};
}

// ---------------------------------------------------------------------------
// Native MPS RNN Sequence Ops (lstm, gru, rnn_tanh, rnn_relu)
// ---------------------------------------------------------------------------

namespace {

std::tuple<Tensor, Tensor> launch_lstm_cell_fwd_mps(
    const Tensor& igates, const Tensor& hgates, const Tensor& cx) {
  const int64_t N = cx.size(0);
  const int64_t H = cx.size(1);
  Tensor ig_c = materializeForGraph(igates);
  Tensor hg_c = materializeForGraph(hgates);
  Tensor cx_c = materializeForGraph(cx);
  Tensor hy = Tensor::empty({N, H}, cx_c.dtype(), cx_c.device());
  Tensor cy = Tensor::empty({N, H}, cx_c.dtype(), cx_c.device());
  if (N * H == 0) {
    return {hy, cy};
  }
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "lstm_cell_fwd_" + scalarToMetalTypeString(cx_c.dtype()));
  const uint32_t nu = static_cast<uint32_t>(N);
  const uint32_t hu = static_cast<uint32_t>(H);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(hy) offset:0 atIndex:0];
      [enc setBuffer:buf_of(cy) offset:0 atIndex:1];
      [enc setBuffer:buf_of(ig_c) offset:0 atIndex:2];
      [enc setBuffer:buf_of(hg_c) offset:0 atIndex:3];
      [enc setBuffer:buf_of(cx_c) offset:0 atIndex:4];
      [enc setBytes:&nu length:sizeof(nu) atIndex:5];
      [enc setBytes:&hu length:sizeof(hu) atIndex:6];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(N * H));
    }
  });
  return {hy, cy};
}

Tensor launch_gru_cell_fwd_mps(const Tensor& igates, const Tensor& hgates,
                               const Tensor& hx) {
  const int64_t N = hx.size(0);
  const int64_t H = hx.size(1);
  Tensor ig_c = materializeForGraph(igates);
  Tensor hg_c = materializeForGraph(hgates);
  Tensor hx_c = materializeForGraph(hx);
  Tensor hy = Tensor::empty({N, H}, hx_c.dtype(), hx_c.device());
  if (N * H == 0) {
    return hy;
  }
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "gru_cell_fwd_" + scalarToMetalTypeString(hx_c.dtype()));
  const uint32_t nu = static_cast<uint32_t>(N);
  const uint32_t hu = static_cast<uint32_t>(H);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(hy) offset:0 atIndex:0];
      [enc setBuffer:buf_of(ig_c) offset:0 atIndex:1];
      [enc setBuffer:buf_of(hg_c) offset:0 atIndex:2];
      [enc setBuffer:buf_of(hx_c) offset:0 atIndex:3];
      [enc setBytes:&nu length:sizeof(nu) atIndex:4];
      [enc setBytes:&hu length:sizeof(hu) atIndex:5];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(N * H));
    }
  });
  return hy;
}

// kind: 0=lstm, 1=gru, 2=rnn_tanh, 3=rnn_relu
std::tuple<Tensor, Tensor, Tensor> rnn_mps_impl(
    int kind, const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    bool bidirectional, bool batch_first, double dropout_p, bool training) {
  MpsNoGradGuard no_grad;
  TP_CHECK(input.device().is_mps() && is_mps_float_dtype(input.dtype()),
           "rnn: MPS expects float32/float16/bfloat16 input");
  if (hx.empty()) {
    TP_THROW(RuntimeError, "rnn: hx required");
  }
  if (kind == 0 && hx.size() != 2) {
    TP_THROW(RuntimeError, "lstm expects two hidden states");
  }

  Tensor x = batch_first ? input.transpose(0, 1).contiguous()
                         : input.contiguous();
  const int64_t T = x.size(0);
  const int64_t N = x.size(1);
  const int64_t L = num_layers;
  const int64_t dirs = bidirectional ? 2 : 1;
  const int64_t H = hx[0].size(-1);
  const DType dt = x.dtype();

  if (T == 0 || N == 0) {
    std::vector<int64_t> out_shape = batch_first
        ? std::vector<int64_t>{N, T, H * dirs}
        : std::vector<int64_t>{T, N, H * dirs};
    return {Tensor::empty(out_shape, dt, x.device()),
            hx[0].clone(),
            kind == 0 ? hx[1].clone() : Tensor()};
  }

  Tensor hn_out = Tensor::zeros({L * dirs, N, H}, hx[0].dtype(), x.device());
  Tensor cn_out = (kind == 0)
      ? Tensor::zeros({L * dirs, N, H}, hx[1].dtype(), x.device())
      : Tensor();

  size_t ppi = 0;
  auto param_at = [&]() -> const Tensor& { return params.at(ppi++); };

  for (int64_t layer = 0; layer < L; ++layer) {
    std::vector<Tensor> dir_outs;
    dir_outs.reserve(static_cast<size_t>(dirs));
    for (int64_t dir = 0; dir < dirs; ++dir) {
      const int64_t state_idx = layer * dirs + dir;
      Tensor h = hx[0].select(0, state_idx).contiguous();
      Tensor c = (kind == 0) ? hx[1].select(0, state_idx).contiguous() : h;

      const Tensor& w_ih = param_at();
      const Tensor& w_hh = param_at();
      Tensor b_ih, b_hh;
      if (has_biases) {
        b_ih = param_at();
        b_hh = param_at();
        if (!b_ih.defined() || b_ih.numel() == 0) b_ih = Tensor();
        if (!b_hh.defined() || b_hh.numel() == 0) b_hh = Tensor();
      }

      // Fuse input projection across all timesteps into one GEMM:
      // [T*N, feat] @ [feat, G] -> [T*N, G].
      Tensor x2d = x.reshape({T * N, x.size(2)});
      Tensor in_gates = ops::mm(x2d, ops::t(w_ih));
      if (b_ih.defined() && b_ih.numel() > 0) {
        in_gates = ops::add(in_gates, b_ih, Scalar(1));
      }
      Tensor w_hh_t = ops::t(w_hh);

      Tensor dir_out = Tensor::empty({T, N, H}, dt, x.device());
      for (int64_t t = 0; t < T; ++t) {
        const int64_t tt = (dir == 0) ? t : (T - 1 - t);
        Tensor ig_row = in_gates.narrow(0, tt * N, N);
        Tensor hg_row = ops::mm(h, w_hh_t);
        if (b_hh.defined() && b_hh.numel() > 0) {
          hg_row = ops::add(hg_row, b_hh, Scalar(1));
        }
        if (kind == 0) {
          auto [hy, cy] = launch_lstm_cell_fwd_mps(ig_row, hg_row, c);
          h = hy;
          c = cy;
        } else if (kind == 1) {
          h = launch_gru_cell_fwd_mps(ig_row, hg_row, h);
        } else {
          Tensor gates = ops::add(ig_row, hg_row, Scalar(1));
          h = (kind == 2) ? ops::tanh(gates) : ops::relu(gates);
        }
        dir_out.select(0, tt).copy_(h);
      }
      hn_out.select(0, state_idx).copy_(h);
      if (kind == 0) {
        cn_out.select(0, state_idx).copy_(c);
      }
      dir_outs.push_back(dir_out);
    }
    x = (dirs == 1) ? dir_outs[0] : ops::cat({dir_outs[0], dir_outs[1]}, 2);
    if (dropout_p != 0.0 && training && layer < L - 1) {
      x = ops::dropout(x, dropout_p, true);
    }
  }
  Tensor y = batch_first ? x.transpose(0, 1).contiguous() : x;
  return {y, hn_out, cn_out};
}

} // namespace

P10_API std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
mps_lstm_fwd(
    const Tensor& input, const Tensor& h0, const Tensor& c0,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    bool bidirectional, bool batch_first, bool save_for_bwd);

std::tuple<Tensor, Tensor, Tensor> lstm_mps(
    const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    double dropout_p, bool training, bool bidirectional, bool batch_first) {
  if (hx.size() == 2 && input.dim() == 3 &&
      hx[0].size(-1) == hx[1].size(-1) &&
      (dropout_p == 0.0 || !training || num_layers <= 1)) {
    auto res = mps_lstm_fwd(input, hx[0], hx[1], params, has_biases,
                            num_layers, bidirectional, batch_first,
                            /*save_for_bwd=*/false);
    return {std::get<0>(res), std::get<1>(res), std::get<2>(res)};
  }
  return rnn_mps_impl(0, input, hx, params, has_biases, num_layers,
                      bidirectional, batch_first, dropout_p, training);
}

std::tuple<Tensor, Tensor> gru_mps(
    const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    double dropout_p, bool training, bool bidirectional, bool batch_first) {
  auto r = rnn_mps_impl(1, input, hx, params, has_biases, num_layers,
                        bidirectional, batch_first, dropout_p, training);
  return {std::get<0>(r), std::get<1>(r)};
}

std::tuple<Tensor, Tensor> rnn_tanh_mps(
    const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    double dropout_p, bool training, bool bidirectional, bool batch_first) {
  auto r = rnn_mps_impl(2, input, hx, params, has_biases, num_layers,
                        bidirectional, batch_first, dropout_p, training);
  return {std::get<0>(r), std::get<1>(r)};
}

std::tuple<Tensor, Tensor> rnn_relu_mps(
    const Tensor& input, const std::vector<Tensor>& hx,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    double dropout_p, bool training, bool bidirectional, bool batch_first) {
  auto r = rnn_mps_impl(3, input, hx, params, has_biases, num_layers,
                        bidirectional, batch_first, dropout_p, training);
  return {std::get<0>(r), std::get<1>(r)};
}

namespace {

int lstm_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    default: return -1;
  }
}

id<MTLComputePipelineState> get_lstm_fused_pso(bool is_bwd, DType dt) {
  const int slot = lstm_dtype_slot(dt);
  TP_CHECK(slot >= 0,
           "_thnn_fused_lstm_cell: MPS supports float32/float16/bfloat16");
  static id<MTLComputePipelineState> fwd_psos[3] = {nil, nil, nil};
  static id<MTLComputePipelineState> bwd_psos[3] = {nil, nil, nil};
  id<MTLComputePipelineState>* cache = is_bwd ? bwd_psos : fwd_psos;
  if (cache[slot] == nil) {
    const std::string name =
        (is_bwd ? "lstm_fused_cell_bwd_" : "lstm_fused_cell_fwd_ws_") +
        scalarToMetalTypeString(dt);
    cache[slot] =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(name);
  }
  return cache[slot];
}

} // namespace

std::tuple<Tensor, Tensor, Tensor> thnn_fused_lstm_cell_mps(
    const Tensor& input_gates, const Tensor& hidden_gates, const Tensor& cx,
    const std::optional<Tensor>& input_bias,
    const std::optional<Tensor>& hidden_bias) {
  const DType dt = cx.dtype();
  const bool is_1d = (cx.dim() == 1);
  const int64_t N = is_1d ? 1 : cx.size(0);
  const int64_t H = is_1d ? cx.size(0) : cx.size(1);

  Tensor ig = materializeForGraph(
      (input_gates.dtype() == dt) ? input_gates : input_gates.to(dt));
  const bool has_hg = hidden_gates.defined() && hidden_gates.numel() > 0;
  Tensor hg = has_hg
                  ? materializeForGraph((hidden_gates.dtype() == dt)
                                            ? hidden_gates
                                            : hidden_gates.to(dt))
                  : ig;
  Tensor cx_c = materializeForGraph(cx);
  const bool has_bi = input_bias.has_value() && input_bias->defined() &&
                      input_bias->numel() > 0;
  const bool has_bh = hidden_bias.has_value() && hidden_bias->defined() &&
                      hidden_bias->numel() > 0;
  Tensor bi = has_bi
                  ? materializeForGraph(
                        (input_bias->dtype() == dt) ? *input_bias : input_bias->to(dt))
                  : ig;
  Tensor bh = has_bh
                  ? materializeForGraph(
                        (hidden_bias->dtype() == dt) ? *hidden_bias : hidden_bias->to(dt))
                  : ig;

  const std::vector<int64_t> state_shape =
      is_1d ? std::vector<int64_t>{H} : std::vector<int64_t>{N, H};
  const std::vector<int64_t> ws_shape =
      is_1d ? std::vector<int64_t>{4 * H} : std::vector<int64_t>{N, 4 * H};
  Tensor hy = Tensor::empty(state_shape, dt, cx.device());
  Tensor cy = Tensor::empty(state_shape, dt, cx.device());
  Tensor ws = Tensor::empty(ws_shape, dt, cx.device());

  const uint32_t total = static_cast<uint32_t>(N * H);
  if (total == 0) {
    return {hy, cy, ws};
  }
  const uint32_t n_u = static_cast<uint32_t>(N);
  const uint32_t h_u = static_cast<uint32_t>(H);
  const uint32_t flags = (has_hg ? 1u : 0u) | (has_bi ? 2u : 0u) | (has_bh ? 4u : 0u);
  auto pso = get_lstm_fused_pso(/*is_bwd=*/false, dt);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_of(hy) offset:0 atIndex:0];
      [enc setBuffer:buf_of(cy) offset:0 atIndex:1];
      [enc setBuffer:buf_of(ws) offset:0 atIndex:2];
      [enc setBuffer:buf_of(ig) offset:0 atIndex:3];
      [enc setBuffer:buf_of(hg) offset:0 atIndex:4];
      [enc setBuffer:buf_of(cx_c) offset:0 atIndex:5];
      [enc setBuffer:buf_of(bi) offset:0 atIndex:6];
      [enc setBuffer:buf_of(bh) offset:0 atIndex:7];
      [enc setBytes:&n_u length:sizeof(n_u) atIndex:8];
      [enc setBytes:&h_u length:sizeof(h_u) atIndex:9];
      [enc setBytes:&flags length:sizeof(flags) atIndex:10];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
  return {hy, cy, ws};
}

std::tuple<Tensor, Tensor, Tensor> thnn_fused_lstm_cell_backward_impl_mps(
    const std::optional<Tensor>& grad_hy,
    const std::optional<Tensor>& grad_cy, const Tensor& cx, const Tensor& cy,
    const Tensor& workspace, bool has_bias) {
  const DType dt = cx.dtype();
  const bool is_1d = (cx.dim() == 1);
  const int64_t N = is_1d ? 1 : cx.size(0);
  const int64_t H = is_1d ? cx.size(0) : cx.size(1);

  const bool has_ghy = grad_hy.has_value() && grad_hy->defined();
  const bool has_gcy = grad_cy.has_value() && grad_cy->defined();
  const std::vector<int64_t> state_shape =
      is_1d ? std::vector<int64_t>{H} : std::vector<int64_t>{N, H};
  const std::vector<int64_t> gate_shape =
      is_1d ? std::vector<int64_t>{4 * H} : std::vector<int64_t>{N, 4 * H};

  if (!has_ghy && !has_gcy) {
    Tensor z_g = Tensor::zeros(gate_shape, dt, cx.device());
    Tensor z_c = Tensor::zeros(state_shape, dt, cx.device());
    Tensor z_b = has_bias ? Tensor::zeros({4 * H}, dt, cx.device()) : Tensor();
    return {z_g, z_c, z_b};
  }

  Tensor cx_c = materializeForGraph(cx);
  Tensor cy_c = materializeForGraph((cy.dtype() == dt) ? cy : cy.to(dt));
  Tensor ws_c =
      materializeForGraph((workspace.dtype() == dt) ? workspace : workspace.to(dt));
  Tensor ghy_c =
      has_ghy ? materializeForGraph((grad_hy->dtype() == dt) ? *grad_hy : grad_hy->to(dt))
              : cx_c;
  Tensor gcy_c =
      has_gcy ? materializeForGraph((grad_cy->dtype() == dt) ? *grad_cy : grad_cy->to(dt))
              : cx_c;

  Tensor dgates = Tensor::empty(gate_shape, dt, cx.device());
  Tensor dcx = Tensor::empty(state_shape, dt, cx.device());

  const uint32_t total = static_cast<uint32_t>(N * H);
  if (total > 0) {
    const uint32_t n_u = static_cast<uint32_t>(N);
    const uint32_t h_u = static_cast<uint32_t>(H);
    const uint32_t flags = (has_ghy ? 1u : 0u) | (has_gcy ? 2u : 0u);
    auto pso = get_lstm_fused_pso(/*is_bwd=*/true, dt);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf_of(dgates) offset:0 atIndex:0];
        [enc setBuffer:buf_of(dcx) offset:0 atIndex:1];
        [enc setBuffer:buf_of(ghy_c) offset:0 atIndex:2];
        [enc setBuffer:buf_of(gcy_c) offset:0 atIndex:3];
        [enc setBuffer:buf_of(cx_c) offset:0 atIndex:4];
        [enc setBuffer:buf_of(cy_c) offset:0 atIndex:5];
        [enc setBuffer:buf_of(ws_c) offset:0 atIndex:6];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:7];
        [enc setBytes:&h_u length:sizeof(h_u) atIndex:8];
        [enc setBytes:&flags length:sizeof(flags) atIndex:9];
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
      }
    });
  }

  Tensor dbias;
  if (has_bias) {
    dbias = is_1d ? dgates : ops::sum(dgates, {0}, false);
  }
  return {dgates, dcx, dbias};
}

namespace {

struct HostLstmSmallGemmParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t pad0;
};

struct HostValidateAllParams {
  uint32_t numel;
  uint32_t mode;
  float lo_f;
  float hi_f;
  int64_t lo_i;
  int64_t hi_i;
};

struct HostCategoricalSampleParams {
  uint32_t rows;
  uint32_t K;
  uint32_t num_samples;
  uint32_t from_logits;
};

// kind: 0=lstm_cell_bwd_accum, 1=lstm_bi_concat_rev, 2=lstm_bi_split,
//       3=lstm_small_gemm_nt, 4=lstm_small_gemm_nn, 5=lstm_small_gemm_tn,
//       6=lstm_copy_1d, 7=categorical_sample
id<MTLComputePipelineState> get_lstm_seq_pso(int kind, DType dt) {
  const int slot = lstm_dtype_slot(dt);
  TP_CHECK(slot >= 0,
           "_mps_lstm: MPS supports float32/float16/bfloat16");
  static id<MTLComputePipelineState> psos[8][3] = {
      {nil, nil, nil}, {nil, nil, nil}, {nil, nil, nil}, {nil, nil, nil},
      {nil, nil, nil}, {nil, nil, nil}, {nil, nil, nil}, {nil, nil, nil},
  };
  if (psos[kind][slot] == nil) {
    static constexpr const char* kPrefixes[8] = {
        "lstm_cell_bwd_accum_",
        "lstm_bi_concat_rev_",
        "lstm_bi_split_",
        "lstm_small_gemm_nt_",
        "lstm_small_gemm_nn_",
        "lstm_small_gemm_tn_",
        "lstm_copy_1d_",
        "categorical_sample_",
    };
    const std::string name =
        std::string(kPrefixes[kind]) + scalarToMetalTypeString(dt);
    psos[kind][slot] =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(name);
  }
  return psos[kind][slot];
}

// Selects optimal coalesced small-GEMM kernel for LSTM recurrence:
//   - half/bfloat on Metal 4 MPP: 32x32 2-SG hardware matmul2d (64 threads)
//   - float (and Metal 3.2 fallback): 16x16 1-SG barrier-free simdgroup_float8x8
//     (32 threads, padded smem, 4x more TGs for small N).
// op_kind: 0=nt, 1=nn, 2=tn
void get_lstm_small_gemm_dispatch(int op_kind, DType dt,
                                  id<MTLComputePipelineState>& pso_out,
                                  int64_t& tile_dim_out,
                                  NSUInteger& tg_threads_out) {
  const int slot = lstm_dtype_slot(dt);
  TP_CHECK(slot >= 0, "_mps_lstm: MPS supports float32/float16/bfloat16");
  if (dt == DType::Float16 || dt == DType::BFloat16) {
    static id<MTLComputePipelineState> mpp_psos[3][2] = {
        {nil, nil}, {nil, nil}, {nil, nil}};
    static bool mpp_probed[3][2] = {
        {false, false}, {false, false}, {false, false}};
    const int f16_slot = (dt == DType::Float16) ? 0 : 1;
    if (!mpp_probed[op_kind][f16_slot]) {
      static constexpr const char* kMppPrefixes[3] = {
          "lstm_small_gemm_mpp_nt_",
          "lstm_small_gemm_mpp_nn_",
          "lstm_small_gemm_mpp_tn_",
      };
      const std::string name =
          std::string(kMppPrefixes[op_kind]) + scalarToMetalTypeString(dt);
      auto& lib = MetalShaderLibrary::getBundledLibrary();
      if (lib.hasFunction(name)) {
        mpp_psos[op_kind][f16_slot] = lib.getPipelineStateForFunc(name);
      }
      mpp_probed[op_kind][f16_slot] = true;
    }
    if (mpp_psos[op_kind][f16_slot] != nil) {
      pso_out = mpp_psos[op_kind][f16_slot];
      tile_dim_out = 32;
      tg_threads_out = 64;
      return;
    }
  }
  pso_out = get_lstm_seq_pso(3 + op_kind, dt);
  tile_dim_out = 16;
  tg_threads_out = 32;
}

int validate_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    case DType::Int64: return 3;
    case DType::Int32: return 4;
    case DType::Bool: return 5;
    default: return -1;
  }
}

id<MTLComputePipelineState> get_validate_all_pso(DType dt) {
  const int slot = validate_dtype_slot(dt);
  if (slot < 0) {
    return nil;
  }
  static id<MTLComputePipelineState> psos[6] = {
      nil, nil, nil, nil, nil, nil};
  if (psos[slot] == nil) {
    static constexpr const char* kNames[6] = {
        "validate_all_float",
        "validate_all_half",
        "validate_all_bfloat",
        "validate_all_long",
        "validate_all_int",
        "validate_all_bool",
    };
    psos[slot] =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
            kNames[slot]);
  }
  return psos[slot];
}

void launch_lstm_fused_cell_fwd_raw(
    DType dt,
    id<MTLBuffer> hy_buf, NSUInteger hy_off,
    id<MTLBuffer> cy_buf, NSUInteger cy_off,
    id<MTLBuffer> ws_buf, NSUInteger ws_off,
    id<MTLBuffer> ig_buf, NSUInteger ig_off,
    id<MTLBuffer> hg_buf, NSUInteger hg_off,
    id<MTLBuffer> cx_buf, NSUInteger cx_off,
    id<MTLBuffer> bi_buf, NSUInteger bi_off,
    id<MTLBuffer> bh_buf, NSUInteger bh_off,
    uint32_t N, uint32_t H, uint32_t flags) {
  const uint32_t total = N * H;
  if (total == 0u) {
    return;
  }
  auto pso = get_lstm_fused_pso(/*is_bwd=*/false, dt);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:hy_buf offset:hy_off atIndex:0];
      [enc setBuffer:cy_buf offset:cy_off atIndex:1];
      [enc setBuffer:ws_buf offset:ws_off atIndex:2];
      [enc setBuffer:ig_buf offset:ig_off atIndex:3];
      [enc setBuffer:hg_buf offset:hg_off atIndex:4];
      [enc setBuffer:cx_buf offset:cx_off atIndex:5];
      [enc setBuffer:bi_buf offset:bi_off atIndex:6];
      [enc setBuffer:bh_buf offset:bh_off atIndex:7];
      [enc setBytes:&N length:sizeof(N) atIndex:8];
      [enc setBytes:&H length:sizeof(H) atIndex:9];
      [enc setBytes:&flags length:sizeof(flags) atIndex:10];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
}

void launch_lstm_cell_bwd_accum_raw(
    DType dt,
    id<MTLBuffer> dg_buf, NSUInteger dg_off,
    id<MTLBuffer> dcx_buf, NSUInteger dcx_off,
    id<MTLBuffer> gy_buf, NSUInteger gy_off,
    id<MTLBuffer> dh_buf, NSUInteger dh_off,
    id<MTLBuffer> dc_buf, NSUInteger dc_off,
    id<MTLBuffer> cx_buf, NSUInteger cx_off,
    id<MTLBuffer> cy_buf, NSUInteger cy_off,
    id<MTLBuffer> ws_buf, NSUInteger ws_off,
    uint32_t N, uint32_t H, uint32_t flags) {
  const uint32_t total = N * H;
  if (total == 0u) {
    return;
  }
  auto pso = get_lstm_seq_pso(/*kind=*/0, dt);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:dg_buf offset:dg_off atIndex:0];
      [enc setBuffer:dcx_buf offset:dcx_off atIndex:1];
      [enc setBuffer:gy_buf offset:gy_off atIndex:2];
      [enc setBuffer:dh_buf offset:dh_off atIndex:3];
      [enc setBuffer:dc_buf offset:dc_off atIndex:4];
      [enc setBuffer:cx_buf offset:cx_off atIndex:5];
      [enc setBuffer:cy_buf offset:cy_off atIndex:6];
      [enc setBuffer:ws_buf offset:ws_off atIndex:7];
      [enc setBytes:&N length:sizeof(N) atIndex:8];
      [enc setBytes:&H length:sizeof(H) atIndex:9];
      [enc setBytes:&flags length:sizeof(flags) atIndex:10];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
}

void launch_lstm_bi_concat_rev(const Tensor& y_out,
                               const Tensor& y_fwd,
                               const Tensor& y_rev_step,
                               int64_t T, int64_t N, int64_t H) {
  const uint32_t total = static_cast<uint32_t>(T * N * H);
  if (total == 0u) {
    return;
  }
  const auto out_bo = buf_and_offset(y_out);
  id<MTLBuffer> out_buf = out_bo.first;
  const NSUInteger out_off = out_bo.second;
  const auto fwd_bo = buf_and_offset(y_fwd);
  id<MTLBuffer> fwd_buf = fwd_bo.first;
  const NSUInteger fwd_off = fwd_bo.second;
  const auto rev_bo = buf_and_offset(y_rev_step);
  id<MTLBuffer> rev_buf = rev_bo.first;
  const NSUInteger rev_off = rev_bo.second;
  const uint32_t t_u = static_cast<uint32_t>(T);
  const uint32_t n_u = static_cast<uint32_t>(N);
  const uint32_t h_u = static_cast<uint32_t>(H);
  auto pso = get_lstm_seq_pso(/*kind=*/1, y_out.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:out_buf offset:out_off atIndex:0];
      [enc setBuffer:fwd_buf offset:fwd_off atIndex:1];
      [enc setBuffer:rev_buf offset:rev_off atIndex:2];
      [enc setBytes:&t_u length:sizeof(t_u) atIndex:3];
      [enc setBytes:&n_u length:sizeof(n_u) atIndex:4];
      [enc setBytes:&h_u length:sizeof(h_u) atIndex:5];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
}

void launch_lstm_bi_split(const Tensor& gy_fwd,
                          const Tensor& gy_rev,
                          const Tensor& grad_y,
                          int64_t T, int64_t N, int64_t H) {
  const uint32_t total = static_cast<uint32_t>(T * N * H);
  if (total == 0u) {
    return;
  }
  const auto fwd_bo = buf_and_offset(gy_fwd);
  id<MTLBuffer> fwd_buf = fwd_bo.first;
  const NSUInteger fwd_off = fwd_bo.second;
  const auto rev_bo = buf_and_offset(gy_rev);
  id<MTLBuffer> rev_buf = rev_bo.first;
  const NSUInteger rev_off = rev_bo.second;
  const auto gy_bo = buf_and_offset(grad_y);
  id<MTLBuffer> gy_buf = gy_bo.first;
  const NSUInteger gy_off = gy_bo.second;
  const uint32_t t_u = static_cast<uint32_t>(T);
  const uint32_t n_u = static_cast<uint32_t>(N);
  const uint32_t h_u = static_cast<uint32_t>(H);
  auto pso = get_lstm_seq_pso(/*kind=*/2, grad_y.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:fwd_buf offset:fwd_off atIndex:0];
      [enc setBuffer:rev_buf offset:rev_off atIndex:1];
      [enc setBuffer:gy_buf offset:gy_off atIndex:2];
      [enc setBytes:&t_u length:sizeof(t_u) atIndex:3];
      [enc setBytes:&n_u length:sizeof(n_u) atIndex:4];
      [enc setBytes:&h_u length:sizeof(h_u) atIndex:5];
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
}

} // namespace

// Native C++ sequence-level MPS LSTM forward (multi-layer & bidirectional).
// Pre-computes input projections in one batched GEMM per direction and executes
// the T-step recurrence completely in C++ with zero intermediate per-step copies.
P10_API std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
mps_lstm_fwd(
    const Tensor& input, const Tensor& h0, const Tensor& c0,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    bool bidirectional, bool batch_first, bool save_for_bwd) {
  MpsNoGradGuard no_grad;
  TP_CHECK(input.device().is_mps() && is_mps_float_dtype(input.dtype()) &&
               input.dim() == 3,
           "_mps_lstm_fwd: expected 3D MPS float32/float16/bfloat16 input");
  TP_CHECK(h0.device().is_mps() && c0.device().is_mps() &&
               h0.dim() == 3 && c0.dim() == 3,
           "_mps_lstm_fwd: expected 3D MPS h0 and c0");

  const DType dt = input.dtype();
  const Device dev = input.device();
  const int64_t T = batch_first ? input.size(1) : input.size(0);
  const int64_t N = batch_first ? input.size(0) : input.size(1);
  const int64_t feat0 = input.size(2);
  const int64_t L = num_layers;
  const int64_t D = bidirectional ? 2 : 1;
  const int64_t total_dirs = L * D;
  const int64_t H = c0.size(2);
  TP_CHECK(h0.size(0) == total_dirs && h0.size(1) == N && h0.size(2) == H &&
               c0.size(0) == total_dirs && c0.size(1) == N,
           "_mps_lstm_fwd: hidden state shape mismatch");
  const size_t pstride = has_biases ? 4u : 2u;
  TP_CHECK(params.size() == static_cast<size_t>(total_dirs) * pstride,
           "_mps_lstm_fwd: params count mismatch");

  if (T == 0 || N == 0) {
    std::vector<int64_t> out_shape = batch_first
        ? std::vector<int64_t>{N, T, H * D}
        : std::vector<int64_t>{T, N, H * D};
    Tensor empty_s = Tensor::empty({0}, dt, dev);
    return {Tensor::empty(out_shape, dt, dev), h0.clone(), c0.clone(),
            empty_s, empty_s, empty_s, empty_s};
  }

  Tensor x;
  if (batch_first) {
    if (T == 1) {
      x = materializeForGraph(input).reshape({1, N, feat0});
    } else {
      x = input.transpose(0, 1).contiguous();
    }
  } else {
    x = materializeForGraph(input);
  }
  Tensor h0_c = materializeForGraph(h0);
  Tensor c0_c = materializeForGraph(c0);

  const NSUInteger elem_bytes = static_cast<NSUInteger>(x.itemsize());
  const NSUInteger step_nh_bytes = static_cast<NSUInteger>(N * H) * elem_bytes;
  const NSUInteger step_n4h_bytes =
      static_cast<NSUInteger>(N * 4 * H) * elem_bytes;

  Tensor hn_out = Tensor::empty({total_dirs, N, H}, dt, dev);
  Tensor cn_out = Tensor::empty({total_dirs, N, H}, dt, dev);
  Tensor h_all_save = save_for_bwd
      ? Tensor::empty({total_dirs, T + 1, N, H}, dt, dev)
      : Tensor::empty({0}, dt, dev);
  Tensor c_all_save = save_for_bwd
      ? Tensor::empty({total_dirs, T + 1, N, H}, dt, dev)
      : Tensor::empty({0}, dt, dev);
  Tensor ws_all_save = save_for_bwd
      ? Tensor::empty({total_dirs, T, N, 4 * H}, dt, dev)
      : Tensor::empty({0}, dt, dev);
  Tensor layer_inputs_save = (save_for_bwd && L > 1 && D == 2)
      ? Tensor::empty({L - 1, T, N, 2 * H}, dt, dev)
      : Tensor::empty({0}, dt, dev);

  // Reusable inference scratch buffers (allocated only when !save_for_bwd).
  Tensor c_ping_inf =
      save_for_bwd ? Tensor() : Tensor::empty({2, N, H}, dt, dev);
  Tensor ws_scratch_inf =
      save_for_bwd ? Tensor() : Tensor::empty({N, 4 * H}, dt, dev);

  const bool use_small_gemm = (N <= 128 && H <= 512);
  Tensor hg_scratch =
      use_small_gemm ? Tensor::empty({N, 4 * H}, dt, dev) : Tensor();
  id<MTLBuffer> hg_scratch_buf = nil;
  NSUInteger hg_scratch_off = 0;
  if (use_small_gemm) {
    const auto hg_s_bo = buf_and_offset(hg_scratch);
    hg_scratch_buf = hg_s_bo.first;
    hg_scratch_off = hg_s_bo.second;
  }

  const auto h0_bo = buf_and_offset(h0_c);
  id<MTLBuffer> h0_buf = h0_bo.first;
  const NSUInteger h0_base_off = h0_bo.second;
  const auto c0_bo = buf_and_offset(c0_c);
  id<MTLBuffer> c0_buf = c0_bo.first;
  const NSUInteger c0_base_off = c0_bo.second;
  const auto hn_bo = buf_and_offset(hn_out);
  id<MTLBuffer> hn_buf = hn_bo.first;
  const NSUInteger hn_base_off = hn_bo.second;
  const auto cn_bo = buf_and_offset(cn_out);
  id<MTLBuffer> cn_buf = cn_bo.first;
  const NSUInteger cn_base_off = cn_bo.second;

  for (int64_t layer = 0; layer < L; ++layer) {
    if (save_for_bwd && D == 2 && layer > 0) {
      layer_inputs_save.select(0, layer - 1).copy_(x);
    }
    const int64_t feat_l = x.size(2);
    Tensor x2d = x.reshape({T * N, feat_l});
    Tensor h_dir_seqs[2];

    for (int64_t dir = 0; dir < D; ++dir) {
      const int64_t state_idx = layer * D + dir;
      const size_t pbase = static_cast<size_t>(state_idx) * pstride;
      const Tensor& w_ih = params[pbase];
      const Tensor& w_hh = params[pbase + 1u];

      bool has_bi = false;
      bool has_bh = false;
      Tensor bi_c;
      Tensor bh_c;
      if (has_biases) {
        const Tensor& b_ih = params[pbase + 2u];
        const Tensor& b_hh = params[pbase + 3u];
        if (b_ih.defined() && b_ih.numel() > 0) {
          bi_c = materializeForGraph(b_ih);
          has_bi = true;
        }
        if (b_hh.defined() && b_hh.numel() > 0) {
          bh_c = materializeForGraph(b_hh);
          has_bh = true;
        }
      }

      Tensor h_seq = save_for_bwd
          ? h_all_save.select(0, state_idx)
          : Tensor::empty({T + 1, N, H}, dt, dev);
      h_dir_seqs[dir] = h_seq;
      Tensor c_seq = save_for_bwd ? c_all_save.select(0, state_idx) : c_ping_inf;
      Tensor ws_seq =
          save_for_bwd ? ws_all_save.select(0, state_idx) : ws_scratch_inf;

      const auto h_bo = buf_and_offset(h_seq);
      id<MTLBuffer> h_buf = h_bo.first;
      const NSUInteger h_base_off = h_bo.second;
      const auto c_bo = buf_and_offset(c_seq);
      id<MTLBuffer> c_buf = c_bo.first;
      const NSUInteger c_base_off = c_bo.second;
      const auto ws_bo = buf_and_offset(ws_seq);
      id<MTLBuffer> ws_buf = ws_bo.first;
      const NSUInteger ws_base_off = ws_bo.second;
      const uint32_t flags =
          1u | (has_bi ? 2u : 0u) | (has_bh ? 4u : 0u);

      if (use_small_gemm) {
        // Coalesced single-encoder recurrence: runs h_0/c_0 init, optional
        // small input projection, all T steps of (h @ W_hh^T + cell_fwd), and
        // h_n/c_n output copy inside ONE Metal 3 compute encoder with zero
        // per-step allocations and zero cross-queue bridges.
        const bool do_in_proj_inside =
            (T * N <= 128 && feat_l <= 2048 && 4 * H <= 2048);
        Tensor in_gates;
        Tensor w_ih_c;
        id<MTLBuffer> x2d_buf = nil;
        NSUInteger x2d_off = 0;
        id<MTLBuffer> wih_buf = nil;
        NSUInteger wih_off = 0;
        if (do_in_proj_inside) {
          w_ih_c = materializeForGraph(w_ih);
          in_gates = Tensor::empty({T * N, 4 * H}, dt, dev);
          const auto x_bo = buf_and_offset(x2d);
          x2d_buf = x_bo.first;
          x2d_off = x_bo.second;
          const auto wi_bo = buf_and_offset(w_ih_c);
          wih_buf = wi_bo.first;
          wih_off = wi_bo.second;
        } else {
          in_gates = ops::mm(x2d, w_ih.transpose(0, 1));
        }
        Tensor w_hh_c = materializeForGraph(w_hh);
        const auto ig_bo = buf_and_offset(in_gates);
        id<MTLBuffer> ig_buf = ig_bo.first;
        const NSUInteger ig_base_off = ig_bo.second;
        const auto wh_bo = buf_and_offset(w_hh_c);
        id<MTLBuffer> whh_buf = wh_bo.first;
        const NSUInteger whh_off = wh_bo.second;
        id<MTLBuffer> bi_buf = has_bi ? buf_of(bi_c) : ig_buf;
        id<MTLBuffer> bh_buf = has_bh ? buf_of(bh_c) : ig_buf;

        const NSUInteger state_off =
            static_cast<NSUInteger>(state_idx) * step_nh_bytes;
        const uint32_t n_u = static_cast<uint32_t>(N);
        const uint32_t h_u = static_cast<uint32_t>(H);
        const uint32_t nh_total = n_u * h_u;
        const HostLstmSmallGemmParams in_gp{
            static_cast<uint32_t>(T * N), static_cast<uint32_t>(4 * H),
            static_cast<uint32_t>(feat_l), 0u};
        const HostLstmSmallGemmParams hh_gp{
            n_u, static_cast<uint32_t>(4 * H), h_u, 0u};
        id<MTLComputePipelineState> gemm_nt_pso = nil;
        int64_t tile_dim = 16;
        NSUInteger gemm_tg_threads = 32;
        get_lstm_small_gemm_dispatch(/*op_kind=*/0, dt, gemm_nt_pso, tile_dim,
                                     gemm_tg_threads);
        const MTLSize in_grid = MTLSizeMake(
            static_cast<NSUInteger>((4 * H + tile_dim - 1) / tile_dim),
            static_cast<NSUInteger>((T * N + tile_dim - 1) / tile_dim), 1);
        const MTLSize hh_grid = MTLSizeMake(
            static_cast<NSUInteger>((4 * H + tile_dim - 1) / tile_dim),
            static_cast<NSUInteger>((N + tile_dim - 1) / tile_dim), 1);
        const MTLSize gemm_tg = MTLSizeMake(gemm_tg_threads, 1, 1);

        auto copy_pso = get_lstm_seq_pso(/*kind=*/6, dt);
        auto cell_fwd_pso = get_lstm_fused_pso(/*is_bwd=*/false, dt);
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto enc = stream->commandEncoder();
            [enc setComputePipelineState:copy_pso];
            [enc setBuffer:h_buf offset:h_base_off atIndex:0];
            [enc setBuffer:h0_buf offset:(h0_base_off + state_off) atIndex:1];
            [enc setBytes:&nh_total length:sizeof(nh_total) atIndex:2];
            mtl_dispatch1DJob(enc, copy_pso, static_cast<NSUInteger>(nh_total));

            [enc setBuffer:c_buf offset:c_base_off atIndex:0];
            [enc setBuffer:c0_buf offset:(c0_base_off + state_off) atIndex:1];
            [enc setBytes:&nh_total length:sizeof(nh_total) atIndex:2];
            mtl_dispatch1DJob(enc, copy_pso, static_cast<NSUInteger>(nh_total));

            if (do_in_proj_inside) {
              [enc setComputePipelineState:gemm_nt_pso];
              [enc setBuffer:x2d_buf offset:x2d_off atIndex:0];
              [enc setBuffer:wih_buf offset:wih_off atIndex:1];
              [enc setBuffer:ig_buf offset:ig_base_off atIndex:2];
              [enc setBytes:&in_gp length:sizeof(in_gp) atIndex:3];
              [enc dispatchThreadgroups:in_grid threadsPerThreadgroup:gemm_tg];
            }

            for (int64_t s = 0; s < T; ++s) {
              const int64_t tt = (dir == 0) ? s : (T - 1 - s);
              const NSUInteger hx_off =
                  h_base_off + static_cast<NSUInteger>(s) * step_nh_bytes;
              const NSUInteger hy_off =
                  h_base_off + static_cast<NSUInteger>(s + 1) * step_nh_bytes;
              const NSUInteger cx_off = save_for_bwd
                  ? (c_base_off + static_cast<NSUInteger>(s) * step_nh_bytes)
                  : (c_base_off + static_cast<NSUInteger>(s & 1) * step_nh_bytes);
              const NSUInteger cy_off = save_for_bwd
                  ? (c_base_off + static_cast<NSUInteger>(s + 1) * step_nh_bytes)
                  : (c_base_off + static_cast<NSUInteger>((s + 1) & 1) * step_nh_bytes);
              const NSUInteger ws_off = save_for_bwd
                  ? (ws_base_off + static_cast<NSUInteger>(s) * step_n4h_bytes)
                  : ws_base_off;
              const NSUInteger ig_off =
                  ig_base_off + static_cast<NSUInteger>(tt) * step_n4h_bytes;

              [enc setComputePipelineState:gemm_nt_pso];
              [enc setBuffer:h_buf offset:hx_off atIndex:0];
              [enc setBuffer:whh_buf offset:whh_off atIndex:1];
              [enc setBuffer:hg_scratch_buf offset:hg_scratch_off atIndex:2];
              [enc setBytes:&hh_gp length:sizeof(hh_gp) atIndex:3];
              [enc dispatchThreadgroups:hh_grid threadsPerThreadgroup:gemm_tg];

              [enc setComputePipelineState:cell_fwd_pso];
              [enc setBuffer:h_buf offset:hy_off atIndex:0];
              [enc setBuffer:c_buf offset:cy_off atIndex:1];
              [enc setBuffer:ws_buf offset:ws_off atIndex:2];
              [enc setBuffer:ig_buf offset:ig_off atIndex:3];
              [enc setBuffer:hg_scratch_buf offset:hg_scratch_off atIndex:4];
              [enc setBuffer:c_buf offset:cx_off atIndex:5];
              [enc setBuffer:bi_buf offset:0 atIndex:6];
              [enc setBuffer:bh_buf offset:0 atIndex:7];
              [enc setBytes:&n_u length:sizeof(n_u) atIndex:8];
              [enc setBytes:&h_u length:sizeof(h_u) atIndex:9];
              [enc setBytes:&flags length:sizeof(flags) atIndex:10];
              mtl_dispatch1DJob(enc, cell_fwd_pso, static_cast<NSUInteger>(nh_total));
            }

            const NSUInteger final_h_off =
                h_base_off + static_cast<NSUInteger>(T) * step_nh_bytes;
            const NSUInteger final_c_off =
                c_base_off +
                static_cast<NSUInteger>(save_for_bwd ? T : (T & 1)) *
                    step_nh_bytes;
            [enc setComputePipelineState:copy_pso];
            [enc setBuffer:hn_buf offset:(hn_base_off + state_off) atIndex:0];
            [enc setBuffer:h_buf offset:final_h_off atIndex:1];
            [enc setBytes:&nh_total length:sizeof(nh_total) atIndex:2];
            mtl_dispatch1DJob(enc, copy_pso, static_cast<NSUInteger>(nh_total));

            [enc setBuffer:cn_buf offset:(cn_base_off + state_off) atIndex:0];
            [enc setBuffer:c_buf offset:final_c_off atIndex:1];
            [enc setBytes:&nh_total length:sizeof(nh_total) atIndex:2];
            mtl_dispatch1DJob(enc, copy_pso, static_cast<NSUInteger>(nh_total));
          }
        });
      } else {
        // Large batch/hidden path: delegate GEMMs to ops::mm.
        Tensor in_gates = ops::mm(x2d, w_ih.transpose(0, 1));
        Tensor w_hh_t = w_hh.transpose(0, 1);
        const auto ig_bo = buf_and_offset(in_gates);
        id<MTLBuffer> ig_buf = ig_bo.first;
        const NSUInteger ig_base_off = ig_bo.second;
        id<MTLBuffer> bi_buf = has_bi ? buf_of(bi_c) : ig_buf;
        id<MTLBuffer> bh_buf = has_bh ? buf_of(bh_c) : ig_buf;

        h_seq.select(0, 0).copy_(h0_c.select(0, state_idx));
        c_seq.select(0, 0).copy_(c0_c.select(0, state_idx));

        for (int64_t s = 0; s < T; ++s) {
          const int64_t tt = (dir == 0) ? s : (T - 1 - s);
          Tensor h_cur = h_seq.select(0, s);
          Tensor hg = ops::mm(h_cur, w_hh_t);
          const auto hg_bo = buf_and_offset(hg);
          id<MTLBuffer> hg_buf = hg_bo.first;
          const NSUInteger hg_off = hg_bo.second;

          const NSUInteger hy_off =
              h_base_off + static_cast<NSUInteger>(s + 1) * step_nh_bytes;
          const NSUInteger cx_off = save_for_bwd
              ? (c_base_off + static_cast<NSUInteger>(s) * step_nh_bytes)
              : (c_base_off + static_cast<NSUInteger>(s & 1) * step_nh_bytes);
          const NSUInteger cy_off = save_for_bwd
              ? (c_base_off + static_cast<NSUInteger>(s + 1) * step_nh_bytes)
              : (c_base_off + static_cast<NSUInteger>((s + 1) & 1) * step_nh_bytes);
          const NSUInteger ws_off = save_for_bwd
              ? (ws_base_off + static_cast<NSUInteger>(s) * step_n4h_bytes)
              : ws_base_off;
          const NSUInteger ig_off =
              ig_base_off + static_cast<NSUInteger>(tt) * step_n4h_bytes;

          launch_lstm_fused_cell_fwd_raw(
              dt, h_buf, hy_off, c_buf, cy_off, ws_buf, ws_off,
              ig_buf, ig_off, hg_buf, hg_off, c_buf, cx_off,
              bi_buf, 0, bh_buf, 0,
              static_cast<uint32_t>(N), static_cast<uint32_t>(H), flags);
        }

        hn_out.select(0, state_idx).copy_(h_seq.select(0, T));
        cn_out.select(0, state_idx).copy_(
            save_for_bwd ? c_seq.select(0, T) : c_seq.select(0, T & 1));
      }
    }

    if (D == 1) {
      x = h_dir_seqs[0].narrow(0, 1, T);
    } else {
      Tensor y_bi = Tensor::empty({T, N, 2 * H}, dt, dev);
      launch_lstm_bi_concat_rev(y_bi, h_dir_seqs[0].narrow(0, 1, T),
                                h_dir_seqs[1].narrow(0, 1, T), T, N, H);
      x = y_bi;
    }
  }

  Tensor output;
  if (batch_first) {
    if (T == 1) {
      if (D == 1 && save_for_bwd) {
        // Avoid aliasing saved `h_all_save` without a Dispatcher copy_ call.
        output = Tensor::empty({N, 1, H}, dt, dev);
        const auto dst_bo = buf_and_offset(output);
        id<MTLBuffer> dst_buf = dst_bo.first;
        const NSUInteger dst_off = dst_bo.second;
        const auto src_bo = buf_and_offset(x);
        id<MTLBuffer> src_buf = src_bo.first;
        const NSUInteger src_off = src_bo.second;
        const uint32_t nh_total = static_cast<uint32_t>(N * H);
        auto copy_pso = get_lstm_seq_pso(/*kind=*/6, dt);
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto enc = stream->commandEncoder();
            [enc setComputePipelineState:copy_pso];
            [enc setBuffer:dst_buf offset:dst_off atIndex:0];
            [enc setBuffer:src_buf offset:src_off atIndex:1];
            [enc setBytes:&nh_total length:sizeof(nh_total) atIndex:2];
            mtl_dispatch1DJob(enc, copy_pso, static_cast<NSUInteger>(nh_total));
          }
        });
      } else {
        output = x.reshape({N, 1, D * H});
      }
    } else {
      output = x.transpose(0, 1).contiguous();
    }
  } else {
    output = (D == 1 && save_for_bwd) ? x.clone()
                                      : (x.is_contiguous() ? x : x.contiguous());
  }
  return {output, hn_out, cn_out, h_all_save, c_all_save, ws_all_save,
          layer_inputs_save};
}

// Native C++ sequence-level MPS LSTM BPTT backward (multi-layer & bidirectional).
// Accumulates d_gates across all timesteps in C++ and computes d_x, d_w_ih,
// d_w_hh, and d_bias via batched GEMMs / single reduction per direction.
P10_API std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>>
mps_lstm_bwd(
    const std::optional<Tensor>& grad_output_opt,
    const std::optional<Tensor>& grad_hn_opt,
    const std::optional<Tensor>& grad_cn_opt,
    const Tensor& input, const Tensor& h0, const Tensor& c0,
    const Tensor& h_all_save, const Tensor& c_all_save,
    const Tensor& ws_all_save, const Tensor& layer_inputs_save,
    const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
    bool bidirectional, bool batch_first, bool need_grad_input) {
  MpsNoGradGuard no_grad;
  const DType dt = input.dtype();
  const Device dev = input.device();
  const int64_t T = batch_first ? input.size(1) : input.size(0);
  const int64_t N = batch_first ? input.size(0) : input.size(1);
  const int64_t feat0 = input.size(2);
  const int64_t L = num_layers;
  const int64_t D = bidirectional ? 2 : 1;
  const int64_t total_dirs = L * D;
  const int64_t H = c0.size(2);
  const size_t pstride = has_biases ? 4u : 2u;

  std::vector<Tensor> grad_params(params.size());

  const bool has_gy_init =
      grad_output_opt.has_value() && grad_output_opt->defined();
  const bool has_ghn = grad_hn_opt.has_value() && grad_hn_opt->defined();
  const bool has_gcn = grad_cn_opt.has_value() && grad_cn_opt->defined();

  if (T == 0 || N == 0 || (!has_gy_init && !has_ghn && !has_gcn)) {
    Tensor grad_h0_out = Tensor::zeros({total_dirs, N, H}, dt, dev);
    Tensor grad_c0_out = Tensor::zeros({total_dirs, N, H}, dt, dev);
    Tensor grad_input = need_grad_input
        ? Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), dt, dev)
        : Tensor::empty({0}, dt, dev);
    for (size_t i = 0; i < params.size(); ++i) {
      grad_params[i] = Tensor::zeros(
          static_cast<std::vector<int64_t>>(params[i].shape()), dt, dev);
    }
    return {grad_input, grad_h0_out, grad_c0_out, grad_params};
  }
  Tensor grad_h0_out = Tensor::empty({total_dirs, N, H}, dt, dev);
  Tensor grad_c0_out = Tensor::empty({total_dirs, N, H}, dt, dev);

  Tensor x_in0;
  if (batch_first) {
    x_in0 = (T == 1) ? materializeForGraph(input).reshape({1, N, feat0})
                     : input.transpose(0, 1).contiguous();
  } else {
    x_in0 = materializeForGraph(input);
  }

  bool has_gy = has_gy_init;
  Tensor grad_y;
  if (has_gy) {
    Tensor go_dt = (grad_output_opt->dtype() == dt)
        ? *grad_output_opt
        : grad_output_opt->to(dt);
    if (batch_first) {
      grad_y = (T == 1)
          ? materializeForGraph(go_dt).reshape({1, N, D * H})
          : go_dt.transpose(0, 1).contiguous();
    } else {
      grad_y = materializeForGraph(go_dt);
    }
  }
  Tensor grad_hn_c = has_ghn
      ? materializeForGraph((grad_hn_opt->dtype() == dt) ? *grad_hn_opt
                                                         : grad_hn_opt->to(dt))
      : Tensor();
  Tensor grad_cn_c = has_gcn
      ? materializeForGraph((grad_cn_opt->dtype() == dt) ? *grad_cn_opt
                                                         : grad_cn_opt->to(dt))
      : Tensor();

  const NSUInteger elem_bytes = static_cast<NSUInteger>(x_in0.itemsize());
  const NSUInteger step_nh_bytes = static_cast<NSUInteger>(N * H) * elem_bytes;
  const NSUInteger step_n4h_bytes =
      static_cast<NSUInteger>(N * 4 * H) * elem_bytes;

  Tensor dc_ping = Tensor::empty({2, N, H}, dt, dev);
  const auto dc_bo = buf_and_offset(dc_ping);
  id<MTLBuffer> dc_buf = dc_bo.first;
  const NSUInteger dc_base_off = dc_bo.second;
  Tensor d_gates_time = Tensor::empty({T, N, 4 * H}, dt, dev);
  const auto dg_bo = buf_and_offset(d_gates_time);
  id<MTLBuffer> dg_buf = dg_bo.first;
  const NSUInteger dg_base_off = dg_bo.second;

  const bool use_small_gemm = (N <= 128 && H <= 512);
  Tensor dh_ping =
      use_small_gemm ? Tensor::empty({2, N, H}, dt, dev) : Tensor();
  id<MTLBuffer> dh_ping_buf = nil;
  NSUInteger dh_ping_base_off = 0;
  if (use_small_gemm) {
    const auto dhp_bo = buf_and_offset(dh_ping);
    dh_ping_buf = dhp_bo.first;
    dh_ping_base_off = dhp_bo.second;
  }

  const auto gh0_bo = buf_and_offset(grad_h0_out);
  id<MTLBuffer> gh0_buf = gh0_bo.first;
  const NSUInteger gh0_base_off = gh0_bo.second;
  const auto gc0_bo = buf_and_offset(grad_c0_out);
  id<MTLBuffer> gc0_buf = gc0_bo.first;
  const NSUInteger gc0_base_off = gc0_bo.second;
  id<MTLBuffer> ghn_buf = nil;
  NSUInteger ghn_base_off = 0;
  if (has_ghn) {
    const auto ghn_bo = buf_and_offset(grad_hn_c);
    ghn_buf = ghn_bo.first;
    ghn_base_off = ghn_bo.second;
  }
  id<MTLBuffer> gcn_buf = nil;
  NSUInteger gcn_base_off = 0;
  if (has_gcn) {
    const auto gcn_bo = buf_and_offset(grad_cn_c);
    gcn_buf = gcn_bo.first;
    gcn_base_off = gcn_bo.second;
  }

  for (int64_t layer = L - 1; layer >= 0; --layer) {
    Tensor x_layer;
    if (layer == 0) {
      x_layer = x_in0;
    } else if (D == 1) {
      x_layer = h_all_save.select(0, layer - 1).narrow(0, 1, T);
    } else {
      x_layer = layer_inputs_save.select(0, layer - 1);
    }
    const int64_t feat_l = x_layer.size(2);
    Tensor x2d = x_layer.reshape({T * N, feat_l});

    Tensor gy_dir[2];
    if (has_gy) {
      if (D == 1) {
        gy_dir[0] = grad_y;
      } else {
        gy_dir[0] = Tensor::empty({T, N, H}, dt, dev);
        gy_dir[1] = Tensor::empty({T, N, H}, dt, dev);
        launch_lstm_bi_split(gy_dir[0], gy_dir[1], grad_y, T, N, H);
      }
    }

    Tensor d_x_layer;
    const bool compute_dx = (layer > 0) || need_grad_input;

    for (int64_t dir = 0; dir < D; ++dir) {
      const int64_t state_idx = layer * D + dir;
      const size_t pbase = static_cast<size_t>(state_idx) * pstride;
      const Tensor& w_ih = params[pbase];
      const Tensor& w_hh = params[pbase + 1u];

      Tensor h_seq = h_all_save.select(0, state_idx);
      Tensor c_seq = c_all_save.select(0, state_idx);
      Tensor ws_seq = ws_all_save.select(0, state_idx);
      const auto c_bo = buf_and_offset(c_seq);
      id<MTLBuffer> c_buf = c_bo.first;
      const NSUInteger c_base_off = c_bo.second;
      const auto ws_bo = buf_and_offset(ws_seq);
      id<MTLBuffer> ws_buf = ws_bo.first;
      const NSUInteger ws_base_off = ws_bo.second;

      id<MTLBuffer> gy_buf = dg_buf;
      NSUInteger gy_base_off = 0;
      if (has_gy) {
        const auto gy_bo = buf_and_offset(gy_dir[dir]);
        gy_buf = gy_bo.first;
        gy_base_off = gy_bo.second;
      }

      if (use_small_gemm) {
        // Coalesced single-encoder BPTT: reads grad_hn/grad_cn directly at
        // s=T-1, runs all T steps of (cell_bwd_accum + dg @ W_hh) and writes
        // grad_h0/grad_c0 directly at s=0 in ONE Metal 3 compute encoder.
        // For T==1 small steps, also fuses dw_ih, dw_hh, and dx in the same
        // encoder (zero ops::mm / cross-queue bridges).
        Tensor w_hh_c = materializeForGraph(w_hh);
        const auto wh_bo = buf_and_offset(w_hh_c);
        id<MTLBuffer> whh_buf = wh_bo.first;
        const NSUInteger whh_off = wh_bo.second;

        const bool fuse_t1_gemms =
            (T == 1 && feat_l <= 2048 && 4 * H <= 2048);
        Tensor w_ih_c;
        Tensor dw_ih_t1;
        Tensor dw_hh_t1;
        Tensor dx_t1;
        id<MTLBuffer> wih_buf = nil;
        NSUInteger wih_off = 0;
        id<MTLBuffer> x2d_buf = nil;
        NSUInteger x2d_off = 0;
        id<MTLBuffer> hprev_buf = nil;
        NSUInteger hprev_off = 0;
        id<MTLBuffer> dwih_buf = nil;
        NSUInteger dwih_off = 0;
        id<MTLBuffer> dwhh_buf = nil;
        NSUInteger dwhh_off = 0;
        id<MTLBuffer> dx_buf = nil;
        NSUInteger dx_off = 0;
        if (fuse_t1_gemms) {
          w_ih_c = materializeForGraph(w_ih);
          dw_ih_t1 = Tensor::empty({4 * H, feat_l}, dt, dev);
          dw_hh_t1 = Tensor::empty({4 * H, H}, dt, dev);
          const auto wi_bo = buf_and_offset(w_ih_c);
          wih_buf = wi_bo.first;
          wih_off = wi_bo.second;
          const auto x_bo = buf_and_offset(x2d);
          x2d_buf = x_bo.first;
          x2d_off = x_bo.second;
          const auto hp_bo = buf_and_offset(h_seq);
          hprev_buf = hp_bo.first;
          hprev_off = hp_bo.second;
          const auto dwi_bo = buf_and_offset(dw_ih_t1);
          dwih_buf = dwi_bo.first;
          dwih_off = dwi_bo.second;
          const auto dwh_bo = buf_and_offset(dw_hh_t1);
          dwhh_buf = dwh_bo.first;
          dwhh_off = dwh_bo.second;
          if (compute_dx) {
            dx_t1 = Tensor::empty({1, N, feat_l}, dt, dev);
            const auto dx_bo = buf_and_offset(dx_t1);
            dx_buf = dx_bo.first;
            dx_off = dx_bo.second;
          }
        }

        const NSUInteger state_off =
            static_cast<NSUInteger>(state_idx) * step_nh_bytes;
        const uint32_t n_u = static_cast<uint32_t>(N);
        const uint32_t h_u = static_cast<uint32_t>(H);
        const uint32_t nh_total = n_u * h_u;
        id<MTLComputePipelineState> gemm_nn_pso = nil;
        int64_t tile_nn = 16;
        NSUInteger tg_nn_threads = 32;
        get_lstm_small_gemm_dispatch(/*op_kind=*/1, dt, gemm_nn_pso, tile_nn,
                                     tg_nn_threads);
        id<MTLComputePipelineState> gemm_tn_pso = nil;
        int64_t tile_tn = 16;
        NSUInteger tg_tn_threads = 32;
        get_lstm_small_gemm_dispatch(/*op_kind=*/2, dt, gemm_tn_pso, tile_tn,
                                     tg_tn_threads);

        const HostLstmSmallGemmParams dh_gp{
            n_u, h_u, static_cast<uint32_t>(4 * H), 0u};
        const MTLSize dh_grid = MTLSizeMake(
            static_cast<NSUInteger>((H + tile_nn - 1) / tile_nn),
            static_cast<NSUInteger>((N + tile_nn - 1) / tile_nn), 1);
        const HostLstmSmallGemmParams dwih_gp{
            static_cast<uint32_t>(4 * H), static_cast<uint32_t>(feat_l), n_u,
            0u};
        const MTLSize dwih_grid = MTLSizeMake(
            static_cast<NSUInteger>((feat_l + tile_tn - 1) / tile_tn),
            static_cast<NSUInteger>((4 * H + tile_tn - 1) / tile_tn), 1);
        const HostLstmSmallGemmParams dwhh_gp{
            static_cast<uint32_t>(4 * H), h_u, n_u, 0u};
        const MTLSize dwhh_grid = MTLSizeMake(
            static_cast<NSUInteger>((H + tile_tn - 1) / tile_tn),
            static_cast<NSUInteger>((4 * H + tile_tn - 1) / tile_tn), 1);
        const HostLstmSmallGemmParams dx_gp{
            n_u, static_cast<uint32_t>(feat_l), static_cast<uint32_t>(4 * H),
            0u};
        const MTLSize dx_grid = MTLSizeMake(
            static_cast<NSUInteger>((feat_l + tile_nn - 1) / tile_nn),
            static_cast<NSUInteger>((N + tile_nn - 1) / tile_nn), 1);
        const MTLSize tg_nn = MTLSizeMake(tg_nn_threads, 1, 1);
        const MTLSize tg_tn = MTLSizeMake(tg_tn_threads, 1, 1);

        auto cell_bwd_pso = get_lstm_seq_pso(/*kind=*/0, dt);
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto enc = stream->commandEncoder();
            bool has_dh_cur = has_ghn;
            bool has_dc_cur = has_gcn;
            int dc_cur_slot = 0;
            int dh_cur_slot = 0;

            for (int64_t s = T - 1; s >= 0; --s) {
              const int64_t tt = (dir == 0) ? s : (T - 1 - s);
              const int dc_next_slot = 1 - dc_cur_slot;
              const int dh_next_slot = 1 - dh_cur_slot;
              const NSUInteger dg_off =
                  dg_base_off + static_cast<NSUInteger>(tt) * step_n4h_bytes;
              const NSUInteger gy_off =
                  has_gy
                      ? (gy_base_off +
                         static_cast<NSUInteger>(tt) * step_nh_bytes)
                      : 0;

              id<MTLBuffer> dh_in_buf = dg_buf;
              NSUInteger dh_in_off = 0;
              if (has_dh_cur) {
                if (s == T - 1) {
                  dh_in_buf = ghn_buf;
                  dh_in_off = ghn_base_off + state_off;
                } else {
                  dh_in_buf = dh_ping_buf;
                  dh_in_off = dh_ping_base_off +
                              static_cast<NSUInteger>(dh_cur_slot) *
                                  step_nh_bytes;
                }
              }

              id<MTLBuffer> dc_in_buf = dg_buf;
              NSUInteger dc_in_off = 0;
              if (has_dc_cur) {
                if (s == T - 1) {
                  dc_in_buf = gcn_buf;
                  dc_in_off = gcn_base_off + state_off;
                } else {
                  dc_in_buf = dc_buf;
                  dc_in_off = dc_base_off +
                              static_cast<NSUInteger>(dc_cur_slot) *
                                  step_nh_bytes;
                }
              }

              id<MTLBuffer> dcx_out_buf = (s == 0) ? gc0_buf : dc_buf;
              const NSUInteger dcx_out_off =
                  (s == 0)
                      ? (gc0_base_off + state_off)
                      : (dc_base_off +
                         static_cast<NSUInteger>(dc_next_slot) * step_nh_bytes);

              const NSUInteger cx_off =
                  c_base_off + static_cast<NSUInteger>(s) * step_nh_bytes;
              const NSUInteger cy_off =
                  c_base_off + static_cast<NSUInteger>(s + 1) * step_nh_bytes;
              const NSUInteger ws_off =
                  ws_base_off + static_cast<NSUInteger>(s) * step_n4h_bytes;
              const uint32_t bflags = (has_gy ? 1u : 0u) |
                                      (has_dh_cur ? 2u : 0u) |
                                      (has_dc_cur ? 4u : 0u);

              [enc setComputePipelineState:cell_bwd_pso];
              [enc setBuffer:dg_buf offset:dg_off atIndex:0];
              [enc setBuffer:dcx_out_buf offset:dcx_out_off atIndex:1];
              [enc setBuffer:gy_buf offset:gy_off atIndex:2];
              [enc setBuffer:dh_in_buf offset:dh_in_off atIndex:3];
              [enc setBuffer:dc_in_buf offset:dc_in_off atIndex:4];
              [enc setBuffer:c_buf offset:cx_off atIndex:5];
              [enc setBuffer:c_buf offset:cy_off atIndex:6];
              [enc setBuffer:ws_buf offset:ws_off atIndex:7];
              [enc setBytes:&n_u length:sizeof(n_u) atIndex:8];
              [enc setBytes:&h_u length:sizeof(h_u) atIndex:9];
              [enc setBytes:&bflags length:sizeof(bflags) atIndex:10];
              mtl_dispatch1DJob(enc, cell_bwd_pso,
                                static_cast<NSUInteger>(nh_total));

              id<MTLBuffer> dh_out_buf = (s == 0) ? gh0_buf : dh_ping_buf;
              const NSUInteger dh_out_off =
                  (s == 0)
                      ? (gh0_base_off + state_off)
                      : (dh_ping_base_off +
                         static_cast<NSUInteger>(dh_next_slot) * step_nh_bytes);

              [enc setComputePipelineState:gemm_nn_pso];
              [enc setBuffer:dg_buf offset:dg_off atIndex:0];
              [enc setBuffer:whh_buf offset:whh_off atIndex:1];
              [enc setBuffer:dh_out_buf offset:dh_out_off atIndex:2];
              [enc setBytes:&dh_gp length:sizeof(dh_gp) atIndex:3];
              [enc dispatchThreadgroups:dh_grid threadsPerThreadgroup:tg_nn];

              dc_cur_slot = dc_next_slot;
              dh_cur_slot = dh_next_slot;
              has_dc_cur = true;
              has_dh_cur = true;
            }

            if (fuse_t1_gemms) {
              [enc setComputePipelineState:gemm_tn_pso];
              [enc setBuffer:dg_buf offset:dg_base_off atIndex:0];
              [enc setBuffer:x2d_buf offset:x2d_off atIndex:1];
              [enc setBuffer:dwih_buf offset:dwih_off atIndex:2];
              [enc setBytes:&dwih_gp length:sizeof(dwih_gp) atIndex:3];
              [enc dispatchThreadgroups:dwih_grid threadsPerThreadgroup:tg_tn];

              [enc setBuffer:dg_buf offset:dg_base_off atIndex:0];
              [enc setBuffer:hprev_buf offset:hprev_off atIndex:1];
              [enc setBuffer:dwhh_buf offset:dwhh_off atIndex:2];
              [enc setBytes:&dwhh_gp length:sizeof(dwhh_gp) atIndex:3];
              [enc dispatchThreadgroups:dwhh_grid threadsPerThreadgroup:tg_tn];

              if (compute_dx) {
                [enc setComputePipelineState:gemm_nn_pso];
                [enc setBuffer:dg_buf offset:dg_base_off atIndex:0];
                [enc setBuffer:wih_buf offset:wih_off atIndex:1];
                [enc setBuffer:dx_buf offset:dx_off atIndex:2];
                [enc setBytes:&dx_gp length:sizeof(dx_gp) atIndex:3];
                [enc dispatchThreadgroups:dx_grid threadsPerThreadgroup:tg_nn];
              }
            }
          }
        });

        Tensor dg_2d = d_gates_time.reshape({T * N, 4 * H});
        if (fuse_t1_gemms) {
          grad_params[pbase] = std::move(dw_ih_t1);
          grad_params[pbase + 1u] = std::move(dw_hh_t1);
          if (has_biases) {
            Tensor db = ops::sum(dg_2d, {0}, false, dt);
            Tensor db2 = Tensor::empty({4 * H}, dt, dev);
            const auto db1_bo = buf_and_offset(db);
            id<MTLBuffer> db1_buf = db1_bo.first;
            const NSUInteger db1_off = db1_bo.second;
            const auto db2_bo = buf_and_offset(db2);
            id<MTLBuffer> db2_buf = db2_bo.first;
            const NSUInteger db2_off = db2_bo.second;
            const uint32_t h4_u = static_cast<uint32_t>(4 * H);
            auto copy_pso = get_lstm_seq_pso(/*kind=*/6, dt);
            run_serialized(stream->queue(), ^() {
              @autoreleasepool {
                auto enc = stream->commandEncoder();
                [enc setComputePipelineState:copy_pso];
                [enc setBuffer:db2_buf offset:db2_off atIndex:0];
                [enc setBuffer:db1_buf offset:db1_off atIndex:1];
                [enc setBytes:&h4_u length:sizeof(h4_u) atIndex:2];
                mtl_dispatch1DJob(enc, copy_pso, static_cast<NSUInteger>(h4_u));
              }
            });
            grad_params[pbase + 2u] = std::move(db);
            grad_params[pbase + 3u] = std::move(db2);
          }
          if (compute_dx) {
            d_x_layer =
                (dir == 0) ? dx_t1 : ops::add(d_x_layer, dx_t1, Scalar(1));
          }
        } else {
          Tensor dg_2d_t = dg_2d.transpose(0, 1);
          grad_params[pbase] = ops::mm(dg_2d_t, x2d);
          Tensor h_prev_2d = (dir == 0 || T == 1)
              ? h_seq.narrow(0, 0, T).reshape({T * N, H})
              : ops::flip(h_seq.narrow(0, 0, T), {0}).reshape({T * N, H});
          grad_params[pbase + 1u] = ops::mm(dg_2d_t, h_prev_2d);
          if (has_biases) {
            Tensor db = ops::sum(dg_2d, {0}, false, dt);
            grad_params[pbase + 2u] = db;
            grad_params[pbase + 3u] = db.clone();
          }
          if (compute_dx) {
            Tensor dx_dir = ops::mm(dg_2d, w_ih).reshape({T, N, feat_l});
            d_x_layer =
                (dir == 0) ? dx_dir : ops::add(d_x_layer, dx_dir, Scalar(1));
          }
        }
      } else {
        bool has_dh = has_ghn;
        Tensor d_h_next = has_ghn ? grad_hn_c.select(0, state_idx) : Tensor();
        bool has_dc = has_gcn;
        int dc_cur_slot = 0;
        if (has_gcn) {
          dc_ping.select(0, 0).copy_(grad_cn_c.select(0, state_idx));
        }

        for (int64_t s = T - 1; s >= 0; --s) {
          const int64_t tt = (dir == 0) ? s : (T - 1 - s);
          const int dc_next_slot = 1 - dc_cur_slot;
          const NSUInteger dg_off =
              dg_base_off + static_cast<NSUInteger>(tt) * step_n4h_bytes;
          const NSUInteger dcx_off =
              dc_base_off + static_cast<NSUInteger>(dc_next_slot) * step_nh_bytes;
          const NSUInteger dc_in_off =
              dc_base_off + static_cast<NSUInteger>(dc_cur_slot) * step_nh_bytes;
          const NSUInteger gy_off =
              has_gy
                  ? (gy_base_off + static_cast<NSUInteger>(tt) * step_nh_bytes)
                  : 0;
          id<MTLBuffer> dh_buf = dg_buf;
          NSUInteger dh_off = 0;
          if (has_dh) {
            const auto dh_bo = buf_and_offset(d_h_next);
            dh_buf = dh_bo.first;
            dh_off = dh_bo.second;
          }
          const NSUInteger cx_off =
              c_base_off + static_cast<NSUInteger>(s) * step_nh_bytes;
          const NSUInteger cy_off =
              c_base_off + static_cast<NSUInteger>(s + 1) * step_nh_bytes;
          const NSUInteger ws_off =
              ws_base_off + static_cast<NSUInteger>(s) * step_n4h_bytes;
          const uint32_t bflags =
              (has_gy ? 1u : 0u) | (has_dh ? 2u : 0u) | (has_dc ? 4u : 0u);

          launch_lstm_cell_bwd_accum_raw(
              dt, dg_buf, dg_off, dc_buf, dcx_off,
              gy_buf, gy_off, dh_buf, dh_off, dc_buf, dc_in_off,
              c_buf, cx_off, c_buf, cy_off, ws_buf, ws_off,
              static_cast<uint32_t>(N), static_cast<uint32_t>(H), bflags);

          dc_cur_slot = dc_next_slot;
          has_dc = true;

          Tensor dg_t = d_gates_time.select(0, tt);
          d_h_next = ops::mm(dg_t, w_hh);
          has_dh = true;
        }

        grad_h0_out.select(0, state_idx).copy_(d_h_next);
        grad_c0_out.select(0, state_idx).copy_(dc_ping.select(0, dc_cur_slot));

        Tensor dg_2d = d_gates_time.reshape({T * N, 4 * H});
        Tensor dg_2d_t = dg_2d.transpose(0, 1);
        grad_params[pbase] = ops::mm(dg_2d_t, x2d);

        Tensor h_prev_2d = (dir == 0 || T == 1)
            ? h_seq.narrow(0, 0, T).reshape({T * N, H})
            : ops::flip(h_seq.narrow(0, 0, T), {0}).reshape({T * N, H});
        grad_params[pbase + 1u] = ops::mm(dg_2d_t, h_prev_2d);

        if (has_biases) {
          Tensor db = ops::sum(dg_2d, {0}, false, dt);
          grad_params[pbase + 2u] = db;
          grad_params[pbase + 3u] = db.clone();
        }

        if (compute_dx) {
          Tensor dx_dir = ops::mm(dg_2d, w_ih).reshape({T, N, feat_l});
          d_x_layer =
              (dir == 0) ? dx_dir : ops::add(d_x_layer, dx_dir, Scalar(1));
        }
      }
    }

    if (compute_dx) {
      grad_y = d_x_layer;
      has_gy = true;
    }
  }

  Tensor grad_input;
  if (need_grad_input) {
    if (batch_first) {
      grad_input = (T == 1) ? grad_y.reshape({N, 1, feat0})
                            : grad_y.transpose(0, 1).contiguous();
    } else {
      grad_input = grad_y;
    }
  } else {
    grad_input = Tensor::empty({0}, dt, dev);
  }
  return {grad_input, grad_h0_out, grad_c0_out, grad_params};
}

// Single-dispatch zero-allocation MPS constraint validator for distributions.
// Returns 1 if all elements satisfy the predicate, 0 if any fails, or -1 if
// the caller should fall back to the general path.
P10_API int mps_validate_all(const Tensor& self, int mode, double lo_f,
                             double hi_f, int64_t lo_i, int64_t hi_i) {
  if (!self.defined() || !self.device().is_mps() || !self.is_contiguous() ||
      mode < 0 || mode > 10) {
    return -1;
  }
  const auto& impl = self.unsafeGetTensorImpl();
  if (!impl || impl->is_sparse() || impl->quantizer() != nullptr) {
    return -1;
  }
  const int64_t numel64 = self.numel();
  if (numel64 == 0) {
    return 1;
  }
  const DType dt = self.dtype();
  if (mode == 0 && !isFloatingType(dt)) {
    return 1;
  }
  if (numel64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return -1;
  }
  if (isFloatingType(dt)) {
    const bool uses_lo =
        (mode == 1 || mode == 2 || mode == 4 || mode == 5 || mode == 8 ||
         mode == 10);
    const bool uses_hi =
        (mode == 3 || mode == 4 || mode == 5 || mode == 8 || mode == 9);
    if (uses_lo && std::isfinite(lo_f) &&
        static_cast<double>(static_cast<float>(lo_f)) != lo_f) {
      return -1;
    }
    if (uses_hi && std::isfinite(hi_f) &&
        static_cast<double>(static_cast<float>(hi_f)) != hi_f) {
      return -1;
    }
  }
  id<MTLComputePipelineState> pso = get_validate_all_pso(dt);
  if (pso == nil) {
    return -1;
  }
  MPSGuard device_guard(self.device());
  MPSStream* stream = getCurrentMPSStream();
  if (stream->isCapturing()) {
    return -1;
  }

  void* raw = impl->storage().data();
  void* buf_ptr = raw ? getMTLBufferFromPointer(raw) : nullptr;
  if (buf_ptr == nullptr) {
    return -1;
  }
  id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)buf_ptr;
  const NSUInteger src_off =
      static_cast<NSUInteger>(impl->storage_offset()) * self.itemsize();

  // Thread-local reusable 1040-byte shared buffer: [0..3] = final result,
  // [16..1039] = up to 256 per-threadgroup partial flags (16-byte aligned).
  struct TlsValidateBuf {
    id<MTLDevice> dev = nil;
    id<MTLBuffer> buf = nil;
    ~TlsValidateBuf() {
      if (buf != nil) {
        [buf release];
      }
    }
  };
  thread_local TlsValidateBuf tls_val;
  id<MTLDevice> mtl_dev = MPSDevice::getInstance()->device();
  if (tls_val.buf == nil || tls_val.dev != mtl_dev) {
    if (tls_val.buf != nil) {
      [tls_val.buf release];
    }
    tls_val.buf =
        [mtl_dev newBufferWithLength:1040 options:MTLResourceStorageModeShared];
    tls_val.dev = mtl_dev;
  }
  if (tls_val.buf == nil) {
    return -1;
  }
  id<MTLBuffer> out_buf = tls_val.buf;

  const uint32_t numel = static_cast<uint32_t>(numel64);
  HostValidateAllParams p{};
  p.numel = numel;
  p.mode = static_cast<uint32_t>(mode);
  p.lo_f = static_cast<float>(lo_f);
  p.hi_f = static_cast<float>(hi_f);
  p.lo_i = lo_i;
  p.hi_i = hi_i;

  const uint32_t max_tg =
      static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
  if (numel <= 16384u) {
    const uint32_t tptg = std::min<uint32_t>(numel <= 256u ? 32u : 256u, max_tg);
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        [enc setBuffer:src_buf offset:src_off atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
      }
    });
  } else {
    id<MTLComputePipelineState> fin_pso = get_validate_all_pso(DType::Int32);
    if (fin_pso == nil) {
      return -1;
    }
    const uint32_t num_tgs = std::min<uint32_t>(256u, (numel + 4095u) / 4096u);
    const uint32_t tptg1 = std::min<uint32_t>(256u, max_tg);
    const uint32_t tptg2 = std::min<uint32_t>(
        num_tgs <= 32u ? 32u : 256u,
        static_cast<uint32_t>([fin_pso maxTotalThreadsPerThreadgroup]));
    HostValidateAllParams p2{};
    p2.numel = num_tgs;
    p2.mode = 7u;  // all_nonzero over uint32 partials (0 or 1)
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        [enc setBuffer:src_buf offset:src_off atIndex:0];
        [enc setBuffer:out_buf offset:16 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tptg1, 1, 1)];

        [enc setComputePipelineState:fin_pso];
        [enc setBuffer:out_buf offset:16 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBytes:&p2 length:sizeof(p2) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tptg2, 1, 1)];
      }
    });
  }

  synchronizeHostAccess();
  const uint32_t result_flag =
      *static_cast<const volatile uint32_t*>([out_buf contents]);
  return result_flag != 0u ? 1 : 0;
}

// Single-kernel fused MPS categorical sampler returning [num_samples, rows]
// int64 indices directly (zero softmax alloc when from_logits=true, zero
// cumsum/searchsorted/clamp intermediates).
P10_API Tensor mps_categorical_sample(const Tensor& param_2d,
                                      int64_t num_samples, bool from_logits) {
  MpsNoGradGuard no_grad;
  TP_CHECK(param_2d.device().is_mps() && is_mps_float_dtype(param_2d.dtype()) &&
               param_2d.dim() == 2 && num_samples >= 0,
           "_mps_categorical_sample: expected 2D MPS float tensor");
  const int64_t rows = param_2d.size(0);
  const int64_t K = param_2d.size(1);
  TP_CHECK(K > 0, "_mps_categorical_sample: K must be > 0");
  if (rows == 0 || num_samples == 0) {
    return Tensor::empty({num_samples, rows}, DType::Int64, param_2d.device());
  }
  Tensor p_c = materializeForGraph(param_2d);
  Tensor u = ops::rand({rows, num_samples}, DType::Float32, param_2d.device());
  Tensor out = emptyMPS({num_samples, rows}, DType::Int64, param_2d.device());

  const auto p_bo = buf_and_offset(p_c);
  id<MTLBuffer> p_buf = p_bo.first;
  const NSUInteger p_off = p_bo.second;
  const auto u_bo = buf_and_offset(u);
  id<MTLBuffer> u_buf = u_bo.first;
  const NSUInteger u_off = u_bo.second;
  const auto o_bo = buf_and_offset(out);
  id<MTLBuffer> o_buf = o_bo.first;
  const NSUInteger o_off = o_bo.second;

  const HostCategoricalSampleParams params{
      static_cast<uint32_t>(rows), static_cast<uint32_t>(K),
      static_cast<uint32_t>(num_samples), from_logits ? 1u : 0u};
  const NSUInteger total = static_cast<NSUInteger>(rows * num_samples);
  auto pso = get_lstm_seq_pso(/*kind=*/7, p_c.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      [enc setBuffer:p_buf offset:p_off atIndex:0];
      [enc setBuffer:u_buf offset:u_off atIndex:1];
      [enc setBuffer:o_buf offset:o_off atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(enc, pso, total);
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// Dynamic / MoE Routing Ops: nonzero & bincount
// ---------------------------------------------------------------------------

Tensor nonzero_mps(const Tensor& self) {
  TP_CHECK(self.device().is_mps(), "nonzero: expected MPS tensor");
  const int64_t ndim = self.dim();
  if (self.numel() == 0) {
    return Tensor::empty({0, ndim}, DType::Int64, self.device());
  }
  Tensor in_c = materializeForGraph(self);
  const int64_t numel = in_c.numel();
  if (ndim == 0) {
    // 0-d tensor: returns [1, 0] if nonzero else [0, 0].
    const bool nz = in_c.to(DType::Bool).item().to<bool>();
    return Tensor::empty({nz ? 1 : 0, 0}, DType::Int64, self.device());
  }
  TP_CHECK(ndim <= 16 && numel <= std::numeric_limits<uint32_t>::max(),
           "nonzero: MPS supports up to 16D and 2^32-1 elements");

  Tensor flags = Tensor::empty({numel}, DType::Int32, self.device());
  auto flag_pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "nonzero_flag_" + scalarToMetalTypeString(in_c.dtype()));
  const uint32_t n_u = static_cast<uint32_t>(numel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:flag_pso];
      [enc setBuffer:buf_of(flags) offset:0 atIndex:0];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:1];
      [enc setBytes:&n_u length:sizeof(n_u) atIndex:2];
      mtl_dispatch1DJob(enc, flag_pso, static_cast<NSUInteger>(n_u));
    }
  });

  // Inclusive GPU prefix sum over uint32 flags (stored as Int32) via MPS cumsum.
  Tensor prefix = ops::cumsum(flags, 0, DType::Int32);
  Tensor prefix_c = materializeForGraph(prefix);
  synchronizeHostAccess();
  const int64_t nnz =
      static_cast<int64_t>(prefix_c.data_ptr<int32_t>()[numel - 1]);
  if (nnz == 0) {
    return Tensor::empty({0, ndim}, DType::Int64, self.device());
  }

  Tensor out = Tensor::empty({nnz, ndim}, DType::Int64, self.device());
  std::array<uint32_t, 16> sizes{};
  for (int64_t d = 0; d < ndim; ++d) {
    sizes[static_cast<size_t>(d)] = static_cast<uint32_t>(in_c.size(d));
  }
  const uint32_t ndim_u = static_cast<uint32_t>(ndim);
  auto scatter_pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "nonzero_scatter_coords");
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:scatter_pso];
      [enc setBuffer:buf_of(out) offset:0 atIndex:0];
      [enc setBuffer:buf_of(flags) offset:0 atIndex:1];
      [enc setBuffer:buf_of(prefix_c) offset:0 atIndex:2];
      [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
      [enc setBytes:&ndim_u length:sizeof(ndim_u) atIndex:4];
      [enc setBytes:sizes.data() length:sizeof(sizes) atIndex:5];
      mtl_dispatch1DJob(enc, scatter_pso, static_cast<NSUInteger>(n_u));
    }
  });
  return out;
}

Tensor bincount_mps(const Tensor& self, const std::optional<Tensor>& weights_opt,
                    int64_t minlength) {
  TP_CHECK(self.device().is_mps() && self.dim() == 1,
           "bincount: expected 1D MPS integral tensor");
  TP_CHECK(minlength >= 0, "bincount: minlength should be >= 0");
  TP_CHECK(isIntegralType(self.dtype(), /*includeBool=*/false),
           "bincount: only supports 1D non-negative integral inputs");

  const bool has_weights = weights_opt.has_value() && weights_opt->defined();
  if (self.numel() == 0) {
    const DType out_dt =
        has_weights ? DType::Float32 : DType::Int64;
    return Tensor::zeros({minlength}, out_dt, self.device());
  }

  Tensor in_c = materializeForGraph(self);
  const uint32_t n_u = static_cast<uint32_t>(in_c.numel());
  MPSStream* stream = getCurrentMPSStream();

  // Single-launch GPU minmax reduction + single 2-element read (1 sync total).
  Tensor bounds_gpu = Tensor::empty({2}, DType::Int64, self.device());
  auto mm_pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "bincount_minmax_" + scalarToMetalTypeString(in_c.dtype()));
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:mm_pso];
      [enc setBuffer:buf_of(bounds_gpu) offset:0 atIndex:0];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:1];
      [enc setBytes:&n_u length:sizeof(n_u) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  synchronizeHostAccess();
  const int64_t* bp = bounds_gpu.data_ptr<int64_t>();
  const int64_t min_val = bp[0];
  const int64_t max_val = bp[1];
  TP_CHECK(min_val >= 0, "bincount: input must be non-negative");
  const int64_t nbins = std::max<int64_t>(max_val + 1, minlength);
  const uint32_t nbins_u = static_cast<uint32_t>(nbins);

  if (!has_weights) {
    Tensor counts_u32 = Tensor::zeros({nbins}, DType::Int32, self.device());
    Tensor out = Tensor::empty({nbins}, DType::Int64, self.device());
    auto bin_pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        "bincount_unweighted_" + scalarToMetalTypeString(in_c.dtype()));
    auto cast_pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        "bincount_u32_to_i64");
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:bin_pso];
        [enc setBuffer:buf_of(counts_u32) offset:0 atIndex:0];
        [enc setBuffer:buf_of(in_c) offset:0 atIndex:1];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:2];
        [enc setBytes:&nbins_u length:sizeof(nbins_u) atIndex:3];
        mtl_dispatch1DJob(enc, bin_pso, static_cast<NSUInteger>(n_u));

        [enc setComputePipelineState:cast_pso];
        [enc setBuffer:buf_of(out) offset:0 atIndex:0];
        [enc setBuffer:buf_of(counts_u32) offset:0 atIndex:1];
        [enc setBytes:&nbins_u length:sizeof(nbins_u) atIndex:2];
        mtl_dispatch1DJob(enc, cast_pso, static_cast<NSUInteger>(nbins_u));
      }
    });
    return out;
  }

  Tensor w_c = materializeForGraph(*weights_opt);
  TP_CHECK(w_c.dim() == 1 && w_c.numel() == in_c.numel(),
           "bincount: weights must be 1D with same length as input");
  if (!is_mps_float_dtype(w_c.dtype())) {
    w_c = materializeForGraph(w_c.to(DType::Float32));
  }
  Tensor out = Tensor::zeros({nbins}, DType::Float32, self.device());
  auto w_pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "bincount_weighted_" + scalarToMetalTypeString(in_c.dtype()) + "_" +
      scalarToMetalTypeString(w_c.dtype()));
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:w_pso];
      [enc setBuffer:buf_of(out) offset:0 atIndex:0];
      [enc setBuffer:buf_of(in_c) offset:0 atIndex:1];
      [enc setBuffer:buf_of(w_c) offset:0 atIndex:2];
      [enc setBytes:&n_u length:sizeof(n_u) atIndex:3];
      [enc setBytes:&nbins_u length:sizeof(nbins_u) atIndex:4];
      mtl_dispatch1DJob(enc, w_pso, static_cast<NSUInteger>(n_u));
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// one_hot (native Metal single-pass 2D kernel)
// ---------------------------------------------------------------------------

Tensor one_hot_mps(const Tensor& self, int64_t num_classes) {
  if (self.dtype() != DType::Int64) {
    TP_THROW(RuntimeError,
             "one_hot is only applicable to index tensor of type LongTensor.");
  }
  const int64_t n = self.numel();
  if (n == 0) {
    if (num_classes <= 0) {
      TP_THROW(RuntimeError,
               "Can not infer total number of classes from empty tensor.");
    }
    auto sizes = static_cast<std::vector<int64_t>>(self.shape());
    sizes.push_back(num_classes);
    return Tensor::empty(sizes, DType::Int64, self.device());
  }
  Tensor in_c = materializeForGraph(self);
  if (num_classes == -1) {
    // Compute min/max in a single GPU reduction kernel and read via unified
    // memory to validate non-negative class ids and infer num_classes.
    Tensor bounds_gpu = Tensor::empty({2}, DType::Int64, self.device());
    auto mm_pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
            "bincount_minmax_long");
    const uint32_t n_u = static_cast<uint32_t>(n);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:mm_pso];
        [enc setBuffer:buf_of(bounds_gpu) offset:0 atIndex:0];
        [enc setBuffer:buf_of(in_c) offset:0 atIndex:1];
        [enc setBytes:&n_u length:sizeof(n_u) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    });
    synchronizeHostAccess();
    const int64_t* bp = bounds_gpu.data_ptr<int64_t>();
    if (bp[0] < 0) {
      TP_THROW(RuntimeError, "Class values must be non-negative.");
    }
    num_classes = bp[1] + 1;
  }
  TP_CHECK(num_classes >= 1, "num_classes should be positive");
  auto sizes = static_cast<std::vector<int64_t>>(self.shape());
  sizes.push_back(num_classes);
  Tensor out = Tensor::empty(sizes, DType::Int64, self.device());
  const uint64_t n_u64 = static_cast<uint64_t>(n);
  const uint64_t c_u64 = static_cast<uint64_t>(num_classes);
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "one_hot_i64");
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, in_c, out, n_u64, c_u64);
      mtl_dispatch3DJob(enc, pso, static_cast<NSUInteger>(num_classes),
                        static_cast<NSUInteger>(n), 1);
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// resize_ (native MPS storage resize)
// ---------------------------------------------------------------------------

Tensor& resize_inplace_mps(Tensor& self, const std::vector<int64_t>& size) {
  auto* impl = self.unsafeGetTensorImpl().get();
  if (static_cast<std::vector<int64_t>>(impl->sizes()) == size) {
    return self;
  }
  bool has_zero = false;
  for (int64_t s : size) {
    if (s < 0) {
      TP_THROW(ValueError, "resize_: negative sizes are not allowed");
    }
    has_zero = has_zero || (s == 0);
  }
  size_t new_numel = has_zero ? 0 : 1;
  for (int64_t s : size) {
    if (new_numel != 0 &&
        static_cast<size_t>(s) >
            std::numeric_limits<size_t>::max() / new_numel) {
      TP_THROW(RuntimeError, "resize_: requested size is too large");
    }
    new_numel *= static_cast<size_t>(s);
  }
  if (impl->itemsize() != 0 &&
      new_numel > std::numeric_limits<size_t>::max() / impl->itemsize()) {
    TP_THROW(RuntimeError, "resize_: requested storage is too large");
  }
  const size_t new_bytes = new_numel * impl->itemsize();
  if (!impl->has_storage()) {
    if (new_bytes > 0) {
      impl->set_storage(
          Storage(new_bytes, getAllocator(impl->device().type()), impl->device()));
    }
  } else if (new_bytes > impl->storage().nbytes()) {
    Storage storage = impl->storage();
    storage.set_nbytes(new_bytes);
  }
  impl->set_sizes_contiguous(size);
  return self;
}

// ---------------------------------------------------------------------------
// Fused GRU cell forward & backward (_thnn_fused_gru_cell[_backward])
// ---------------------------------------------------------------------------

namespace {

Tensor gru_gate_slice(const Tensor& t, int64_t idx, int64_t chunks) {
  const int64_t last = t.dim() - 1;
  const int64_t h = t.size(last) / chunks;
  return ops::slice(t, last, idx * h, (idx + 1) * h, 1);
}

} // namespace

std::tuple<Tensor, Tensor> thnn_fused_gru_cell_mps(
    const Tensor& input_gates, const Tensor& hidden_gates, const Tensor& hx,
    const std::optional<Tensor>& input_bias,
    const std::optional<Tensor>& hidden_bias) {
  Tensor gi = input_gates;
  Tensor gh = hidden_gates;
  if (input_bias.has_value() && input_bias->defined()) {
    gi = ops::add(gi, *input_bias);
  }
  if (hidden_bias.has_value() && hidden_bias->defined()) {
    gh = ops::add(gh, *hidden_bias);
  }
  Tensor r = ops::sigmoid(ops::add(gru_gate_slice(gi, 0, 3),
                                   gru_gate_slice(gh, 0, 3)));
  Tensor z = ops::sigmoid(ops::add(gru_gate_slice(gi, 1, 3),
                                   gru_gate_slice(gh, 1, 3)));
  Tensor gh_n = gru_gate_slice(gh, 2, 3);
  Tensor n = ops::tanh(ops::add(gru_gate_slice(gi, 2, 3), ops::mul(r, gh_n)));
  Tensor hy = ops::add(n, ops::mul(z, ops::sub(hx, n)));
  // Workspace layout: [r, z, n, hx, gh_n].
  Tensor workspace = ops::cat({r, z, n, hx, gh_n}, -1);
  return std::make_tuple(hy, workspace);
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
thnn_fused_gru_cell_backward_mps(const Tensor& grad_hy, const Tensor& workspace,
                                 bool has_bias) {
  Tensor r = gru_gate_slice(workspace, 0, 5);
  Tensor z = gru_gate_slice(workspace, 1, 5);
  Tensor n = gru_gate_slice(workspace, 2, 5);
  Tensor hx = gru_gate_slice(workspace, 3, 5);
  Tensor hgn = gru_gate_slice(workspace, 4, 5);
  Tensor ones_z = ops::ones_like(z);
  Tensor ones_r = ops::ones_like(r);
  Tensor one_minus_z = ops::sub(ones_z, z);
  Tensor sig_z = ops::mul(z, one_minus_z);
  Tensor sig_r = ops::mul(r, ops::sub(ones_r, r));
  Tensor gz = ops::mul(ops::mul(grad_hy, ops::sub(hx, n)), sig_z);
  Tensor n_sq = ops::mul(n, n);
  Tensor gn = ops::mul(ops::mul(grad_hy, one_minus_z),
                       ops::sub(ops::ones_like(n_sq), n_sq));
  Tensor gr = ops::mul(ops::mul(gn, hgn), sig_r);
  Tensor grad_hx = ops::mul(grad_hy, z);
  Tensor grad_input_gates = ops::cat({gr, gz, gn}, -1);
  Tensor grad_hidden_gates = ops::cat({gr, gz, ops::mul(r, gn)}, -1);
  Tensor grad_input_bias;
  Tensor grad_hidden_bias;
  if (has_bias) {
    std::vector<int64_t> reduce_dims;
    for (int64_t d = 0; d < grad_input_gates.dim() - 1; ++d) {
      reduce_dims.push_back(d);
    }
    grad_input_bias = ops::sum(grad_input_gates, reduce_dims, false);
    grad_hidden_bias = ops::sum(grad_hidden_gates, reduce_dims, false);
  }
  return std::make_tuple(grad_input_gates, grad_hidden_gates, grad_hx,
                         grad_input_bias, grad_hidden_bias);
}

// ---------------------------------------------------------------------------
// Async assertions (_assert_async, _assert_async.msg,
//                   _functional_assert_async.msg)
// ---------------------------------------------------------------------------

void assert_async_mps(const Tensor& self) {
  if (!ops::is_nonzero(self)) {
    TP_THROW(RuntimeError,
             "Expected Tensor with single nonzero value, but got zero");
  }
}

void assert_async_msg_mps(const Tensor& self, const std::string& assert_msg) {
  if (!ops::is_nonzero(self)) {
    TP_THROW(RuntimeError,
             !assert_msg.empty() ? assert_msg
                                 : std::string("Assertion is failed"));
  }
}

Tensor functional_assert_async_msg_mps(const Tensor& self,
                                       const std::string& assert_msg,
                                       const Tensor& dep_token) {
  assert_async_msg_mps(self, assert_msg);
  return dep_token.clone();
}

TENSORPLAY_LIBRARY_IMPL(MPS, MiscKernels) {
  m.impl("logsumexp", logsumexp_kernel);
  m.impl("norm", norm_kernel);
  m.impl("norm.dim", norm_dim_kernel);
  m.impl("equal", equal_kernel);
  m.impl("item", item_mps);
  m.impl("conj", conj_mps);
  m.impl("_foreach_copy_", foreach_copy_inplace_mps);
  m.impl("one_hot", one_hot_mps);
  m.impl("resize_", resize_inplace_mps);
  m.impl("_assert_async", assert_async_mps);
  m.impl("_assert_async.msg", assert_async_msg_mps);
  m.impl("_functional_assert_async.msg", functional_assert_async_msg_mps);

  // GatedDeltaNet (all 6 kernels)
  m.impl("_gdn_chunk_decay", gdn_chunk_decay_fwd_mps);
  m.impl("_gdn_chunk_decay_backward", gdn_chunk_decay_bwd_mps);
  m.impl("_gdn_unit_lower_tri_inv", gdn_unit_lower_tri_inv_fwd_mps);
  m.impl("_gdn_unit_lower_tri_inv_backward", gdn_unit_lower_tri_inv_bwd_mps);
  m.impl("_gdn_chunk_scan", gdn_chunk_scan_fwd_mps);
  m.impl("_gdn_chunk_scan_backward", gdn_chunk_scan_bwd_mps);

  // Fused Transformer ops
  m.impl("fused_rope", fused_rope_mps);
  m.impl("_fused_rope_neox", fused_rope_neox_mps);
  m.impl("_fused_rope_neox_backward", fused_rope_neox_backward_mps);
  m.impl("_fused_rope_neox_qk", fused_rope_neox_qk_mps);
  m.impl("_kv_cache_update", kv_cache_update_mps);
  m.impl("_gdn_conv1d_silu_step", gdn_conv1d_silu_step_mps);
  m.impl("_gdn_decode_step", gdn_decode_step_mps);
  m.impl("silu_mul", silu_mul_mps);
  m.impl("fused_swiglu", silu_mul_mps);
  m.impl("silu_mul_backward", silu_mul_backward_mps);
  m.impl("fused_swiglu_backward", silu_mul_backward_mps);
  m.impl("silu_and_mul", silu_and_mul_mps);
  m.impl("silu_and_mul_backward", silu_and_mul_backward_mps);

  // Vision spatial & dynamic ops
  m.impl("upsample_nearest2d", upsample_nearest2d_mps);
  m.impl("upsample_bilinear2d", upsample_bilinear2d_mps);
  m.impl("upsample_bicubic2d", upsample_bicubic2d_mps);
  m.impl("upsample_nearest2d_backward", upsample_nearest2d_backward_mps);
  m.impl("upsample_bilinear2d_backward", upsample_bilinear2d_backward_mps);
  m.impl("upsample_bicubic2d_backward", upsample_bicubic2d_backward_mps);
  m.impl("grid_sampler_2d", grid_sampler_2d_mps);
  m.impl("grid_sampler_2d_backward", grid_sampler_2d_backward_mps);
  m.impl("nonzero", nonzero_mps);
  m.impl("bincount", bincount_mps);

  // Native MPS RNN sequence & fused cell ops
  m.impl("lstm", lstm_mps);
  m.impl("gru", gru_mps);
  m.impl("rnn_tanh", rnn_tanh_mps);
  m.impl("rnn_relu", rnn_relu_mps);
  m.impl("_thnn_fused_lstm_cell", thnn_fused_lstm_cell_mps);
  m.impl("_thnn_fused_lstm_cell_backward_impl",
         thnn_fused_lstm_cell_backward_impl_mps);
  m.impl("_thnn_fused_gru_cell", thnn_fused_gru_cell_mps);
  m.impl("_thnn_fused_gru_cell_backward", thnn_fused_gru_cell_backward_mps);
}

} // namespace mps
} // namespace tensorplay
