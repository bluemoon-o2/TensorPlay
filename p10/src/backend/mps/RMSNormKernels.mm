#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "OperationUtils.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace mps {

namespace {

bool is_supported_rms_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

struct RMSNormVecParams {
  float eps;
  float inv_n;
  uint32_t axis_size;
  uint32_t flags;  // bit 0: has_weight, bit 1: skip_rstd, bit 2: weight_offset_one (+1)
};

struct RMSNormFwdPsoSet {
  id<MTLComputePipelineState> onepass = nil;
  id<MTLComputePipelineState> vec16 = nil;
  id<MTLComputePipelineState> single = nil;
  id<MTLComputePipelineState> looped = nil;
  uint32_t max_tptg_onepass = 1024;
  uint32_t max_tptg_vec16 = 512;
  uint32_t max_tptg_single = 1024;
  uint32_t max_tptg_looped = 1024;
};

int rms_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    default: return -1;
  }
}

const RMSNormFwdPsoSet& get_rms_fwd_psos(DType dt) {
  static std::mutex mu;
  static RMSNormFwdPsoSet cache[3];
  static std::atomic<bool> ready[3]{};
  const int slot = rms_dtype_slot(dt);
  if (ready[slot].load(std::memory_order_acquire)) {
    return cache[slot];
  }
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[slot].load(std::memory_order_relaxed)) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    auto& lib = MetalShaderLibrary::getBundledLibrary();
    RMSNormFwdPsoSet s;
    if (lib.hasFunction("rms_norm_1pass_" + dt_str)) {
      s.onepass = lib.getPipelineStateForFunc("rms_norm_1pass_" + dt_str);
      mpsRegisterPsoAccessMask((__bridge void*)s.onepass, 0x03u, 0x0Cu);
      s.max_tptg_onepass = std::max<uint32_t>(
          32u,
          (static_cast<uint32_t>([s.onepass maxTotalThreadsPerThreadgroup]) /
           32u) *
              32u);
    }
    s.vec16 = lib.getPipelineStateForFunc("rms_norm_vec16_" + dt_str);
    s.single = lib.getPipelineStateForFunc("rms_norm_" + dt_str);
    s.looped = lib.getPipelineStateForFunc("rms_norm_looped_" + dt_str);
    mpsRegisterPsoAccessMask((__bridge void*)s.vec16, 0x03u, 0x0Cu);
    mpsRegisterPsoAccessMask((__bridge void*)s.single, 0x03u, 0x0Cu);
    mpsRegisterPsoAccessMask((__bridge void*)s.looped, 0x03u, 0x0Cu);
    s.max_tptg_vec16 = std::max<uint32_t>(
        32u, (static_cast<uint32_t>([s.vec16 maxTotalThreadsPerThreadgroup]) /
              32u) *
                 32u);
    s.max_tptg_single = std::max<uint32_t>(
        32u, (static_cast<uint32_t>([s.single maxTotalThreadsPerThreadgroup]) /
              32u) *
                 32u);
    s.max_tptg_looped = std::max<uint32_t>(
        32u, (static_cast<uint32_t>([s.looped maxTotalThreadsPerThreadgroup]) /
              32u) *
                 32u);
    cache[slot] = s;
    ready[slot].store(true, std::memory_order_release);
  }
  return cache[slot];
}

const RMSNormFwdPsoSet& get_fused_add_rms_psos(DType dt) {
  static std::mutex mu;
  static RMSNormFwdPsoSet cache[3];
  static std::atomic<bool> ready[3]{};
  const int slot = rms_dtype_slot(dt);
  if (ready[slot].load(std::memory_order_acquire)) {
    return cache[slot];
  }
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[slot].load(std::memory_order_relaxed)) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    auto& lib = MetalShaderLibrary::getBundledLibrary();
    RMSNormFwdPsoSet s;
    s.vec16 = lib.getPipelineStateForFunc("fused_add_rms_norm_vec16_" + dt_str);
    s.single = lib.getPipelineStateForFunc("fused_add_rms_norm_" + dt_str);
    s.looped =
        lib.getPipelineStateForFunc("fused_add_rms_norm_looped_" + dt_str);
    mpsRegisterPsoAccessMask((__bridge void*)s.vec16, 0x07u, 0x18u);
    mpsRegisterPsoAccessMask((__bridge void*)s.single, 0x07u, 0x18u);
    mpsRegisterPsoAccessMask((__bridge void*)s.looped, 0x07u, 0x18u);
    s.max_tptg_vec16 = std::max<uint32_t>(
        32u, (static_cast<uint32_t>([s.vec16 maxTotalThreadsPerThreadgroup]) /
              32u) *
                 32u);
    s.max_tptg_single = std::max<uint32_t>(
        32u, (static_cast<uint32_t>([s.single maxTotalThreadsPerThreadgroup]) /
              32u) *
                 32u);
    s.max_tptg_looped = std::max<uint32_t>(
        32u, (static_cast<uint32_t>([s.looped maxTotalThreadsPerThreadgroup]) /
              32u) *
                 32u);
    cache[slot] = s;
    ready[slot].store(true, std::memory_order_release);
  }
  return cache[slot];
}

struct RMSNormBwdPsoSet {
  id<MTLComputePipelineState> dx_vec16 = nil;
  id<MTLComputePipelineState> dx_single = nil;
  id<MTLComputePipelineState> dx_looped = nil;
  id<MTLComputePipelineState> dw_direct = nil;
  id<MTLComputePipelineState> dw_part = nil;
  id<MTLComputePipelineState> dw_fin = nil;
  uint32_t max_tptg_dx_vec16 = 512;
  uint32_t max_tptg_dx_single = 1024;
  uint32_t max_tptg_dx_looped = 1024;
};

const RMSNormBwdPsoSet& get_rms_bwd_psos(DType dt) {
  static std::mutex mu;
  static RMSNormBwdPsoSet cache[3];
  static std::atomic<bool> ready[3]{};
  const int slot = rms_dtype_slot(dt);
  if (ready[slot].load(std::memory_order_acquire)) {
    return cache[slot];
  }
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[slot].load(std::memory_order_relaxed)) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    auto& lib = MetalShaderLibrary::getBundledLibrary();
    RMSNormBwdPsoSet s;
    s.dx_vec16 = lib.getPipelineStateForFunc("rms_norm_bwd_input_vec16_" + dt_str);
    s.dx_single = lib.getPipelineStateForFunc("rms_norm_bwd_input_" + dt_str);
    s.dx_looped =
        lib.getPipelineStateForFunc("rms_norm_bwd_input_looped_" + dt_str);
    s.dw_direct =
        lib.getPipelineStateForFunc("rms_norm_bwd_weight_direct_" + dt_str);
    s.dw_part =
        lib.getPipelineStateForFunc("rms_norm_bwd_weight_part_" + dt_str);
    s.dw_fin =
        lib.getPipelineStateForFunc("rms_norm_bwd_weight_finalize_" + dt_str);
    mpsRegisterPsoAccessMask((__bridge void*)s.dx_vec16, 0x1Eu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.dx_single, 0x1Eu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.dx_looped, 0x1Eu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.dw_direct, 0x0Eu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.dw_part, 0x0Eu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.dw_fin, 0x02u, 0x01u);
    auto round_max = [](id<MTLComputePipelineState> p) -> uint32_t {
      return std::max<uint32_t>(
          32u,
          (static_cast<uint32_t>([p maxTotalThreadsPerThreadgroup]) / 32u) * 32u);
    };
    s.max_tptg_dx_vec16 = round_max(s.dx_vec16);
    s.max_tptg_dx_single = round_max(s.dx_single);
    s.max_tptg_dx_looped = round_max(s.dx_looped);
    cache[slot] = s;
    ready[slot].store(true, std::memory_order_release);
  }
  return cache[slot];
}

// Chooses optimal threadgroup size for 128-bit coalesced RMSNorm vec kernels
// (float4 for FP32, uint4 = 8 elems for FP16/BF16).
bool can_use_rms_vec16(DType dt, int64_t N, uint32_t max_tptg) {
  if (N < 32 || N > 8192) {
    return false;
  }
  const uint32_t cap = std::min<uint32_t>(512u, max_tptg);
  if (dt == DType::Float32) {
    return ((N & 3) == 0) &&
           (static_cast<uint64_t>(N >> 2) <= static_cast<uint64_t>(cap) * 4ull);
  }
  return ((N & 7) == 0) &&
         (static_cast<uint64_t>(N >> 3) <= static_cast<uint64_t>(cap) * 2ull);
}

uint32_t choose_rms_vec16_tptg(DType dt, int64_t N, uint32_t max_tptg) {
  const uint64_t num_vec =
      (dt == DType::Float32) ? static_cast<uint64_t>(N >> 2)
                             : static_cast<uint64_t>(N >> 3);
  const uint64_t rounded = 32ull * ((num_vec + 31ull) / 32ull);
  return static_cast<uint32_t>(
      std::clamp<uint64_t>(rounded, 32ull, std::min<uint32_t>(512u, max_tptg)));
}

// Returns {outer_rows, inner_size} and validates normalized_shape against input.
std::pair<int64_t, int64_t> split_normalized_shape(
    const Tensor& input,
    const std::vector<int64_t>& normalized_shape) {
  const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
  const int64_t input_ndim = input.dim();
  if (norm_ndim > input_ndim) {
    TP_THROW(RuntimeError,
             "rms_norm: normalized_shape is larger than input dims");
  }
  if (norm_ndim == 1) {
    const int64_t inner = normalized_shape[0];
    if (input.size(input_ndim - 1) != inner) {
      TP_THROW(RuntimeError,
               "rms_norm: input shape mismatch with normalized_shape at dim ",
               input_ndim - 1);
    }
    const int64_t outer = (inner == 0) ? 0 : (input.numel() / inner);
    return {outer, inner};
  }
  int64_t inner = 1;
  for (int64_t i = 0; i < norm_ndim; ++i) {
    const int64_t dim = input_ndim - norm_ndim + i;
    if (input.size(dim) != normalized_shape[static_cast<size_t>(i)]) {
      TP_THROW(RuntimeError,
               "rms_norm: input shape mismatch with normalized_shape at dim ",
               dim);
    }
    inner *= normalized_shape[static_cast<size_t>(i)];
  }
  const int64_t outer = (inner == 0) ? 0 : (input.numel() / inner);
  return {outer, inner};
}

size_t compute_rms_tptg(id<MTLComputePipelineState> pso, int64_t N,
                        bool looped) {
  constexpr size_t kReads = 4;
  constexpr size_t kSimdSize = 32;
  const size_t max_tptg =
      std::max<size_t>(kSimdSize, (static_cast<size_t>(
                                       [pso maxTotalThreadsPerThreadgroup]) /
                                   kSimdSize) *
                                      kSimdSize);
  if (looped) {
    return max_tptg;
  }
  const size_t tg_needed = (static_cast<size_t>(N) + kReads - 1) / kReads;
  const size_t simds = (tg_needed + kSimdSize - 1) / kSimdSize;
  return std::max<size_t>(kSimdSize, std::min<size_t>(kSimdSize * simds, max_tptg));
}

std::tuple<Tensor, Tensor> rms_norm_forward_dims(
    const Tensor& input,
    int64_t M,
    int64_t N,
    int64_t norm_ndim,
    const std::optional<Tensor>& weight_opt,
    std::optional<double> eps_opt,
    bool need_rstd,
    bool weight_offset_one = false) {
  const DType dt = input.dtype();
  const double eps = eps_opt.has_value()
      ? *eps_opt
      : static_cast<double>(std::numeric_limits<float>::epsilon());

  Tensor input_c = (input.is_contiguous() && input.storage_offset() == 0)
                       ? input
                       : materializeForGraph(input);
  const auto in_sizes = input.sizes();
  std::vector<int64_t> out_shape(in_sizes.begin(), in_sizes.end());
  Tensor output(out_shape, dt, input.device());

  Tensor rstd;
  if (need_rstd) {
    const int64_t input_ndim = static_cast<int64_t>(in_sizes.size());
    const int64_t axis = input_ndim - norm_ndim;
    std::vector<int64_t> stat_shape;
    stat_shape.reserve(static_cast<size_t>(input_ndim));
    for (int64_t i = 0; i < axis; ++i) {
      stat_shape.push_back(in_sizes[static_cast<size_t>(i)]);
    }
    for (int64_t i = axis; i < input_ndim; ++i) {
      stat_shape.push_back(1);
    }
    rstd = Tensor(stat_shape, DType::Float32, input.device());
  }

  const bool has_w = weight_opt.has_value() && weight_opt->defined();
  Tensor weight_c;
  if (has_w) {
    if (!weight_opt->device().is_mps()) {
      TP_THROW(RuntimeError, "rms_norm: weight must be on MPS device");
    }
    if (weight_opt->dtype() != dt) {
      TP_THROW(RuntimeError,
               "rms_norm: weight dtype must match input dtype");
    }
    if (weight_opt->numel() != N) {
      TP_THROW(RuntimeError,
               "rms_norm: weight numel must match normalized size");
    }
    weight_c = (weight_opt->is_contiguous() && weight_opt->storage_offset() == 0)
                   ? *weight_opt
                   : materializeForGraph(*weight_opt);
  }

  if (input_c.numel() == 0 || M == 0 || N == 0) {
    return {output, rstd};
  }

  const Tensor& weight_arg = has_w ? weight_c : input_c;
  void* in_buf = getMTLBufferFromPointer(input_c.data_ptr());
  void* w_buf = has_w ? getMTLBufferFromPointer(weight_arg.data_ptr()) : in_buf;
  void* out_buf = getMTLBufferFromPointer(output.data_ptr());
  void* rstd_buf = need_rstd ? getMTLBufferFromPointer(rstd.data_ptr()) : out_buf;
  if (!in_buf || !w_buf || !out_buf || !rstd_buf) {
    TP_THROW(RuntimeError,
             "rms_norm: MPS tensor storage is not managed by MPS allocator");
  }

  const RMSNormFwdPsoSet& psos = get_rms_fwd_psos(dt);
  const bool aligned16 =
      (reinterpret_cast<uintptr_t>(input_c.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0) &&
      (!has_w || reinterpret_cast<uintptr_t>(weight_arg.data_ptr()) % 16 == 0);
  const bool use_vec16 =
      aligned16 && can_use_rms_vec16(dt, N, psos.max_tptg_vec16);

  const uint32_t flags = (has_w ? 1u : 0u) | (need_rstd ? 0u : 2u) |
                         (weight_offset_one ? 4u : 0u);
  MPSStream* mpsStream = getCurrentMPSStream();

  if (use_vec16) {
    const uint64_t num_vec =
        (dt == DType::Float32) ? static_cast<uint64_t>(N >> 2)
                               : static_cast<uint64_t>(N >> 3);
    const uint32_t tptg = choose_rms_vec16_tptg(dt, N, psos.max_tptg_vec16);
    const bool use_onepass =
        !mpsStream->isCapturing() && psos.onepass != nil &&
        num_vec <= static_cast<uint64_t>(tptg) &&
        tptg <= psos.max_tptg_onepass;
    RMSNormVecParams params{
        static_cast<float>(eps),
        1.0f / static_cast<float>(N),
        static_cast<uint32_t>(N),
        flags};
    id<MTLComputePipelineState> pso = use_onepass ? psos.onepass : psos.vec16;
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:pso];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:0];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)w_buf offset:0 atIndex:1];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:2];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)rstd_buf offset:0 atIndex:3];
        [computeEncoder setBytes:&params length:sizeof(params) atIndex:4];
        [computeEncoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
      }
    });
    return {output, rstd};
  }

  const float eps_f = static_cast<float>(eps);
  const uint32_t axis_size = static_cast<uint32_t>(N);
  const bool looped = static_cast<uint64_t>(N) >
                      static_cast<uint64_t>(psos.max_tptg_single) * 4ull;
  id<MTLComputePipelineState> pso = looped ? psos.looped : psos.single;
  const uint32_t max_tptg = looped ? psos.max_tptg_looped : psos.max_tptg_single;
  uint32_t threadgroup_size = max_tptg;
  if (!looped) {
    const uint64_t tg_needed = (static_cast<uint64_t>(N) + 3ull) / 4ull;
    const uint64_t simds = (tg_needed + 31ull) / 32ull;
    threadgroup_size = static_cast<uint32_t>(
        std::max<uint64_t>(32ull, std::min<uint64_t>(32ull * simds, max_tptg)));
  }

  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:pso];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:0];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)w_buf offset:0 atIndex:1];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:2];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)rstd_buf offset:0 atIndex:3];
      [computeEncoder setBytes:&eps_f length:sizeof(eps_f) atIndex:4];
      [computeEncoder setBytes:&axis_size length:sizeof(axis_size) atIndex:5];
      [computeEncoder setBytes:&flags length:sizeof(flags) atIndex:6];
      [computeEncoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threadgroup_size, 1, 1)];
    }
  });

  return {output, rstd};
}

// Common forward used by `rms_norm`, `offset_rms_norm`, and `_fused_rms_norm`.
// Avoids allocating a dummy all-ones tensor when weight is absent, and skips
// allocating `rstd` when called from inference `rms_norm`.
std::tuple<Tensor, Tensor> rms_norm_forward(
    const Tensor& input,
    const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight_opt,
    std::optional<double> eps_opt,
    bool need_rstd,
    bool weight_offset_one = false) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "rms_norm: expected input on MPS device");
  }
  const DType dt = input.dtype();
  if (!is_supported_rms_dtype(dt)) {
    TP_THROW(RuntimeError,
             "rms_norm: MPS supports float32, float16 and bfloat16 only");
  }
  const auto norm_split = split_normalized_shape(input, normalized_shape);
  return rms_norm_forward_dims(
      input, norm_split.first, norm_split.second,
      static_cast<int64_t>(normalized_shape.size()), weight_opt, eps_opt,
      need_rstd, weight_offset_one);
}

Tensor rms_norm_kernel(const Tensor& input,
                       const std::vector<int64_t>& normalized_shape,
                       const std::optional<Tensor>& weight,
                       std::optional<double> eps) {
  return std::get<0>(
      rms_norm_forward(input, normalized_shape, weight, eps, /*need_rstd=*/false));
}

Tensor offset_rms_norm_kernel(const Tensor& input,
                              const std::vector<int64_t>& normalized_shape,
                              const std::optional<Tensor>& weight,
                              std::optional<double> eps) {
  return std::get<0>(rms_norm_forward(input, normalized_shape, weight, eps,
                                      /*need_rstd=*/false,
                                      /*weight_offset_one=*/true));
}

// Single-pass residual-add + RMSNorm (standard or Gemma +1 weight offset).
// Returns {normalized_output, updated_residual}.
std::tuple<Tensor, Tensor> fused_add_rms_norm_forward(
    const Tensor& input,
    const Tensor& residual,
    const std::optional<Tensor>& weight_opt,
    std::optional<double> eps_opt,
    bool weight_offset_one) {
  if (!input.device().is_mps() || !residual.device().is_mps()) {
    TP_THROW(RuntimeError,
             "fused_add_rms_norm: input and residual must be on MPS device");
  }
  const DType dt = input.dtype();
  if (!is_supported_rms_dtype(dt) || residual.dtype() != dt) {
    TP_THROW(RuntimeError,
             "fused_add_rms_norm: MPS requires matching float32/float16/bfloat16");
  }
  const auto in_sizes = input.sizes();
  const auto res_sizes = residual.sizes();
  if (in_sizes.size() == 0 || in_sizes.size() != res_sizes.size()) {
    TP_THROW(RuntimeError,
             "fused_add_rms_norm: input and residual shapes must match");
  }
  for (size_t i = 0; i < in_sizes.size(); ++i) {
    if (in_sizes[i] != res_sizes[i]) {
      TP_THROW(RuntimeError,
               "fused_add_rms_norm: input and residual shapes must match");
    }
  }
  const int64_t N = in_sizes[in_sizes.size() - 1];
  const int64_t M = (N == 0) ? 0 : (input.numel() / N);
  const double eps = eps_opt.has_value()
      ? *eps_opt
      : static_cast<double>(std::numeric_limits<float>::epsilon());

  Tensor input_c = (input.is_contiguous() && input.storage_offset() == 0)
                       ? input
                       : materializeForGraph(input);
  Tensor res_c = (residual.is_contiguous() && residual.storage_offset() == 0)
                     ? residual
                     : materializeForGraph(residual);
  std::vector<int64_t> in_shape(in_sizes.begin(), in_sizes.end());
  Tensor output(in_shape, dt, input.device());
  Tensor updated(in_shape, dt, input.device());

  const bool has_w = weight_opt.has_value() && weight_opt->defined();
  Tensor weight_c;
  if (has_w) {
    if (!weight_opt->device().is_mps()) {
      TP_THROW(RuntimeError,
               "fused_add_rms_norm: weight must be on MPS device");
    }
    if (weight_opt->numel() != N) {
      TP_THROW(RuntimeError,
               "fused_add_rms_norm: weight size must match last input dim");
    }
    Tensor w_dt = (weight_opt->dtype() == dt) ? *weight_opt : weight_opt->to(dt);
    weight_c = (w_dt.is_contiguous() && w_dt.storage_offset() == 0)
                   ? w_dt
                   : materializeForGraph(w_dt);
  }

  if (input_c.numel() == 0 || M == 0 || N == 0) {
    return {output, updated};
  }

  const Tensor& weight_arg = has_w ? weight_c : input_c;
  void* in_buf = getMTLBufferFromPointer(input_c.data_ptr());
  void* res_buf = getMTLBufferFromPointer(res_c.data_ptr());
  void* w_buf = getMTLBufferFromPointer(weight_arg.data_ptr());
  void* out_buf = getMTLBufferFromPointer(output.data_ptr());
  void* upd_buf = getMTLBufferFromPointer(updated.data_ptr());
  if (!in_buf || !res_buf || !w_buf || !out_buf || !upd_buf) {
    TP_THROW(RuntimeError,
             "fused_add_rms_norm: MPS tensor storage is not managed by MPS allocator");
  }

  const RMSNormFwdPsoSet& psos = get_fused_add_rms_psos(dt);
  const bool aligned16 =
      (reinterpret_cast<uintptr_t>(input_c.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(res_c.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(updated.data_ptr()) % 16 == 0) &&
      (!has_w || reinterpret_cast<uintptr_t>(weight_arg.data_ptr()) % 16 == 0);
  const bool use_vec16 =
      aligned16 && can_use_rms_vec16(dt, N, psos.max_tptg_vec16);

  const uint32_t flags = (has_w ? 1u : 0u) | (weight_offset_one ? 4u : 0u);
  RMSNormVecParams params{
      static_cast<float>(eps),
      1.0f / static_cast<float>(N),
      static_cast<uint32_t>(N),
      flags};

  id<MTLComputePipelineState> pso = nil;
  uint32_t tptg = 32u;
  if (use_vec16) {
    tptg = choose_rms_vec16_tptg(dt, N, psos.max_tptg_vec16);
    pso = psos.vec16;
  } else {
    const bool looped = static_cast<uint64_t>(N) >
                        static_cast<uint64_t>(psos.max_tptg_single) * 4ull;
    pso = looped ? psos.looped : psos.single;
    const uint32_t max_tptg = looped ? psos.max_tptg_looped : psos.max_tptg_single;
    if (looped) {
      tptg = max_tptg;
    } else {
      const uint64_t tg_needed = (static_cast<uint64_t>(N) + 3ull) / 4ull;
      const uint64_t simds = (tg_needed + 31ull) / 32ull;
      tptg = static_cast<uint32_t>(
          std::max<uint64_t>(32ull, std::min<uint64_t>(32ull * simds, max_tptg)));
    }
  }

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:pso];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:0];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)res_buf offset:0 atIndex:1];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)w_buf offset:0 atIndex:2];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:3];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)upd_buf offset:0 atIndex:4];
      [computeEncoder setBytes:&params length:sizeof(params) atIndex:5];
      [computeEncoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
  return {output, updated};
}

std::tuple<Tensor, Tensor> fused_add_rms_norm_kernel(
    const Tensor& input,
    const Tensor& residual,
    const std::optional<Tensor>& weight,
    std::optional<double> eps,
    bool weight_offset_one) {
  return fused_add_rms_norm_forward(
      input, residual, weight, eps, weight_offset_one);
}

std::tuple<Tensor, Tensor> fused_rms_norm_kernel(
    const Tensor& input,
    const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight,
    std::optional<double> eps) {
  return rms_norm_forward(input, normalized_shape, weight, eps, /*need_rstd=*/true);
}

// Native Metal backward for fused RMSNorm in FP32 accumulation:
//   x_hat    = x * rstd
//   d_input  = (d_y * w - x_hat * mean(d_y * w * x_hat)) * rstd
//   d_weight = sum(d_y * x * rstd) over outer rows M (written in weight->dtype())
std::tuple<Tensor, Tensor> fused_rms_norm_backward_kernel(
    const Tensor& grad_out,
    const Tensor& input,
    const std::vector<int64_t>& normalized_shape,
    const Tensor& rstd,
    const std::optional<Tensor>& weight,
    const std::vector<bool>& output_mask) {
  if (!input.device().is_mps() || !grad_out.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_fused_rms_norm_backward: inputs must be on MPS device");
  }
  const DType dt = input.dtype();
  if (!is_supported_rms_dtype(dt)) {
    TP_THROW(RuntimeError,
             "_fused_rms_norm_backward: MPS supports float32, float16 and "
             "bfloat16 only");
  }

  const auto norm_split = split_normalized_shape(input, normalized_shape);
  const int64_t M = norm_split.first;
  const int64_t N = norm_split.second;

  const bool has_w = weight.has_value() && weight->defined();
  const bool need_dx = output_mask.empty() || output_mask[0];
  const bool need_dw = output_mask.size() > 1 && output_mask[1] && has_w;

  Tensor grad_input;
  Tensor grad_weight;

  if (M == 0 || N == 0) {
    if (need_dx) {
      grad_input = Tensor::empty(
          static_cast<std::vector<int64_t>>(input.shape()), dt, input.device());
    }
    if (need_dw) {
      grad_weight = Tensor::zeros(
          static_cast<std::vector<int64_t>>(weight->shape()), weight->dtype(),
          weight->device());
    }
    return {grad_input, grad_weight};
  }

  Tensor input_c = materializeForGraph(input);
  Tensor grad_out_cast =
      (grad_out.dtype() == dt) ? grad_out : grad_out.to(dt);
  Tensor grad_out_c = materializeForGraph(grad_out_cast);
  Tensor rstd_f32 = materializeForGraph(
      rstd.dtype() == DType::Float32 ? rstd : rstd.to(DType::Float32));

  const DType weight_dt = has_w ? weight->dtype() : dt;
  Tensor weight_c;
  if (has_w) {
    if (!weight->device().is_mps()) {
      TP_THROW(RuntimeError,
               "_fused_rms_norm_backward: weight must be on MPS device");
    }
    if (!is_supported_rms_dtype(weight_dt)) {
      TP_THROW(RuntimeError,
               "_fused_rms_norm_backward: weight must be float32, float16, or "
               "bfloat16");
    }
    Tensor w_cast = (weight_dt == dt) ? *weight : weight->to(dt);
    weight_c = materializeForGraph(w_cast);
  }

  const RMSNormBwdPsoSet& bpsos = get_rms_bwd_psos(dt);
  MPSStream* mpsStream = getCurrentMPSStream();

  if (need_dx) {
    const auto in_sizes = input_c.sizes();
    std::vector<int64_t> dx_shape(in_sizes.begin(), in_sizes.end());
    grad_input = Tensor(dx_shape, dt, input_c.device());

    const Tensor& w_arg = has_w ? weight_c : input_c;
    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(grad_input.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(grad_out_c.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(input_c.data_ptr()) % 16 == 0) &&
        (!has_w || reinterpret_cast<uintptr_t>(w_arg.data_ptr()) % 16 == 0);
    const bool use_vec16 =
        aligned16 && can_use_rms_vec16(dt, N, bpsos.max_tptg_dx_vec16);

    id<MTLComputePipelineState> pso = nil;
    size_t threadgroup_size = 32;
    if (use_vec16) {
      pso = bpsos.dx_vec16;
      threadgroup_size = choose_rms_vec16_tptg(dt, N, bpsos.max_tptg_dx_vec16);
    } else {
      const bool looped = static_cast<uint64_t>(N) >
                          static_cast<uint64_t>(bpsos.max_tptg_dx_single) * 4ull;
      pso = looped ? bpsos.dx_looped : bpsos.dx_single;
      threadgroup_size = compute_rms_tptg(pso, N, looped);
    }
    const uint32_t axis_size = static_cast<uint32_t>(N);
    const uint32_t has_weight_flag = has_w ? 1u : 0u;

    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso];
        mtl_setArgs(encoder, grad_input, grad_out_c, input_c, w_arg, rstd_f32,
                    axis_size, has_weight_flag);
        [encoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threadgroup_size, 1, 1)];
      }
    });
  }

  if (need_dw) {
    const auto w_sizes = weight->sizes();
    std::vector<int64_t> dw_shape(w_sizes.begin(), w_sizes.end());
    grad_weight = Tensor(dw_shape, weight_dt, weight->device());
    const uint32_t M_u = static_cast<uint32_t>(M);
    const uint32_t N_u = static_cast<uint32_t>(N);
    const uint32_t grid_x =
        static_cast<uint32_t>((static_cast<uint64_t>(N) + 31ull) / 32ull);
    uint32_t gy = 1u;
    if (M >= 512) {
      gy = static_cast<uint32_t>(
          std::min<int64_t>(64, std::max<int64_t>(1, (M + 255) / 256)));
    }

    if (gy == 1u && weight_dt == dt) {
      id<MTLComputePipelineState> pso_dw = bpsos.dw_direct;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_dw];
          mtl_setArgs(encoder, grad_weight, grad_out_c, input_c, rstd_f32, M_u,
                      N_u);
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
      });
    } else if (gy == 1u && weight_dt == DType::Float32) {
      id<MTLComputePipelineState> pso_part = bpsos.dw_part;
      const uint32_t one = 1u;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_part];
          mtl_setArgs(encoder, grad_weight, grad_out_c, input_c, rstd_f32, M_u,
                      N_u, one);
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
      });
    } else {
      Tensor partials(std::vector<int64_t>{static_cast<int64_t>(gy), N},
                      DType::Float32, input_c.device());
      id<MTLComputePipelineState> pso_part = bpsos.dw_part;
      id<MTLComputePipelineState> pso_fin = get_rms_bwd_psos(weight_dt).dw_fin;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_part];
          mtl_setArgs(encoder, partials, grad_out_c, input_c, rstd_f32, M_u,
                      N_u, gy);
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, gy, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

          [encoder setComputePipelineState:pso_fin];
          mtl_setArgs(encoder, grad_weight, partials, N_u, gy);
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
      });
    }
  }

  return {grad_input, grad_weight};
}

}  // namespace

P10_API Tensor mps_rms_norm_infer_ptr(const Tensor& input,
                                      const Tensor* weight_ptr,
                                      double eps) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "rms_norm: expected input on MPS device");
  }
  const DType dt = input.dtype();
  if (!is_supported_rms_dtype(dt)) {
    TP_THROW(RuntimeError,
             "rms_norm: MPS supports float32, float16 and bfloat16 only");
  }
  const auto in_sizes = input.sizes();
  const int64_t ndim = static_cast<int64_t>(in_sizes.size());
  if (ndim < 1) {
    TP_THROW(RuntimeError, "rms_norm: expected at least 1D input");
  }
  const int64_t N = in_sizes[static_cast<size_t>(ndim - 1)];
  const int64_t numel = input.numel();
  const int64_t M = (N == 0) ? 0 : (numel / N);

  const bool has_w = (weight_ptr != nullptr && weight_ptr->defined());
  Tensor in_tmp, w_tmp;
  const Tensor* in_p = &input;
  if (!input.is_contiguous() || input.storage_offset() != 0) {
    in_tmp = materializeForGraph(input);
    in_p = &in_tmp;
  }
  const Tensor* w_p = in_p;
  if (has_w) {
    if (!weight_ptr->device().is_mps()) {
      TP_THROW(RuntimeError, "rms_norm: weight must be on MPS device");
    }
    if (weight_ptr->dtype() != dt) {
      TP_THROW(RuntimeError,
               "rms_norm: weight dtype must match input dtype");
    }
    if (weight_ptr->numel() != N) {
      TP_THROW(RuntimeError,
               "rms_norm: weight numel must match normalized size");
    }
    if (weight_ptr->is_contiguous() && weight_ptr->storage_offset() == 0) {
      w_p = weight_ptr;
    } else {
      w_tmp = materializeForGraph(*weight_ptr);
      w_p = &w_tmp;
    }
  }

  std::vector<int64_t> out_shape(in_sizes.begin(), in_sizes.end());
  Tensor output(out_shape, dt, input.device());
  if (numel == 0 || M == 0 || N == 0) {
    return output;
  }

  const void* in_data = in_p->data_ptr();
  const void* w_data = w_p->data_ptr();
  void* out_data = output.data_ptr();
  void* in_buf = getMTLBufferFromPointer(in_data);
  void* w_buf = has_w ? getMTLBufferFromPointer(w_data) : in_buf;
  void* out_buf = getMTLBufferFromPointer(out_data);
  if (!in_buf || !w_buf || !out_buf) {
    TP_THROW(RuntimeError,
             "rms_norm: MPS tensor storage is not managed by MPS allocator");
  }

  const RMSNormFwdPsoSet& psos = get_rms_fwd_psos(dt);
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(in_data) |
        reinterpret_cast<uintptr_t>(out_data) |
        (has_w ? reinterpret_cast<uintptr_t>(w_data) : 0u)) &
       15u) == 0u;
  const uint32_t flags = (has_w ? 1u : 0u) | 2u;
  MPSStream* mpsStream = getCurrentMPSStream();

  if (aligned16 && can_use_rms_vec16(dt, N, psos.max_tptg_vec16)) {
    const uint64_t num_vec =
        (dt == DType::Float32) ? static_cast<uint64_t>(N >> 2)
                               : static_cast<uint64_t>(N >> 3);
    const uint32_t tptg = choose_rms_vec16_tptg(dt, N, psos.max_tptg_vec16);
    const bool use_onepass =
        !mpsStream->isCapturing() && psos.onepass != nil &&
        num_vec <= static_cast<uint64_t>(tptg) &&
        tptg <= psos.max_tptg_onepass;
    RMSNormVecParams params{
        static_cast<float>(eps),
        1.0f / static_cast<float>(N),
        static_cast<uint32_t>(N),
        flags};
    id<MTLComputePipelineState> pso = use_onepass ? psos.onepass : psos.vec16;
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:pso];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:0];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)w_buf offset:0 atIndex:1];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:2];
        [computeEncoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:3];
        [computeEncoder setBytes:&params length:sizeof(params) atIndex:4];
        [computeEncoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
      }
    });
    return output;
  }

  const float eps_f = static_cast<float>(eps);
  const uint32_t axis_size = static_cast<uint32_t>(N);
  const bool looped = static_cast<uint64_t>(N) >
                      static_cast<uint64_t>(psos.max_tptg_single) * 4ull;
  id<MTLComputePipelineState> pso = looped ? psos.looped : psos.single;
  const uint32_t max_tptg = looped ? psos.max_tptg_looped : psos.max_tptg_single;
  uint32_t threadgroup_size = max_tptg;
  if (!looped) {
    const uint64_t tg_needed = (static_cast<uint64_t>(N) + 3ull) / 4ull;
    const uint64_t simds = (tg_needed + 31ull) / 32ull;
    threadgroup_size = static_cast<uint32_t>(
        std::max<uint64_t>(32ull, std::min<uint64_t>(32ull * simds, max_tptg)));
  }

  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:pso];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:0];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)w_buf offset:0 atIndex:1];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:2];
      [computeEncoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:3];
      [computeEncoder setBytes:&eps_f length:sizeof(eps_f) atIndex:4];
      [computeEncoder setBytes:&axis_size length:sizeof(axis_size) atIndex:5];
      [computeEncoder setBytes:&flags length:sizeof(flags) atIndex:6];
      [computeEncoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threadgroup_size, 1, 1)];
    }
  });
  return output;
}

P10_API Tensor mps_rms_norm_infer(const Tensor& input,
                                  const std::optional<Tensor>& weight,
                                  double eps) {
  const Tensor* w_ptr =
      (weight.has_value() && weight->defined()) ? &(*weight) : nullptr;
  return mps_rms_norm_infer_ptr(input, w_ptr, eps);
}

TENSORPLAY_LIBRARY_IMPL(MPS, RMSNormKernels) {
  m.impl("rms_norm", rms_norm_kernel);
  m.impl("offset_rms_norm", offset_rms_norm_kernel);
  m.impl("fused_add_rms_norm", fused_add_rms_norm_kernel);
  m.impl("_fused_rms_norm", fused_rms_norm_kernel);
  m.impl("_fused_rms_norm_backward", fused_rms_norm_backward_kernel);
}

}  // namespace mps
}  // namespace tensorplay
