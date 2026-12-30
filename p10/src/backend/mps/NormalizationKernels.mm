#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "OperationUtils.h"
#include "OutWrite.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/kernels/Normalization.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tensorplay {
namespace mps {

namespace {

bool is_metal_norm_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

int norm_float_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    default: return -1;
  }
}

struct NormDtypePsos {
  id<MTLComputePipelineState> ln_simd = nil;
  id<MTLComputePipelineState> ln_vec16 = nil;
  id<MTLComputePipelineState> ln_fast = nil;
  id<MTLComputePipelineState> ln_looped = nil;
  id<MTLComputePipelineState> ln_moments = nil;
  id<MTLComputePipelineState> ln_bwd_in_vec16 = nil;
  id<MTLComputePipelineState> ln_bwd_in = nil;
  id<MTLComputePipelineState> ln_bwd_wb = nil;
  id<MTLComputePipelineState> ln_bwd_wb_fin = nil;
  id<MTLComputePipelineState> bn_eval_vec4 = nil;
  id<MTLComputePipelineState> bn_eval = nil;
  id<MTLComputePipelineState> bn_stats_part = nil;
  id<MTLComputePipelineState> bn_apply_vec4 = nil;
  id<MTLComputePipelineState> bn_apply = nil;
  id<MTLComputePipelineState> bn_upd_running = nil;
  id<MTLComputePipelineState> bn_bwd_fused_part = nil;
  id<MTLComputePipelineState> bn_bwd_red_part = nil;
  id<MTLComputePipelineState> bn_bwd_in_vec4 = nil;
  id<MTLComputePipelineState> bn_bwd_in = nil;
  id<MTLComputePipelineState> gn_fwd = nil;
  id<MTLComputePipelineState> gn_moments = nil;
  id<MTLComputePipelineState> gn_bwd_sums = nil;
  id<MTLComputePipelineState> gn_bwd_in = nil;
  id<MTLComputePipelineState> in_moments = nil;
  id<MTLComputePipelineState> in_upd_running = nil;
  id<MTLComputePipelineState> bn_upd_running_unbiased = nil;
  id<MTLComputePipelineState> bn_bwd_elemt_count = nil;
  uint32_t max_tptg_ln_simd = 512;
  uint32_t max_tptg_ln_vec16 = 512;
  uint32_t max_tptg_ln_fast = 1024;
  uint32_t max_tptg_ln_bwd_vec16 = 512;
};

struct NormCommonPsos {
  id<MTLComputePipelineState> bn_stats_fin = nil;
  id<MTLComputePipelineState> bn_var_to_invstd = nil;
  id<MTLComputePipelineState> bn_bwd_fused_fin = nil;
  id<MTLComputePipelineState> bn_bwd_red_fin = nil;
  id<MTLComputePipelineState> bn_gather_stats = nil;
  id<MTLComputePipelineState> gn_bwd_wb = nil;
};

struct InstanceNormRunningParamsHost {
  uint32_t batch;
  uint32_t channels;
  uint32_t spatial;
  float momentum;
};

struct BatchNormGatherStatsParamsHost {
  uint32_t world_size;
  uint32_t channels;
  uint32_t flags;
  float eps;
  float momentum;
};

struct BatchNormBwdElemtCountParamsHost {
  uint32_t batch;
  uint32_t channels;
  uint32_t spatial;
  uint32_t world_size;
  uint32_t flags;
};

const NormDtypePsos& get_norm_psos(DType dt) {
  static std::mutex mu;
  static NormDtypePsos cache[3];
  static std::atomic<bool> ready[3]{};
  const int slot = norm_float_dtype_slot(dt);
  if (ready[slot].load(std::memory_order_acquire)) {
    return cache[slot];
  }
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[slot].load(std::memory_order_relaxed)) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    auto& lib = MetalShaderLibrary::getBundledLibrary();
    NormDtypePsos s;
    if (lib.hasFunction("layer_norm_fwd_simd_" + dt_str)) {
      s.ln_simd = lib.getPipelineStateForFunc("layer_norm_fwd_simd_" + dt_str);
      mpsRegisterPsoAccessMask((__bridge void*)s.ln_simd, 0x38u, 0x07u);
    }
    s.ln_vec16 = lib.getPipelineStateForFunc("layer_norm_fwd_vec16_" + dt_str);
    s.ln_fast = lib.getPipelineStateForFunc("layer_norm_fwd_fast_" + dt_str);
    s.ln_looped = lib.getPipelineStateForFunc("layer_norm_fwd_looped_" + dt_str);
    s.ln_moments = lib.getPipelineStateForFunc("layer_norm_moments_" + dt_str);
    s.ln_bwd_in_vec16 =
        lib.getPipelineStateForFunc("layer_norm_bwd_input_vec16_" + dt_str);
    s.ln_bwd_in = lib.getPipelineStateForFunc("layer_norm_bwd_input_" + dt_str);
    s.ln_bwd_wb = lib.getPipelineStateForFunc("layer_norm_bwd_wb_" + dt_str);
    s.ln_bwd_wb_fin =
        lib.getPipelineStateForFunc("layer_norm_bwd_wb_finalize_" + dt_str);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_vec16, 0x38u, 0x07u);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_fast, 0x38u, 0x07u);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_looped, 0x38u, 0x07u);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_moments, 0x04u, 0x03u);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_bwd_in_vec16, 0x3Eu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_bwd_in, 0x3Eu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_bwd_wb, 0xF0u, 0x0Fu);
    mpsRegisterPsoAccessMask((__bridge void*)s.ln_bwd_wb_fin, 0x0Cu, 0x03u);
    s.bn_eval_vec4 =
        lib.getPipelineStateForFunc("batch_norm_eval_fused_vec4_" + dt_str);
    s.bn_eval = lib.getPipelineStateForFunc("batch_norm_eval_fused_" + dt_str);
    s.bn_stats_part =
        lib.getPipelineStateForFunc("batch_norm_stats_part_" + dt_str);
    s.bn_apply_vec4 =
        lib.getPipelineStateForFunc("batch_norm_apply_vec4_" + dt_str);
    s.bn_apply = lib.getPipelineStateForFunc("batch_norm_apply_" + dt_str);
    s.bn_upd_running =
        lib.getPipelineStateForFunc("batch_norm_update_running_" + dt_str);
    s.bn_bwd_fused_part =
        lib.getPipelineStateForFunc("batch_norm_bwd_fused_part_" + dt_str);
    s.bn_bwd_red_part =
        lib.getPipelineStateForFunc("batch_norm_bwd_reduce_part_" + dt_str);
    s.bn_bwd_in_vec4 =
        lib.getPipelineStateForFunc("batch_norm_bwd_input_vec4_" + dt_str);
    s.bn_bwd_in = lib.getPipelineStateForFunc("batch_norm_bwd_input_" + dt_str);
    s.gn_fwd = lib.getPipelineStateForFunc("group_norm_fwd_" + dt_str);
    s.gn_moments = lib.getPipelineStateForFunc("group_norm_moments_" + dt_str);
    s.gn_bwd_sums =
        lib.getPipelineStateForFunc("group_norm_bwd_channel_sums_" + dt_str);
    s.gn_bwd_in = lib.getPipelineStateForFunc("group_norm_bwd_input_" + dt_str);
    s.in_moments =
        lib.getPipelineStateForFunc("instance_norm_moments_" + dt_str);
    s.in_upd_running =
        lib.getPipelineStateForFunc("instance_norm_update_running_" + dt_str);
    s.bn_upd_running_unbiased = lib.getPipelineStateForFunc(
        "batch_norm_update_running_unbiased_" + dt_str);
    s.bn_bwd_elemt_count =
        lib.getPipelineStateForFunc("batch_norm_bwd_elemt_count_" + dt_str);
    auto round_max = [](id<MTLComputePipelineState> p) -> uint32_t {
      return std::max<uint32_t>(
          32u,
          (static_cast<uint32_t>([p maxTotalThreadsPerThreadgroup]) / 32u) * 32u);
    };
    if (s.ln_simd != nil) {
      s.max_tptg_ln_simd = round_max(s.ln_simd);
    }
    s.max_tptg_ln_vec16 = round_max(s.ln_vec16);
    s.max_tptg_ln_fast = round_max(s.ln_fast);
    s.max_tptg_ln_bwd_vec16 = round_max(s.ln_bwd_in_vec16);
    cache[slot] = s;
    ready[slot].store(true, std::memory_order_release);
  }
  return cache[slot];
}

const NormCommonPsos& get_norm_common_psos() {
  static std::mutex mu;
  static NormCommonPsos cache;
  static std::atomic<bool> ready{false};
  if (ready.load(std::memory_order_acquire)) {
    return cache;
  }
  std::lock_guard<std::mutex> lock(mu);
  if (!ready.load(std::memory_order_relaxed)) {
    auto& lib = MetalShaderLibrary::getBundledLibrary();
    cache.bn_stats_fin = lib.getPipelineStateForFunc("batch_norm_stats_finalize");
    cache.bn_var_to_invstd =
        lib.getPipelineStateForFunc("batch_norm_var_to_invstd");
    cache.bn_bwd_fused_fin =
        lib.getPipelineStateForFunc("batch_norm_bwd_fused_finalize");
    cache.bn_bwd_red_fin =
        lib.getPipelineStateForFunc("batch_norm_bwd_reduce_finalize");
    cache.bn_gather_stats =
        lib.getPipelineStateForFunc("batch_norm_gather_stats_f32");
    cache.gn_bwd_wb = lib.getPipelineStateForFunc("group_norm_bwd_wb");
    ready.store(true, std::memory_order_release);
  }
  return cache;
}

uint32_t choose_bn_splits(int64_t N, int64_t C, int64_t spatial) {
  if (N <= 1) {
    return 1u;
  }
  const int64_t total_per_c = N * spatial;
  if (total_per_c < 8192) {
    return 1u;
  }
  const int64_t target_tgs = std::max<int64_t>(
      512, static_cast<int64_t>(getDeviceCaps().coreCount) * 16);
  int64_t splits = (target_tgs + C - 1) / std::max<int64_t>(C, 1);
  const int64_t max_by_work = std::max<int64_t>(1, total_per_c / 4096);
  splits = std::min<int64_t>({splits, N, max_by_work, 32});
  if (splits <= 1) {
    return 1u;
  }
  const int64_t b_per = (N + splits - 1) / splits;
  const int64_t actual = (N + b_per - 1) / b_per;
  return static_cast<uint32_t>(std::clamp<int64_t>(actual, 1, 32));
}

uint32_t choose_bn_tptg(id<MTLComputePipelineState> pso, int64_t N,
                        int64_t spatial, uint32_t splits) {
  const uint64_t work = (spatial == 1)
      ? static_cast<uint64_t>((N + splits - 1) / splits)
      : (((spatial & 3) == 0) ? static_cast<uint64_t>(spatial >> 2)
                              : static_cast<uint64_t>(spatial));
  uint32_t max_tptg =
      static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
  max_tptg =
      std::min<uint32_t>(512u, std::max<uint32_t>(32u, (max_tptg / 32u) * 32u));
  const uint64_t rounded = 32ull * ((work + 31ull) / 32ull);
  return std::max<uint32_t>(
      32u, static_cast<uint32_t>(std::min<uint64_t>(rounded, max_tptg)));
}

bool is_vec4_aligned(const Tensor& t) {
  const uintptr_t align = (t.dtype() == DType::Float32) ? 16u : 8u;
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) % align) == 0u;
}

DType normalization_stats_dtype(DType input_dtype) {
  return (input_dtype == DType::Float16 || input_dtype == DType::BFloat16)
      ? DType::Float32
      : input_dtype;
}

bool can_use_ln_vec16(DType dt, int64_t N, uint32_t max_tptg,
                      bool aligned16, bool aligned8) {
  if (N < 32 || N > 8192) {
    return false;
  }
  const uint32_t cap = std::min<uint32_t>(512u, max_tptg);
  if (dt == DType::Float32) {
    return aligned16 && ((N & 3) == 0) &&
           (static_cast<uint64_t>(N >> 2) <= static_cast<uint64_t>(cap) * 4ull);
  }
  if (N <= 512) {
    return aligned8 && ((N & 3) == 0);
  }
  return aligned16 && ((N & 7) == 0) &&
         (static_cast<uint64_t>(N >> 3) <= static_cast<uint64_t>(cap) * 2ull);
}

uint32_t choose_ln_vec16_tptg(DType dt, int64_t N, uint32_t max_tptg) {
  if (N <= 512) {
    return 32u;
  }
  const uint64_t num_vec =
      (dt == DType::Float32) ? static_cast<uint64_t>(N >> 2)
                             : static_cast<uint64_t>(N >> 3);
  const uint64_t rounded = 32ull * ((num_vec + 31ull) / 32ull);
  return static_cast<uint32_t>(
      std::clamp<uint64_t>(rounded, 32ull, std::min<uint32_t>(512u, max_tptg)));
}

bool sizes_equal_vec(IntArrayRef a, const std::vector<int64_t>& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < b.size(); ++i) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

// Rounds threadgroup size to a multiple of 32 within pipeline limits.
uint32_t choose_tptg(id<MTLComputePipelineState> pso, uint64_t work_items,
                     uint32_t reads_per_thread = 1) {
  const uint64_t blocks =
      (work_items + static_cast<uint64_t>(reads_per_thread) - 1) /
      static_cast<uint64_t>(reads_per_thread);
  uint32_t max_tptg =
      static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
  max_tptg = std::max<uint32_t>(32u, (max_tptg / 32u) * 32u);
  const uint64_t rounded = 32ull * ((blocks + 31ull) / 32ull);
  uint32_t tptg = static_cast<uint32_t>(
      std::min<uint64_t>(rounded, static_cast<uint64_t>(max_tptg)));
  return std::max<uint32_t>(tptg, 32u);
}

// Binds a contiguous tensor in-place (preserving storage_offset without copying).
void bind_inplace_buffer(id<MTLComputeCommandEncoder> encoder, const Tensor& t,
                         unsigned idx) {
  if (!t.is_contiguous()) {
    TP_THROW(RuntimeError,
             "MPS in-place buffer binding requires a contiguous tensor");
  }
  const size_t byte_offset =
      static_cast<size_t>(t.storage_offset()) * t.itemsize();
  const auto* data_bytes = static_cast<const uint8_t*>(t.data_ptr());
  const void* base_ptr = (data_bytes != nullptr)
      ? static_cast<const void*>(data_bytes - byte_offset)
      : nullptr;
  void* raw_buf = getMTLBufferFromPointer(base_ptr);
  if (!raw_buf && byte_offset == 0) {
    raw_buf = getMTLBufferFromPointer(t.data_ptr());
  }
  if (!raw_buf) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  [encoder setBuffer:(__bridge id<MTLBuffer>)raw_buf
              offset:static_cast<NSUInteger>(byte_offset)
             atIndex:idx];
}

// Converts an optional 1D parameter tensor to contiguous FP32 on MPS.
Tensor prepare_f32_param(const std::optional<Tensor>& opt, int64_t expected_len,
                         const char* op_name, const char* param_name) {
  if (!opt.has_value() || !opt->defined()) {
    return Tensor();
  }
  if (!opt->device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": ", param_name, " must be on MPS");
  }
  if (opt->numel() != expected_len) {
    TP_THROW(RuntimeError, op_name, ": ", param_name, " must have ",
             expected_len, " elements, got ", opt->numel());
  }
  Tensor t = (opt->dtype() == DType::Float32) ? *opt : opt->to(DType::Float32);
  return materializeForGraph(t);
}

// Launches layer_norm_moments_<T> to compute FP32 per-row mean & rstd.
void launch_layer_norm_moments(const Tensor& input_c, Tensor& mean,
                               Tensor& rstd, int64_t M, int64_t N, double eps) {
  id<MTLComputePipelineState> pso = get_norm_psos(input_c.dtype()).ln_moments;
  const uint32_t tptg = choose_tptg(pso, static_cast<uint64_t>(N), 4);
  LayerNormParams params{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                         static_cast<float>(eps), 0u};
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, mean, rstd, input_c, params);
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
}

// Shared native Metal implementation for LayerNorm backward given saved or
// recomputed FP32 per-row mean & rstd.
std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_with_stats(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const Tensor& mean_f32,
    const Tensor& rstd_f32, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, bool need_dx, bool need_dw,
    bool need_db, int64_t M, int64_t N) {
  const DType in_dtype = input.dtype();
  const bool has_weight = weight_opt.has_value() && weight_opt->defined();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const DType weight_dt = has_weight ? weight_opt->dtype() : in_dtype;
  const DType bias_dt = has_bias ? bias_opt->dtype() : in_dtype;

  Tensor grad_out_c = materializeForGraph(grad_output);
  Tensor input_c = materializeForGraph(input);
  Tensor mean_c = materializeForGraph(mean_f32);
  Tensor rstd_c = materializeForGraph(rstd_f32);

  Tensor weight_c;
  if (has_weight) {
    if (!weight_opt->device().is_mps()) {
      TP_THROW(RuntimeError, "layer_norm_backward: weight must be on MPS");
    }
    Tensor w = (weight_opt->dtype() == in_dtype) ? *weight_opt
                                                 : weight_opt->to(in_dtype);
    weight_c = materializeForGraph(w);
  }

  Tensor grad_input;
  if (need_dx) {
    grad_input = Tensor::empty(
        static_cast<std::vector<int64_t>>(input_c.shape()), in_dtype,
        input_c.device());
  }
  Tensor grad_weight;
  Tensor grad_bias;

  if (M == 0 || N == 0) {
    if (need_dw) {
      grad_weight = Tensor::zeros(
          static_cast<std::vector<int64_t>>(weight_opt->shape()), weight_dt,
          weight_opt->device());
    }
    if (need_db) {
      grad_bias = Tensor::zeros(
          static_cast<std::vector<int64_t>>(bias_opt->shape()), bias_dt,
          bias_opt->device());
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
  }

  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  MPSStream* mpsStream = getCurrentMPSStream();

  if (need_dx) {
    const Tensor& w_arg = has_weight ? weight_c : input_c;
    const bool aligned8 =
        (reinterpret_cast<uintptr_t>(grad_input.data_ptr()) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(grad_out_c.data_ptr()) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(input_c.data_ptr()) % 8 == 0) &&
        (!has_weight ||
         reinterpret_cast<uintptr_t>(w_arg.data_ptr()) % 8 == 0);
    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(grad_input.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(grad_out_c.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(input_c.data_ptr()) % 16 == 0) &&
        (!has_weight ||
         reinterpret_cast<uintptr_t>(w_arg.data_ptr()) % 16 == 0);
    const bool use_vec16 = can_use_ln_vec16(
        in_dtype, N, psos.max_tptg_ln_bwd_vec16, aligned16, aligned8);

    id<MTLComputePipelineState> pso = nil;
    uint32_t tptg = 32u;
    NSUInteger grid_x = static_cast<NSUInteger>(M);
    uint32_t ln_flags = has_weight ? 1u : 0u;
    if (use_vec16) {
      pso = psos.ln_bwd_in_vec16;
      if (N <= 512 && in_dtype != DType::Float32) {
        const uint32_t max_rows =
            std::max<uint32_t>(1u, std::min<uint32_t>(4u, psos.max_tptg_ln_bwd_vec16 / 32u));
        const uint32_t rows_per_tg =
            static_cast<uint32_t>(std::min<int64_t>(max_rows, M));
        tptg = rows_per_tg * 32u;
        grid_x = static_cast<NSUInteger>((M + rows_per_tg - 1) / rows_per_tg);
        ln_flags |= 8u;
      } else if (N <= 512) {
        const uint32_t want = (N <= 128) ? 64u : 128u;
        tptg = std::min<uint32_t>(want, psos.max_tptg_ln_bwd_vec16);
      } else {
        tptg = choose_ln_vec16_tptg(in_dtype, N, psos.max_tptg_ln_bwd_vec16);
      }
    } else {
      pso = psos.ln_bwd_in;
      tptg = choose_tptg(pso, static_cast<uint64_t>(N), 4);
    }
    LayerNormParams params{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                           0.0f, ln_flags};
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso];
        mtl_setArgs(encoder, grad_input, grad_out_c, input_c, mean_c, rstd_c,
                    w_arg, params);
        [encoder
            dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
      }
    });
  }

  if (need_dw || need_db) {
    if (need_dw) {
      grad_weight = Tensor::empty(normalized_shape, in_dtype, input_c.device());
    }
    if (need_db) {
      grad_bias = Tensor::empty(normalized_shape, in_dtype, input_c.device());
    }
    const Tensor& dw_arg = need_dw ? grad_weight : grad_bias;
    const Tensor& db_arg = need_db ? grad_bias : grad_weight;

    const uint32_t grid_x =
        static_cast<uint32_t>((static_cast<uint64_t>(N) + 31ull) / 32ull);
    uint32_t gy = 1u;
    if (M >= 512) {
      gy = static_cast<uint32_t>(
          std::min<int64_t>(64, std::max<int64_t>(1, (M + 255) / 256)));
    }

    const uint32_t base_flags = (need_dw ? 1u : 0u) | (need_db ? 2u : 0u);
    id<MTLComputePipelineState> pso_wb = psos.ln_bwd_wb;

    if (gy == 1u) {
      LayerNormBwdColParams cparams{static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N), 1u, base_flags};
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_wb];
          mtl_setArgs(encoder, dw_arg, db_arg, dw_arg, db_arg, grad_out_c,
                      input_c, mean_c, rstd_c, cparams);
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
      });
    } else {
      Tensor part_dw =
          Tensor::empty({static_cast<int64_t>(gy), N}, DType::Float32,
                        input_c.device());
      Tensor part_db = need_db
          ? Tensor::empty({static_cast<int64_t>(gy), N}, DType::Float32,
                          input_c.device())
          : part_dw;
      LayerNormBwdColParams cparams{static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N), gy,
                                    base_flags | 4u};
      id<MTLComputePipelineState> pso_fin = psos.ln_bwd_wb_fin;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_wb];
          mtl_setArgs(encoder, dw_arg, db_arg, part_dw, part_db, grad_out_c,
                      input_c, mean_c, rstd_c, cparams);
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, gy, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

          [encoder setComputePipelineState:pso_fin];
          mtl_setArgs(encoder, dw_arg, db_arg, part_dw, part_db, cparams);
          [encoder dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
      });
    }

    if (need_dw && weight_dt != in_dtype) {
      grad_weight = grad_weight.to(weight_dt);
    }
    if (need_db && bias_dt != in_dtype) {
      grad_bias = grad_bias.to(bias_dt);
    }
  }

  return std::make_tuple(grad_input, grad_weight, grad_bias);
}

// ---------------------------------------------------------------------------
// Shared BatchNorm forward implementation (returns {out, save_mean, save_invstd})
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> batch_norm_mps_impl(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, bool training,
    double momentum, double eps) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "batch_norm(): input must be on the MPS device");
  }
  if (input.dim() < 2 || input.dim() > 5) {
    TP_THROW(RuntimeError, "batch_norm: Input must be between 2D and 5D");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "batch_norm MPS supports Float32, Float16, and BFloat16 only");
  }

  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const bool has_running_mean =
      running_mean_opt.has_value() && running_mean_opt->defined();
  const bool has_running_var =
      running_var_opt.has_value() && running_var_opt->defined();
  if (has_running_mean != has_running_var) {
    TP_THROW(RuntimeError,
             "batch_norm: running_mean and running_var must either both be "
             "defined or both be absent");
  }
  if (!training && !(has_running_mean && has_running_var)) {
    TP_THROW(RuntimeError,
             "batch_norm: running_mean and running_var must be defined in "
             "evaluation mode");
  }
  if (has_running_mean) {
    if (!running_mean_opt->device().is_mps() ||
        !running_var_opt->device().is_mps()) {
      TP_THROW(RuntimeError,
               "batch_norm: running_mean and running_var must be on MPS");
    }
    if (running_mean_opt->numel() != C || running_var_opt->numel() != C) {
      TP_THROW(RuntimeError,
               "batch_norm: running_mean and running_var must have C elements");
    }
  }

  const DType stats_dt = normalization_stats_dtype(in_dtype);
  Tensor output = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()), in_dtype,
      input.device());
  Tensor save_mean = training ? Tensor::empty({C}, stats_dt, input.device())
                              : Tensor::empty({0}, stats_dt, input.device());
  Tensor save_invstd = training ? Tensor::empty({C}, stats_dt, input.device())
                                : Tensor::empty({0}, stats_dt, input.device());

  if (output.numel() == 0) {
    if (training && C > 0) {
      save_mean.fill_(0.0);
      save_invstd.fill_(1.0 / std::sqrt(eps));
    }
    return std::make_tuple(output, save_mean, save_invstd);
  }

  const int64_t spatial = input.numel() / (N * C);
  Tensor input_c = materializeForGraph(input);
  const bool has_weight = weight_opt.has_value() && weight_opt->defined();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  Tensor weight_f32 = prepare_f32_param(weight_opt, C, "batch_norm", "weight");
  Tensor bias_f32 = prepare_f32_param(bias_opt, C, "batch_norm", "bias");

  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  const NormCommonPsos& common_psos = get_norm_common_psos();
  const bool use_vec4 =
      ((spatial & 3) == 0) && is_vec4_aligned(output) && is_vec4_aligned(input_c);
  MPSStream* mpsStream = getCurrentMPSStream();

  if (!training) {
    Tensor rm_f32 =
        prepare_f32_param(running_mean_opt, C, "batch_norm", "running_mean");
    Tensor rv_f32 =
        prepare_f32_param(running_var_opt, C, "batch_norm", "running_var");
    const Tensor& w_arg = has_weight ? weight_f32 : rm_f32;
    const Tensor& b_arg = has_bias ? bias_f32 : rm_f32;

    BatchNormParams params{
        static_cast<uint32_t>(N),
        static_cast<uint32_t>(C),
        static_cast<uint32_t>(spatial),
        (has_weight ? 1u : 0u) | (has_bias ? 2u : 0u),
        static_cast<float>(eps),
        static_cast<float>(momentum)};
    id<MTLComputePipelineState> pso = use_vec4 ? psos.bn_eval_vec4 : psos.bn_eval;
    const NSUInteger gx =
        static_cast<NSUInteger>(use_vec4 ? (spatial >> 2) : spatial);
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso];
        mtl_setArgs(encoder, output, input_c, rm_f32, rv_f32, w_arg, b_arg,
                    params);
        mtl_dispatch3DJob(encoder, pso, gx, static_cast<NSUInteger>(C),
                          static_cast<NSUInteger>(N));
      }
    });
    return std::make_tuple(output, save_mean, save_invstd);
  }

  // Training mode: single-pass Chan-Welford stats with split-N parallelism
  // (zero 64-bit divisions, float4 coalesced loads), then vectorized apply.
  const bool update_running = has_running_mean;
  const bool rm_is_direct_f32 =
      update_running && running_mean_opt->dtype() == DType::Float32 &&
      running_var_opt->dtype() == DType::Float32 &&
      running_mean_opt->is_contiguous() && running_var_opt->is_contiguous();
  const bool need_save_var = update_running && !rm_is_direct_f32;

  Tensor save_var =
      need_save_var ? Tensor::empty({C}, DType::Float32, input.device())
                    : save_mean;

  const uint32_t splits = choose_bn_splits(N, C, spatial);
  Tensor part_buf = (splits > 1u)
      ? Tensor::empty({C * static_cast<int64_t>(splits) * 3}, DType::Float32,
                      input.device())
      : save_mean;

  uint32_t stats_flags = 4u | ((splits & 0xFFu) << 8u);  // training + splits
  if (rm_is_direct_f32) {
    stats_flags |= 8u;
  }
  if (need_save_var) {
    stats_flags |= 16u;
  }
  BatchNormParams params{static_cast<uint32_t>(N),
                         static_cast<uint32_t>(C),
                         static_cast<uint32_t>(spatial),
                         stats_flags | (has_weight ? 1u : 0u) |
                             (has_bias ? 2u : 0u),
                         static_cast<float>(eps),
                         static_cast<float>(momentum)};

  id<MTLComputePipelineState> pso_stats = psos.bn_stats_part;
  id<MTLComputePipelineState> pso_fin = common_psos.bn_stats_fin;
  id<MTLComputePipelineState> pso_apply =
      use_vec4 ? psos.bn_apply_vec4 : psos.bn_apply;
  const uint32_t stats_tptg = choose_bn_tptg(pso_stats, N, spatial, splits);
  const NSUInteger apply_gx =
      static_cast<NSUInteger>(use_vec4 ? (spatial >> 2) : spatial);

  const Tensor& w_arg = has_weight ? weight_f32 : save_mean;
  const Tensor& b_arg = has_bias ? bias_f32 : save_mean;

  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso_stats];
      set_shader_arg(encoder, save_mean, 0);
      set_shader_arg(encoder, save_invstd, 1);
      if (rm_is_direct_f32) {
        bind_inplace_buffer(encoder, *running_mean_opt, 2);
        bind_inplace_buffer(encoder, *running_var_opt, 3);
      } else {
        set_shader_arg(encoder, save_mean, 2);
        set_shader_arg(encoder, save_invstd, 3);
      }
      set_shader_arg(encoder, save_var, 4);
      set_shader_arg(encoder, part_buf, 5);
      set_shader_arg(encoder, input_c, 6);
      set_shader_arg(encoder, params, 7);
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C),
                                                static_cast<NSUInteger>(splits),
                                                1)
              threadsPerThreadgroup:MTLSizeMake(stats_tptg, 1, 1)];

      if (splits > 1u) {
        [encoder setComputePipelineState:pso_fin];
        set_shader_arg(encoder, save_mean, 0);
        set_shader_arg(encoder, save_invstd, 1);
        if (rm_is_direct_f32) {
          bind_inplace_buffer(encoder, *running_mean_opt, 2);
          bind_inplace_buffer(encoder, *running_var_opt, 3);
        } else {
          set_shader_arg(encoder, save_mean, 2);
          set_shader_arg(encoder, save_invstd, 3);
        }
        set_shader_arg(encoder, save_var, 4);
        set_shader_arg(encoder, part_buf, 5);
        set_shader_arg(encoder, params, 6);
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }

      [encoder setComputePipelineState:pso_apply];
      mtl_setArgs(encoder, output, input_c, save_mean, save_invstd, w_arg,
                  b_arg, params);
      mtl_dispatch3DJob(encoder, pso_apply, apply_gx,
                        static_cast<NSUInteger>(C),
                        static_cast<NSUInteger>(N));
    }
  });

  if (need_save_var) {
    Tensor rm_target = *running_mean_opt;
    Tensor rv_target = *running_var_opt;
    const DType rm_dt = rm_target.dtype();
    const DType rv_dt = rv_target.dtype();
    if (!is_metal_norm_float(rm_dt) || !is_metal_norm_float(rv_dt)) {
      TP_THROW(NotImplementedError,
               "batch_norm: running_mean and running_var must be Float32, "
               "Float16, or BFloat16 on MPS");
    }
    if (rm_dt == rv_dt && rm_target.is_contiguous() &&
        rv_target.is_contiguous()) {
      id<MTLComputePipelineState> pso_upd = get_norm_psos(rm_dt).bn_upd_running;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_upd];
          bind_inplace_buffer(encoder, rm_target, 0);
          bind_inplace_buffer(encoder, rv_target, 1);
          set_shader_arg(encoder, save_mean, 2);
          set_shader_arg(encoder, save_var, 3);
          set_shader_arg(encoder, params, 4);
          mtl_dispatch1DJob(encoder, pso_upd, static_cast<NSUInteger>(C));
        }
      });
    } else {
      // Non-contiguous or mismatched-dtype running stats fallback on GPU.
      Tensor rm_f32 =
          prepare_f32_param(running_mean_opt, C, "batch_norm", "running_mean");
      Tensor rv_f32 =
          prepare_f32_param(running_var_opt, C, "batch_norm", "running_var");
      id<MTLComputePipelineState> pso_upd =
          get_norm_psos(DType::Float32).bn_upd_running;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_upd];
          mtl_setArgs(encoder, rm_f32, rv_f32, save_mean, save_var, params);
          mtl_dispatch1DJob(encoder, pso_upd, static_cast<NSUInteger>(C));
        }
      });
      rm_target.copy_(rm_dt == DType::Float32 ? rm_f32 : rm_f32.to(rm_dt));
      rv_target.copy_(rv_dt == DType::Float32 ? rv_f32 : rv_f32.to(rv_dt));
    }
  }

  return std::make_tuple(output, save_mean, save_invstd);
}

// Shared BatchNorm backward implementation on GPU.
std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_mps_impl(
    const Tensor& grad_output, const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    const std::optional<Tensor>& save_mean_opt,
    const std::optional<Tensor>& save_invstd_opt, bool training, double eps,
    const std::vector<bool>* output_mask) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "batch_norm_backward: input and grad_output must be on MPS");
  }
  if (input.dim() < 2 || input.dim() > 5) {
    TP_THROW(RuntimeError,
             "batch_norm_backward: Input must be between 2D and 5D");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "batch_norm_backward MPS supports Float32, Float16, and BFloat16 "
             "only");
  }

  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const bool has_w = weight_opt.has_value() && weight_opt->defined();
  const bool want_input = output_mask == nullptr || output_mask->empty() ||
      (output_mask->size() > 0 && (*output_mask)[0]);
  const bool want_weight = has_w &&
      (output_mask == nullptr || output_mask->size() <= 1 || (*output_mask)[1]);
  const bool want_bias = output_mask == nullptr
      ? has_w
      : (output_mask->size() > 2 && (*output_mask)[2]);

  const DType gx_dt = grad_output.dtype();
  const DType param_dt =
      has_w ? weight_opt->dtype() : normalization_stats_dtype(in_dtype);

  Tensor grad_input;
  Tensor grad_weight;
  Tensor grad_bias;

  if (input.numel() == 0) {
    if (want_input) {
      grad_input = Tensor::empty(
          static_cast<std::vector<int64_t>>(input.shape()), gx_dt,
          input.device());
    }
    if (want_weight) {
      grad_weight = Tensor::zeros({C}, weight_opt->dtype(), input.device());
    }
    if (want_bias) {
      grad_bias = Tensor::zeros({C}, param_dt, input.device());
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
  }

  const bool need_reduce = (want_input && training) || want_weight || want_bias;
  if (!want_input && !need_reduce) {
    return std::make_tuple(grad_input, grad_weight, grad_bias);
  }

  const int64_t spatial = input.numel() / (N * C);
  Tensor input_c = materializeForGraph(input);
  Tensor grad_out_cast =
      (grad_output.dtype() == in_dtype) ? grad_output : grad_output.to(in_dtype);
  Tensor grad_out_c = materializeForGraph(grad_out_cast);
  Tensor weight_f32 =
      prepare_f32_param(weight_opt, C, "batch_norm_backward", "weight");

  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  const NormCommonPsos& common_psos = get_norm_common_psos();
  MPSStream* mpsStream = getCurrentMPSStream();

  const bool have_saved = save_mean_opt.has_value() &&
      save_mean_opt->defined() && save_mean_opt->numel() == C &&
      save_invstd_opt.has_value() && save_invstd_opt->defined() &&
      save_invstd_opt->numel() == C;
  const bool use_fused_stats_reduce = training && !have_saved && need_reduce;
  const uint32_t splits = need_reduce ? choose_bn_splits(N, C, spatial) : 1u;

  BatchNormParams params{static_cast<uint32_t>(N),
                         static_cast<uint32_t>(C),
                         static_cast<uint32_t>(spatial),
                         (has_w ? 1u : 0u) | (training ? 4u : 0u) |
                             ((splits & 0xFFu) << 8u),
                         static_cast<float>(eps),
                         0.0f};

  // Pre-allocate all device buffers BEFORE entering run_serialized so all
  // backward stages coalesce into one compute command encoder + mutex turn.
  Tensor mean_f32;
  Tensor invstd_f32;
  Tensor rv_f32;
  bool need_var_to_invstd = false;
  if (have_saved) {
    mean_f32 = prepare_f32_param(save_mean_opt, C, "batch_norm_backward",
                                 "save_mean");
    invstd_f32 = prepare_f32_param(save_invstd_opt, C, "batch_norm_backward",
                                   "save_invstd");
  } else if (training) {
    mean_f32 = Tensor::empty({C}, DType::Float32, input.device());
    invstd_f32 = Tensor::empty({C}, DType::Float32, input.device());
  } else {
    if (running_mean_opt.has_value() && running_mean_opt->defined()) {
      mean_f32 = prepare_f32_param(running_mean_opt, C, "batch_norm_backward",
                                   "running_mean");
    } else {
      mean_f32 = Tensor::zeros({C}, DType::Float32, input.device());
    }
    rv_f32 = (running_var_opt.has_value() && running_var_opt->defined())
        ? prepare_f32_param(running_var_opt, C, "batch_norm_backward",
                            "running_var")
        : Tensor::zeros({C}, DType::Float32, input.device());
    invstd_f32 = Tensor::empty({C}, DType::Float32, input.device());
    need_var_to_invstd = true;
  }

  Tensor sum_dy = Tensor::empty({C}, DType::Float32, input.device());
  Tensor sum_dy_xmu = Tensor::empty({C}, DType::Float32, input.device());
  Tensor gw_f32 = Tensor::empty({C}, DType::Float32, input.device());
  Tensor gb_f32 = Tensor::empty({C}, DType::Float32, input.device());
  Tensor part_buf = (need_reduce && splits > 1u)
      ? Tensor::empty(
            {C * static_cast<int64_t>(splits) * (use_fused_stats_reduce ? 5 : 2)},
            DType::Float32, input.device())
      : sum_dy;

  if (want_input) {
    grad_input = Tensor::empty(
        static_cast<std::vector<int64_t>>(input_c.shape()), in_dtype,
        input_c.device());
  }

  const bool use_vec4 = want_input && ((spatial & 3) == 0) &&
                        is_vec4_aligned(grad_input) &&
                        is_vec4_aligned(grad_out_c) &&
                        is_vec4_aligned(input_c);
  const Tensor& w_arg = has_w ? weight_f32 : mean_f32;
  const uint32_t red_tptg = need_reduce
      ? choose_bn_tptg(
            use_fused_stats_reduce ? psos.bn_bwd_fused_part : psos.bn_bwd_red_part,
            N, spatial, splits)
      : 32u;
  const NSUInteger dx_gx =
      static_cast<NSUInteger>(use_vec4 ? (spatial >> 2) : spatial);

  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();

      if (need_var_to_invstd) {
        [encoder setComputePipelineState:common_psos.bn_var_to_invstd];
        mtl_setArgs(encoder, invstd_f32, rv_f32, params);
        mtl_dispatch1DJob(encoder, common_psos.bn_var_to_invstd,
                          static_cast<NSUInteger>(C));
      }

      if (use_fused_stats_reduce) {
        [encoder setComputePipelineState:psos.bn_bwd_fused_part];
        mtl_setArgs(encoder, mean_f32, invstd_f32, sum_dy, sum_dy_xmu, gw_f32,
                    gb_f32, part_buf, grad_out_c, input_c, params);
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C),
                                                  static_cast<NSUInteger>(splits),
                                                  1)
                threadsPerThreadgroup:MTLSizeMake(red_tptg, 1, 1)];
        if (splits > 1u) {
          [encoder setComputePipelineState:common_psos.bn_bwd_fused_fin];
          mtl_setArgs(encoder, mean_f32, invstd_f32, sum_dy, sum_dy_xmu, gw_f32,
                      gb_f32, part_buf, params);
          [encoder
              dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      } else if (need_reduce) {
        [encoder setComputePipelineState:psos.bn_bwd_red_part];
        mtl_setArgs(encoder, sum_dy, sum_dy_xmu, gw_f32, gb_f32, part_buf,
                    grad_out_c, input_c, mean_f32, invstd_f32, params);
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C),
                                                  static_cast<NSUInteger>(splits),
                                                  1)
                threadsPerThreadgroup:MTLSizeMake(red_tptg, 1, 1)];
        if (splits > 1u) {
          [encoder setComputePipelineState:common_psos.bn_bwd_red_fin];
          mtl_setArgs(encoder, sum_dy, sum_dy_xmu, gw_f32, gb_f32, part_buf,
                      invstd_f32, params);
          [encoder
              dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }

      if (want_input) {
        id<MTLComputePipelineState> pso_dx =
            use_vec4 ? psos.bn_bwd_in_vec4 : psos.bn_bwd_in;
        [encoder setComputePipelineState:pso_dx];
        mtl_setArgs(encoder, grad_input, grad_out_c, input_c, mean_f32,
                    invstd_f32, w_arg, sum_dy, sum_dy_xmu, params);
        mtl_dispatch3DJob(encoder, pso_dx, dx_gx, static_cast<NSUInteger>(C),
                          static_cast<NSUInteger>(N));
      }
    }
  });

  if (want_input && gx_dt != in_dtype) {
    grad_input = grad_input.to(gx_dt);
  }

  if (want_weight) {
    grad_weight = (weight_opt->dtype() == DType::Float32)
        ? gw_f32
        : gw_f32.to(weight_opt->dtype());
  }
  if (want_bias) {
    grad_bias = (param_dt == DType::Float32) ? gb_f32 : gb_f32.to(param_dt);
  }

  return std::make_tuple(grad_input, grad_weight, grad_bias);
}

// ---------------------------------------------------------------------------
// Shared GroupNorm forward & backward implementations
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> group_norm_mps_impl(
    const Tensor& input, int64_t num_groups,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, double eps, bool return_stats) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "group_norm(): input must be on the MPS device");
  }
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, "group_norm(): expected at least 2D input");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "group_norm MPS supports Float32, Float16, and BFloat16 only");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  if (C <= 0 || num_groups <= 0 || C % num_groups != 0) {
    TP_THROW(RuntimeError, "group_norm(): num_groups must divide channels");
  }
  const int64_t G = num_groups;
  const int64_t channels_per_group = C / G;
  int64_t spatial = 1;
  for (int64_t d = 2; d < input.dim(); ++d) {
    spatial *= input.size(d);
  }

  const DType stats_dt = normalization_stats_dtype(in_dtype);
  Tensor output = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()), in_dtype,
      input.device());
  Tensor mean = return_stats ? Tensor::empty({N, G}, stats_dt, input.device())
                             : Tensor();
  Tensor rstd = return_stats ? Tensor::empty({N, G}, stats_dt, input.device())
                             : Tensor();

  if (output.numel() == 0) {
    return std::make_tuple(output, mean, rstd);
  }

  const int64_t elements_per_group = channels_per_group * spatial;
  const int64_t group_count = N * G;
  const bool has_weight = weight_opt.has_value() && weight_opt->defined();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();

  Tensor input_c = materializeForGraph(input);
  Tensor weight_f32 = prepare_f32_param(weight_opt, C, "group_norm", "weight");
  Tensor bias_f32 = prepare_f32_param(bias_opt, C, "group_norm", "bias");

  // Dummy FP32 buffers for disabled optional slots (never read/written).
  Tensor dummy_stat = return_stats
      ? mean
      : Tensor::empty({1}, DType::Float32, input.device());
  const Tensor& mean_arg = return_stats ? mean : dummy_stat;
  const Tensor& rstd_arg = return_stats ? rstd : dummy_stat;
  const Tensor& w_arg = has_weight ? weight_f32 : dummy_stat;
  const Tensor& b_arg = has_bias ? bias_f32 : dummy_stat;

  GroupNormParams params{
      static_cast<uint32_t>(spatial),
      static_cast<uint32_t>(channels_per_group),
      static_cast<uint32_t>(elements_per_group),
      static_cast<uint32_t>(G),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      (has_weight ? 1u : 0u) | (has_bias ? 2u : 0u) |
          (return_stats ? 4u : 0u),
      static_cast<float>(eps)};

  id<MTLComputePipelineState> pso = get_norm_psos(in_dtype).gn_fwd;
  const uint32_t tptg =
      choose_tptg(pso, static_cast<uint64_t>(elements_per_group), 4);

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, mean_arg, rstd_arg, input_c, w_arg, b_arg,
                  params);
      [encoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(group_count),
                                           1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });

  return std::make_tuple(output, mean, rstd);
}

std::tuple<Tensor, Tensor, Tensor> group_norm_backward_mps_impl(
    const Tensor& grad_output, const Tensor& input, int64_t num_groups,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, double eps, const Tensor* mean_saved,
    const Tensor* rstd_saved, const std::vector<bool>* output_mask) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "group_norm_backward: input and grad_output must be on MPS");
  }
  if (input.dim() < 2 || input.size(1) <= 0 || num_groups <= 0 ||
      input.size(1) % num_groups != 0) {
    TP_THROW(RuntimeError,
             "group_norm_backward: invalid group dimensions");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype) ||
      !is_metal_norm_float(grad_output.dtype())) {
    TP_THROW(NotImplementedError,
             "group_norm_backward MPS supports Float32, Float16, and BFloat16 "
             "only");
  }
  if (grad_output.dim() != input.dim()) {
    TP_THROW(RuntimeError,
             "group_norm_backward: gradient shape does not match input");
  }
  for (int64_t d = 0; d < input.dim(); ++d) {
    if (grad_output.size(d) != input.size(d)) {
      TP_THROW(RuntimeError,
               "group_norm_backward: gradient shape does not match input");
    }
  }

  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t G = num_groups;
  const int64_t cpg = C / G;
  int64_t spatial = 1;
  for (int64_t d = 2; d < input.dim(); ++d) {
    spatial *= input.size(d);
  }
  if (spatial <= 0) {
    TP_THROW(RuntimeError,
             "group_norm_backward: requires non-empty spatial dimensions");
  }
  const int64_t inner = cpg * spatial;

  const bool has_weight = weight_opt.has_value() && weight_opt->defined();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool need_dx = !output_mask ||
      (!output_mask->empty() && (*output_mask)[0]);
  const bool need_dw = output_mask
      ? (output_mask->size() > 1 && (*output_mask)[1])
      : has_weight;
  const bool need_db = output_mask
      ? (output_mask->size() > 2 && (*output_mask)[2])
      : has_bias;

  const DType weight_dt = has_weight ? weight_opt->dtype() : in_dtype;
  const DType bias_dt = has_bias ? bias_opt->dtype() : weight_dt;

  Tensor grad_input;
  Tensor grad_weight;
  Tensor grad_bias;

  if (N == 0) {
    if (need_dx) {
      grad_input = Tensor::empty(
          static_cast<std::vector<int64_t>>(input.shape()), in_dtype,
          input.device());
    }
    if (need_dw) {
      grad_weight = Tensor::zeros({C}, weight_dt, input.device());
    }
    if (need_db) {
      grad_bias = Tensor::zeros({C}, bias_dt, input.device());
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
  }

  Tensor input_c = materializeForGraph(input);
  Tensor dy_cast =
      (grad_output.dtype() == in_dtype) ? grad_output : grad_output.to(in_dtype);
  Tensor grad_out_c = materializeForGraph(dy_cast);
  Tensor weight_f32 =
      prepare_f32_param(weight_opt, C, "group_norm_backward", "weight");

  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  const NormCommonPsos& common_psos = get_norm_common_psos();
  MPSStream* mpsStream = getCurrentMPSStream();

  GroupNormParams params{static_cast<uint32_t>(spatial),
                         static_cast<uint32_t>(cpg),
                         static_cast<uint32_t>(inner),
                         static_cast<uint32_t>(G),
                         static_cast<uint32_t>(N),
                         static_cast<uint32_t>(C),
                         (has_weight ? 1u : 0u) | (need_dw ? 4u : 0u) |
                             (need_db ? 8u : 0u),
                         static_cast<float>(eps)};

  Tensor mean_f32;
  Tensor rstd_f32;
  const bool has_mean_saved = mean_saved != nullptr && mean_saved->defined();
  const bool has_rstd_saved = rstd_saved != nullptr && rstd_saved->defined();
  if (has_mean_saved != has_rstd_saved) {
    TP_THROW(RuntimeError,
             "group_norm_backward requires both saved statistics");
  }
  if (has_mean_saved) {
    mean_f32 = materializeForGraph(
        mean_saved->dtype() == DType::Float32
            ? *mean_saved
            : mean_saved->to(DType::Float32));
    rstd_f32 = materializeForGraph(
        rstd_saved->dtype() == DType::Float32
            ? *rstd_saved
            : rstd_saved->to(DType::Float32));
  } else {
    mean_f32 = Tensor::empty({N * G}, DType::Float32, input.device());
    rstd_f32 = Tensor::empty({N * G}, DType::Float32, input.device());
    id<MTLComputePipelineState> pso_mom = psos.gn_moments;
    const uint32_t mom_tptg =
        choose_tptg(pso_mom, static_cast<uint64_t>(inner), 4);
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso_mom];
        mtl_setArgs(encoder, mean_f32, rstd_f32, input_c, params);
        [encoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N * G), 1,
                                             1)
            threadsPerThreadgroup:MTLSizeMake(mom_tptg, 1, 1)];
      }
    });
  }

  if (!need_dx && !need_dw && !need_db) {
    return std::make_tuple(grad_input, grad_weight, grad_bias);
  }

  // Per-(n, c) internal sums: ds = sum(dy * x), db = sum(dy).
  Tensor ds = Tensor::empty({N * C}, DType::Float32, input.device());
  Tensor db = Tensor::empty({N * C}, DType::Float32, input.device());
  id<MTLComputePipelineState> pso_sums = psos.gn_bwd_sums;
  const uint32_t sums_tptg =
      choose_tptg(pso_sums, static_cast<uint64_t>(spatial), 4);
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso_sums];
      mtl_setArgs(encoder, ds, db, grad_out_c, input_c, params);
      [encoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N * C), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(sums_tptg, 1, 1)];
    }
  });

  if (need_dx) {
    grad_input = Tensor::empty(
        static_cast<std::vector<int64_t>>(input_c.shape()), in_dtype,
        input_c.device());
    id<MTLComputePipelineState> pso_dx = psos.gn_bwd_in;
    const uint32_t dx_tptg =
        choose_tptg(pso_dx, static_cast<uint64_t>(inner), 4);
    const Tensor& w_arg = has_weight ? weight_f32 : mean_f32;
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso_dx];
        mtl_setArgs(encoder, grad_input, grad_out_c, input_c, mean_f32,
                    rstd_f32, w_arg, ds, db, params);
        [encoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N * G), 1,
                                             1)
            threadsPerThreadgroup:MTLSizeMake(dx_tptg, 1, 1)];
      }
    });
  }

  if (need_dw || need_db) {
    Tensor dw_f32 = need_dw ? Tensor::empty({C}, DType::Float32, input.device())
                            : Tensor();
    Tensor db_f32 = need_db ? Tensor::empty({C}, DType::Float32, input.device())
                            : Tensor();
    const Tensor& dw_arg = need_dw ? dw_f32 : db_f32;
    const Tensor& db_arg = need_db ? db_f32 : dw_f32;

    id<MTLComputePipelineState> pso_wb = common_psos.gn_bwd_wb;
    const uint32_t wb_tptg = choose_tptg(pso_wb, static_cast<uint64_t>(N), 1);
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso_wb];
        mtl_setArgs(encoder, dw_arg, db_arg, mean_f32, rstd_f32, ds, db,
                    params);
        [encoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(wb_tptg, 1, 1)];
      }
    });

    if (need_dw) {
      grad_weight =
          (weight_dt == DType::Float32) ? dw_f32 : dw_f32.to(weight_dt);
    }
    if (need_db) {
      grad_bias = (bias_dt == DType::Float32) ? db_f32 : db_f32.to(bias_dt);
    }
  }

  return std::make_tuple(grad_input, grad_weight, grad_bias);
}

}  // namespace

// ---------------------------------------------------------------------------
// LayerNorm kernels
// ---------------------------------------------------------------------------

namespace {

std::tuple<Tensor, Tensor, Tensor> layer_norm_mps_impl(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight_in,
    const std::optional<Tensor>& bias_in, double eps, bool need_stats) {
  if (normalized_shape.empty()) {
    TP_THROW(RuntimeError,
             "native_layer_norm: normalized_shape must not be empty");
  }
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError,
             "native_layer_norm(): input must be on the MPS device");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "native_layer_norm MPS supports Float32, Float16, and BFloat16 "
             "only");
  }

  const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
  const int64_t input_ndim = input.dim();
  if (norm_ndim > input_ndim) {
    TP_THROW(RuntimeError,
             "layer_norm: normalized_shape dim larger than input dim");
  }
  const int64_t outer_dims = input_ndim - norm_ndim;
  int64_t inner_size = 1;
  for (int64_t i = 0; i < norm_ndim; ++i) {
    if (input.size(outer_dims + i) != normalized_shape[static_cast<size_t>(i)]) {
      TP_THROW(RuntimeError,
               "layer_norm: Input shape mismatch with normalized_shape");
    }
    inner_size *= normalized_shape[static_cast<size_t>(i)];
  }
  const int64_t outer_size = (inner_size == 0) ? 0 : (input.numel() / inner_size);

  const bool has_weight = weight_in.has_value() && weight_in->defined();
  const bool has_bias = bias_in.has_value() && bias_in->defined();
  if (has_weight) {
    if (!weight_in->device().is_mps()) {
      TP_THROW(RuntimeError, "native_layer_norm(): weight must be on MPS");
    }
    if (!sizes_equal_vec(weight_in->sizes(), normalized_shape)) {
      TP_THROW(RuntimeError,
               "layer_norm: weight shape mismatch with normalized_shape");
    }
  }
  if (has_bias) {
    if (!bias_in->device().is_mps()) {
      TP_THROW(RuntimeError, "native_layer_norm(): bias must be on MPS");
    }
    if (!sizes_equal_vec(bias_in->sizes(), normalized_shape)) {
      TP_THROW(RuntimeError,
               "layer_norm: bias shape mismatch with normalized_shape");
    }
  }

  const auto in_sizes = input.sizes();
  std::vector<int64_t> in_shape(in_sizes.begin(), in_sizes.end());
  Tensor out(in_shape, in_dtype, input.device());
  Tensor mean;
  Tensor rstd;
  if (need_stats) {
    std::vector<int64_t> stats_shape = in_shape;
    std::fill(stats_shape.begin() + outer_dims, stats_shape.end(), 1);
    const DType stats_dtype = normalization_stats_dtype(in_dtype);
    mean = Tensor(stats_shape, stats_dtype, input.device());
    rstd = Tensor(stats_shape, stats_dtype, input.device());
  }

  if (outer_size == 0 || inner_size == 0) {
    if (need_stats && outer_size != 0) {
      mean.fill_(0.0);
      rstd.fill_(std::numeric_limits<double>::quiet_NaN());
    }
    return std::make_tuple(out, mean, rstd);
  }

  Tensor input_c = (input.is_contiguous() && input.storage_offset() == 0)
                       ? input
                       : materializeForGraph(input);
  Tensor weight_c;
  Tensor bias_c;
  if (has_weight) {
    if (weight_in->dtype() == in_dtype && weight_in->is_contiguous() &&
        weight_in->storage_offset() == 0) {
      weight_c = *weight_in;
    } else {
      Tensor w = (weight_in->dtype() == in_dtype) ? *weight_in
                                                  : weight_in->to(in_dtype);
      weight_c = materializeForGraph(w);
    }
  }
  if (has_bias) {
    if (bias_in->dtype() == in_dtype && bias_in->is_contiguous() &&
        bias_in->storage_offset() == 0) {
      bias_c = *bias_in;
    } else {
      Tensor b =
          (bias_in->dtype() == in_dtype) ? *bias_in : bias_in->to(in_dtype);
      bias_c = materializeForGraph(b);
    }
  }

  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  const Tensor& w_arg = has_weight ? weight_c : input_c;
  const Tensor& b_arg = has_bias ? bias_c : input_c;

  void* out_buf = getMTLBufferFromPointer(out.data_ptr());
  void* in_buf = getMTLBufferFromPointer(input_c.data_ptr());
  void* w_buf = has_weight ? getMTLBufferFromPointer(w_arg.data_ptr()) : in_buf;
  void* b_buf = has_bias ? getMTLBufferFromPointer(b_arg.data_ptr()) : in_buf;
  void* mean_buf = need_stats ? getMTLBufferFromPointer(mean.data_ptr()) : out_buf;
  void* rstd_buf = need_stats ? getMTLBufferFromPointer(rstd.data_ptr()) : out_buf;
  if (!out_buf || !in_buf || !w_buf || !b_buf || !mean_buf || !rstd_buf) {
    TP_THROW(RuntimeError,
             "layer_norm: MPS tensor storage is not managed by MPS allocator");
  }

  const bool aligned8 =
      (reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(input_c.data_ptr()) % 8 == 0) &&
      (!has_weight || reinterpret_cast<uintptr_t>(w_arg.data_ptr()) % 8 == 0) &&
      (!has_bias || reinterpret_cast<uintptr_t>(b_arg.data_ptr()) % 8 == 0);
  const bool aligned16 =
      (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(input_c.data_ptr()) % 16 == 0) &&
      (!has_weight || reinterpret_cast<uintptr_t>(w_arg.data_ptr()) % 16 == 0) &&
      (!has_bias || reinterpret_cast<uintptr_t>(b_arg.data_ptr()) % 16 == 0);
  const bool use_vec16 = can_use_ln_vec16(
      in_dtype, inner_size, psos.max_tptg_ln_vec16, aligned16, aligned8);

  MPSStream* mpsStream = getCurrentMPSStream();

  id<MTLComputePipelineState> pso = nil;
  uint32_t tptg = 32u;
  NSUInteger grid_x = static_cast<NSUInteger>(outer_size);
  uint32_t ln_flags = (has_weight ? 1u : 0u) | (has_bias ? 2u : 0u) |
                      (need_stats ? 0u : 4u);
  if (use_vec16) {
    if (inner_size <= 512 && !mpsStream->isCapturing() && psos.ln_simd != nil) {
      pso = psos.ln_simd;
      const uint32_t max_rows = std::max<uint32_t>(
          1u, std::min<uint32_t>(4u, psos.max_tptg_ln_simd / 32u));
      const uint32_t rows_per_tg =
          static_cast<uint32_t>(std::min<int64_t>(max_rows, outer_size));
      tptg = rows_per_tg * 32u;
      grid_x =
          static_cast<NSUInteger>((outer_size + rows_per_tg - 1) / rows_per_tg);
      ln_flags |= 8u | (aligned16 ? 16u : 0u);
    } else if (inner_size <= 512 && in_dtype != DType::Float32) {
      pso = psos.ln_vec16;
      const uint32_t max_rows =
          std::max<uint32_t>(1u, std::min<uint32_t>(4u, psos.max_tptg_ln_vec16 / 32u));
      const uint32_t rows_per_tg =
          static_cast<uint32_t>(std::min<int64_t>(max_rows, outer_size));
      tptg = rows_per_tg * 32u;
      grid_x = static_cast<NSUInteger>((outer_size + rows_per_tg - 1) / rows_per_tg);
      ln_flags |= 8u | (aligned16 ? 16u : 0u);
    } else if (inner_size <= 512) {
      pso = psos.ln_vec16;
      const uint32_t num_vec4 = static_cast<uint32_t>(inner_size >> 2);
      const uint32_t want = ((num_vec4 + 31u) / 32u) * 32u;
      tptg = std::clamp<uint32_t>(want, 32u, psos.max_tptg_ln_vec16);
    } else {
      pso = psos.ln_vec16;
      tptg = choose_ln_vec16_tptg(in_dtype, inner_size, psos.max_tptg_ln_vec16);
    }
  } else if (static_cast<uint64_t>(inner_size) <=
             static_cast<uint64_t>(psos.max_tptg_ln_fast) * 4ull) {
    pso = psos.ln_fast;
    tptg = choose_tptg(pso, static_cast<uint64_t>(inner_size), 4);
  } else {
    pso = psos.ln_looped;
    tptg = choose_tptg(pso, static_cast<uint64_t>(inner_size), 4);
  }

  LayerNormParams params{static_cast<uint32_t>(outer_size),
                         static_cast<uint32_t>(inner_size),
                         static_cast<float>(eps),
                         ln_flags};

  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:0];
      [encoder setBuffer:(__bridge id<MTLBuffer>)mean_buf offset:0 atIndex:1];
      [encoder setBuffer:(__bridge id<MTLBuffer>)rstd_buf offset:0 atIndex:2];
      [encoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:3];
      [encoder setBuffer:(__bridge id<MTLBuffer>)w_buf offset:0 atIndex:4];
      [encoder setBuffer:(__bridge id<MTLBuffer>)b_buf offset:0 atIndex:5];
      [encoder setBytes:&params length:sizeof(params) atIndex:6];
      [encoder
          dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });

  return std::make_tuple(out, mean, rstd);
}

}  // namespace

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_kernel(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight_in,
    const std::optional<Tensor>& bias_in, double eps) {
  return layer_norm_mps_impl(input, normalized_shape, weight_in, bias_in, eps,
                             /*need_stats=*/true);
}

Tensor layer_norm_kernel(const Tensor& input,
                         const std::vector<int64_t>& normalized_shape,
                         const std::optional<Tensor>& weight_opt,
                         const std::optional<Tensor>& bias_opt, double eps) {
  return std::get<0>(
      layer_norm_mps_impl(input, normalized_shape, weight_opt, bias_opt, eps,
                          /*need_stats=*/false));
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const Tensor& mean,
    const Tensor& rstd, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::vector<bool>& output_mask) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "native_layer_norm_backward: inputs must be on MPS");
  }
  const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
  const int64_t input_ndim = input.dim();
  if (norm_ndim > input_ndim) {
    TP_THROW(RuntimeError,
             "native_layer_norm_backward: normalized_shape dim larger than "
             "input dim");
  }
  if (grad_output.dtype() != input.dtype()) {
    TP_THROW(RuntimeError,
             "native_layer_norm_backward: grad_output dtype must match input "
             "dtype");
  }
  if (!is_metal_norm_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "native_layer_norm_backward MPS supports Float32, Float16, and "
             "BFloat16 only");
  }

  const int64_t outer_dims = input_ndim - norm_ndim;
  int64_t N = 1;
  for (int64_t i = 0; i < norm_ndim; ++i) {
    if (input.size(outer_dims + i) != normalized_shape[static_cast<size_t>(i)]) {
      TP_THROW(RuntimeError,
               "native_layer_norm_backward: Input shape mismatch with "
               "normalized_shape");
    }
    N *= normalized_shape[static_cast<size_t>(i)];
  }
  const int64_t M = (N == 0) ? 0 : (input.numel() / N);
  if (N != 0 && (mean.numel() != M || rstd.numel() != M)) {
    TP_THROW(RuntimeError,
             "native_layer_norm_backward: saved moments do not match row count");
  }

  const bool need_dx = output_mask.empty() || output_mask[0];
  const bool has_weight = weight_opt.has_value() && weight_opt->defined();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool need_dw = output_mask.size() > 1 && output_mask[1] && has_weight;
  const bool need_db = output_mask.size() > 2 && output_mask[2] && has_bias;

  Tensor mean_f32 =
      (mean.dtype() == DType::Float32) ? mean : mean.to(DType::Float32);
  Tensor rstd_f32 =
      (rstd.dtype() == DType::Float32) ? rstd : rstd.to(DType::Float32);

  return layer_norm_backward_with_stats(grad_output, input, normalized_shape,
                                        mean_f32, rstd_f32, weight_opt,
                                        bias_opt, need_dx, need_dw, need_db, M,
                                        N);
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, double eps) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError, "layer_norm_backward: inputs must be on MPS");
  }
  const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
  const int64_t input_ndim = input.dim();
  if (norm_ndim > input_ndim) {
    TP_THROW(RuntimeError,
             "layer_norm_backward: normalized_shape dim larger than input dim");
  }
  if (grad_output.dtype() != input.dtype()) {
    TP_THROW(RuntimeError,
             "layer_norm_backward: grad_output dtype must match input dtype");
  }
  if (!is_metal_norm_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "layer_norm_backward MPS supports Float32, Float16, and BFloat16 "
             "only");
  }

  const int64_t outer_dims = input_ndim - norm_ndim;
  int64_t N = 1;
  for (int64_t i = 0; i < norm_ndim; ++i) {
    if (input.size(outer_dims + i) != normalized_shape[static_cast<size_t>(i)]) {
      TP_THROW(RuntimeError,
               "layer_norm_backward: Input shape mismatch with "
               "normalized_shape");
    }
    N *= normalized_shape[static_cast<size_t>(i)];
  }
  const int64_t M = (N == 0) ? 0 : (input.numel() / N);
  const bool has_weight = weight_opt.has_value() && weight_opt->defined();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();

  Tensor mean_f32 = Tensor::empty({M}, DType::Float32, input.device());
  Tensor rstd_f32 = Tensor::empty({M}, DType::Float32, input.device());
  if (M > 0 && N > 0) {
    Tensor input_c = materializeForGraph(input);
    launch_layer_norm_moments(input_c, mean_f32, rstd_f32, M, N, eps);
  }
  return layer_norm_backward_with_stats(grad_output, input, normalized_shape,
                                        mean_f32, rstd_f32, weight_opt,
                                        bias_opt, true, has_weight, has_bias, M,
                                        N);
}

// ---------------------------------------------------------------------------
// BatchNorm kernels
// ---------------------------------------------------------------------------

Tensor batch_norm_kernel(const Tensor& input,
                         const std::optional<Tensor>& weight_opt,
                         const std::optional<Tensor>& bias_opt,
                         const std::optional<Tensor>& running_mean_opt,
                         const std::optional<Tensor>& running_var_opt,
                         bool training, double momentum, double eps) {
  return std::get<0>(batch_norm_mps_impl(input, weight_opt, bias_opt,
                                         running_mean_opt, running_var_opt,
                                         training, momentum, eps));
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, bool training,
    double momentum, double eps) {
  return batch_norm_mps_impl(input, weight_opt, bias_opt, running_mean_opt,
                             running_var_opt, training, momentum, eps);
}

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, bool training, double eps) {
  return batch_norm_backward_mps_impl(
      grad_output, input, weight_opt, running_mean_opt, running_var_opt,
      std::nullopt, std::nullopt, training, eps, nullptr);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    const std::optional<Tensor>& save_mean_opt,
    const std::optional<Tensor>& save_invstd_opt, bool train, double eps,
    const std::vector<bool>& output_mask) {
  return batch_norm_backward_mps_impl(
      grad_out, input, weight_opt, running_mean_opt, running_var_opt,
      save_mean_opt, save_invstd_opt, train, eps, &output_mask);
}

// ---------------------------------------------------------------------------
// GroupNorm kernels
// ---------------------------------------------------------------------------

Tensor group_norm_kernel(const Tensor& input, int64_t num_groups,
                         const std::optional<Tensor>& weight_opt,
                         const std::optional<Tensor>& bias_opt, double eps) {
  return std::get<0>(group_norm_mps_impl(input, num_groups, weight_opt,
                                         bias_opt, eps,
                                         /*return_stats=*/false));
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, int64_t N, int64_t C, int64_t HxW,
    int64_t group, double eps) {
  if (input.dim() < 2 || input.size(0) != N || input.size(1) != C) {
    TP_THROW(RuntimeError, "native_group_norm dimensions do not match input");
  }
  int64_t spatial = 1;
  for (int64_t d = 2; d < input.dim(); ++d) {
    spatial *= input.size(d);
  }
  if (HxW != spatial) {
    TP_THROW(RuntimeError, "native_group_norm dimensions do not match input");
  }
  return group_norm_mps_impl(input, group, weight_opt, bias_opt, eps,
                             /*return_stats=*/true);
}

std::tuple<Tensor, Tensor, Tensor> group_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input, int64_t num_groups,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, double eps) {
  return group_norm_backward_mps_impl(grad_output, input, num_groups,
                                      weight_opt, bias_opt, eps, nullptr,
                                      nullptr, nullptr);
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& mean,
    const Tensor& rstd, const std::optional<Tensor>& weight_opt, int64_t N,
    int64_t C, int64_t HxW, int64_t num_groups,
    const std::vector<bool>& output_mask) {
  if (input.dim() < 2 || input.size(0) != N || input.size(1) != C) {
    TP_THROW(RuntimeError,
             "native_group_norm_backward dimensions do not match input");
  }
  if (output_mask.size() != 3) {
    TP_THROW(RuntimeError,
             "native_group_norm_backward output mask must have 3 values");
  }
  int64_t actual_hxw = 1;
  for (int64_t d = 2; d < input.dim(); ++d) {
    actual_hxw *= input.size(d);
  }
  if (HxW != actual_hxw || mean.numel() != N * num_groups ||
      rstd.numel() != N * num_groups) {
    TP_THROW(RuntimeError,
             "native_group_norm_backward statistics do not match input");
  }
  return group_norm_backward_mps_impl(grad_output, input, num_groups,
                                      weight_opt, std::nullopt, 0.0, &mean,
                                      &rstd, &output_mask);
}

// ---------------------------------------------------------------------------
// InstanceNorm forward & backward
// ---------------------------------------------------------------------------

Tensor instance_norm_kernel(const Tensor& input,
                            const std::optional<Tensor>& weight_opt,
                            const std::optional<Tensor>& bias_opt,
                            const std::optional<Tensor>& running_mean_opt,
                            const std::optional<Tensor>& running_var_opt,
                            bool use_input_stats, double momentum, double eps) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "instance_norm(): input must be on the MPS device");
  }
  if (input.dim() < 2) {
    TP_THROW(RuntimeError,
             "instance_norm expects an input with at least 2 dimensions");
  }
  if (!use_input_stats) {
    return batch_norm_kernel(input, weight_opt, bias_opt, running_mean_opt,
                             running_var_opt, /*training=*/false, momentum, eps);
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "instance_norm MPS supports Float32, Float16, and BFloat16 only");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  Tensor x = materializeForGraph(input);
  Tensor out = std::get<0>(group_norm_mps_impl(x, C, weight_opt, bias_opt, eps,
                                               /*return_stats=*/false));
  if (out.dtype() != in_dtype) {
    out = out.to(in_dtype);
  }

  const bool has_rm =
      running_mean_opt.has_value() && running_mean_opt->defined();
  const bool has_rv =
      running_var_opt.has_value() && running_var_opt->defined();
  if (has_rm && has_rv && N > 0 && C > 0) {
    const int64_t spatial = x.numel() / (N * C);
    if (spatial > 0) {
      if (running_mean_opt->numel() != C || running_var_opt->numel() != C) {
        TP_THROW(RuntimeError,
                 "instance_norm: running_mean and running_var must match "
                 "channel count");
      }
      if (running_mean_opt->dtype() != running_var_opt->dtype() ||
          !is_metal_norm_float(running_mean_opt->dtype())) {
        TP_THROW(NotImplementedError,
                 "instance_norm running stats on MPS require matching "
                 "Float32/Float16/BFloat16 dtypes");
      }
      Tensor inst_mean = Tensor::empty({N * C}, DType::Float32, x.device());
      Tensor inst_var = Tensor::empty({N * C}, DType::Float32, x.device());
      const NormDtypePsos& in_psos = get_norm_psos(in_dtype);
      const DType stat_dt = running_mean_opt->dtype();
      const NormDtypePsos& stat_psos = get_norm_psos(stat_dt);
      const uint32_t tptg =
          choose_tptg(in_psos.in_moments, static_cast<uint64_t>(spatial), 1);
      InstanceNormRunningParamsHost params{
          static_cast<uint32_t>(N), static_cast<uint32_t>(C),
          static_cast<uint32_t>(spatial), static_cast<float>(momentum)};

      Tensor rm_target = *running_mean_opt;
      Tensor rv_target = *running_var_opt;
      const bool rm_contig = rm_target.is_contiguous();
      const bool rv_contig = rv_target.is_contiguous();
      Tensor rm_work = rm_contig ? rm_target : materializeForGraph(rm_target);
      Tensor rv_work = rv_contig ? rv_target : materializeForGraph(rv_target);

      MPSStream* mpsStream = getCurrentMPSStream();
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:in_psos.in_moments];
          mtl_setArgs(encoder, inst_mean, inst_var, x, params);
          [encoder
              dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N * C),
                                               1, 1)
              threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];

          [encoder setComputePipelineState:stat_psos.in_upd_running];
          bind_inplace_buffer(encoder, rm_work, 0);
          bind_inplace_buffer(encoder, rv_work, 1);
          set_shader_arg(encoder, inst_mean, 2);
          set_shader_arg(encoder, inst_var, 3);
          set_shader_arg(encoder, params, 4);
          mtl_dispatch1DJob(encoder, stat_psos.in_upd_running,
                            static_cast<NSUInteger>(C));
        }
      });
      if (!rm_contig) {
        rm_target.copy_(rm_work);
      }
      if (!rv_contig) {
        rv_target.copy_(rv_work);
      }
    }
  }
  return out;
}

std::tuple<Tensor, Tensor, Tensor> instance_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, bool use_input_stats,
    double eps) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "instance_norm_backward(): inputs must be on the MPS device");
  }
  if (input.dim() < 2) {
    TP_THROW(RuntimeError,
             "instance_norm_backward expects an input with at least 2 "
             "dimensions");
  }
  if (use_input_stats) {
    const int64_t C = input.size(1);
    const bool is_half_input =
        input.dtype() == DType::Float16 || input.dtype() == DType::BFloat16;
    const bool has_weight = weight_opt.has_value() && weight_opt->defined();
    const bool has_bias = bias_opt.has_value() && bias_opt->defined();
    const bool weight_fp32 = has_weight && weight_opt->dtype() == DType::Float32;
    const bool bias_fp32 = has_bias && bias_opt->dtype() == DType::Float32;
    if (is_half_input && (weight_fp32 || bias_fp32)) {
      Tensor dy = grad_output.dtype() == input.dtype()
                      ? grad_output
                      : grad_output.to(input.dtype());
      std::tuple<Tensor, Tensor, Tensor> res = group_norm_backward_mps_impl(
          dy, input, C, weight_opt, bias_opt, eps, nullptr, nullptr, nullptr);
      Tensor gw = std::get<1>(res);
      Tensor gb = std::get<2>(res);
      if (has_weight && gw.defined() && gw.dtype() != weight_opt->dtype()) {
        gw = gw.to(weight_opt->dtype());
      }
      if (has_bias && gb.defined() && gb.dtype() != bias_opt->dtype()) {
        gb = gb.to(bias_opt->dtype());
      }
      return std::make_tuple(std::get<0>(res), gw, gb);
    }
    Tensor dy = grad_output.dtype() == input.dtype()
                    ? grad_output
                    : grad_output.to(input.dtype());
    return group_norm_backward_mps_impl(dy, input, C, weight_opt, bias_opt, eps,
                                        nullptr, nullptr, nullptr);
  }
  Tensor dy = grad_output.dtype() == input.dtype()
                  ? grad_output
                  : grad_output.to(input.dtype());
  return batch_norm_backward_mps_impl(dy, input, weight_opt, running_mean_opt,
                                      running_var_opt, std::nullopt,
                                      std::nullopt, /*training=*/false, eps,
                                      nullptr);
}

// ---------------------------------------------------------------------------
// SyncBatchNorm & BatchNorm legit / out / stats / elementwise helpers
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> batch_norm_stats_kernel(const Tensor& input,
                                                   double eps) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "batch_norm_stats: input must be on MPS");
  }
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, "batch_norm_stats: input must have at least 2 dims");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "batch_norm_stats MPS supports Float32, Float16, and BFloat16 "
             "only");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  Tensor save_mean = Tensor::empty({C}, DType::Float32, input.device());
  Tensor save_invstd = Tensor::empty({C}, DType::Float32, input.device());
  if (input.numel() == 0) {
    if (C > 0) {
      save_mean.fill_(0.0);
      save_invstd.fill_(1.0 / std::sqrt(eps));
    }
    return std::make_tuple(save_mean, save_invstd);
  }

  const int64_t spatial = input.numel() / (N * C);
  Tensor input_c = materializeForGraph(input);
  const uint32_t splits = choose_bn_splits(N, C, spatial);
  Tensor part_buf = (splits > 1u)
      ? Tensor::empty({C * static_cast<int64_t>(splits) * 3}, DType::Float32,
                      input.device())
      : save_mean;
  const uint32_t stats_flags = 4u | ((splits & 0xFFu) << 8u);
  BatchNormParams params{static_cast<uint32_t>(N),
                         static_cast<uint32_t>(C),
                         static_cast<uint32_t>(spatial),
                         stats_flags,
                         static_cast<float>(eps),
                         0.0f};
  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  const NormCommonPsos& common_psos = get_norm_common_psos();
  const uint32_t stats_tptg =
      choose_bn_tptg(psos.bn_stats_part, N, spatial, splits);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:psos.bn_stats_part];
      mtl_setArgs(encoder, save_mean, save_invstd, save_mean, save_invstd,
                  save_mean, part_buf, input_c, params);
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C),
                                                static_cast<NSUInteger>(splits),
                                                1)
              threadsPerThreadgroup:MTLSizeMake(stats_tptg, 1, 1)];
      if (splits > 1u) {
        [encoder setComputePipelineState:common_psos.bn_stats_fin];
        mtl_setArgs(encoder, save_mean, save_invstd, save_mean, save_invstd,
                    save_mean, part_buf, params);
        [encoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    }
  });
  return std::make_tuple(save_mean, save_invstd);
}

std::tuple<Tensor, Tensor> batch_norm_update_stats_kernel(
    const Tensor& input, const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, double momentum) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "batch_norm_update_stats: input must be on MPS");
  }
  if (input.dim() < 2 || input.numel() == 0) {
    TP_THROW(RuntimeError,
             "batch_norm_update_stats: input tensor must be >=2D and non-empty");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "batch_norm_update_stats MPS supports Float32, Float16, and "
             "BFloat16 only");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t spatial = input.numel() / (N * C);
  const bool has_rm =
      running_mean_opt.has_value() && running_mean_opt->defined();
  const bool has_rv =
      running_var_opt.has_value() && running_var_opt->defined();
  if (has_rm != has_rv) {
    TP_THROW(RuntimeError,
             "batch_norm_update_stats: running_mean and running_var must both "
             "be defined or both undefined");
  }

  Tensor input_c = materializeForGraph(input);
  Tensor save_mean = Tensor::empty({C}, DType::Float32, input.device());
  Tensor save_var = Tensor::empty({C}, DType::Float32, input.device());
  Tensor dummy_invstd = Tensor::empty({C}, DType::Float32, input.device());
  const bool rm_is_direct_f32 = has_rm &&
      running_mean_opt->dtype() == DType::Float32 &&
      running_var_opt->dtype() == DType::Float32 &&
      running_mean_opt->is_contiguous() && running_var_opt->is_contiguous();

  const uint32_t splits = choose_bn_splits(N, C, spatial);
  Tensor part_buf = (splits > 1u)
      ? Tensor::empty({C * static_cast<int64_t>(splits) * 3}, DType::Float32,
                      input.device())
      : save_mean;
  uint32_t stats_flags = 4u | 16u | ((splits & 0xFFu) << 8u);
  if (rm_is_direct_f32) {
    stats_flags |= 8u;
  }
  BatchNormParams params{static_cast<uint32_t>(N),
                         static_cast<uint32_t>(C),
                         static_cast<uint32_t>(spatial),
                         stats_flags,
                         0.0f,
                         static_cast<float>(momentum)};
  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  const NormCommonPsos& common_psos = get_norm_common_psos();
  const uint32_t stats_tptg =
      choose_bn_tptg(psos.bn_stats_part, N, spatial, splits);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:psos.bn_stats_part];
      set_shader_arg(encoder, save_mean, 0);
      set_shader_arg(encoder, dummy_invstd, 1);
      if (rm_is_direct_f32) {
        bind_inplace_buffer(encoder, *running_mean_opt, 2);
        bind_inplace_buffer(encoder, *running_var_opt, 3);
      } else {
        set_shader_arg(encoder, save_mean, 2);
        set_shader_arg(encoder, dummy_invstd, 3);
      }
      set_shader_arg(encoder, save_var, 4);
      set_shader_arg(encoder, part_buf, 5);
      set_shader_arg(encoder, input_c, 6);
      set_shader_arg(encoder, params, 7);
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C),
                                                static_cast<NSUInteger>(splits),
                                                1)
              threadsPerThreadgroup:MTLSizeMake(stats_tptg, 1, 1)];
      if (splits > 1u) {
        [encoder setComputePipelineState:common_psos.bn_stats_fin];
        set_shader_arg(encoder, save_mean, 0);
        set_shader_arg(encoder, dummy_invstd, 1);
        if (rm_is_direct_f32) {
          bind_inplace_buffer(encoder, *running_mean_opt, 2);
          bind_inplace_buffer(encoder, *running_var_opt, 3);
        } else {
          set_shader_arg(encoder, save_mean, 2);
          set_shader_arg(encoder, dummy_invstd, 3);
        }
        set_shader_arg(encoder, save_var, 4);
        set_shader_arg(encoder, part_buf, 5);
        set_shader_arg(encoder, params, 6);
        [encoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    }
  });

  if (has_rm && !rm_is_direct_f32) {
    Tensor rm_target = *running_mean_opt;
    Tensor rv_target = *running_var_opt;
    const DType rm_dt = rm_target.dtype();
    const DType rv_dt = rv_target.dtype();
    if (!is_metal_norm_float(rm_dt) || !is_metal_norm_float(rv_dt)) {
      TP_THROW(NotImplementedError,
               "batch_norm_update_stats: running stats must be Float32, "
               "Float16, or BFloat16 on MPS");
    }
    if (rm_dt == rv_dt && rm_target.is_contiguous() &&
        rv_target.is_contiguous()) {
      id<MTLComputePipelineState> pso_upd = get_norm_psos(rm_dt).bn_upd_running;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_upd];
          bind_inplace_buffer(encoder, rm_target, 0);
          bind_inplace_buffer(encoder, rv_target, 1);
          set_shader_arg(encoder, save_mean, 2);
          set_shader_arg(encoder, save_var, 3);
          set_shader_arg(encoder, params, 4);
          mtl_dispatch1DJob(encoder, pso_upd, static_cast<NSUInteger>(C));
        }
      });
    } else {
      Tensor rm_f32 = prepare_f32_param(running_mean_opt, C,
                                        "batch_norm_update_stats",
                                        "running_mean");
      Tensor rv_f32 = prepare_f32_param(running_var_opt, C,
                                        "batch_norm_update_stats",
                                        "running_var");
      id<MTLComputePipelineState> pso_upd =
          get_norm_psos(DType::Float32).bn_upd_running;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_upd];
          mtl_setArgs(encoder, rm_f32, rv_f32, save_mean, save_var, params);
          mtl_dispatch1DJob(encoder, pso_upd, static_cast<NSUInteger>(C));
        }
      });
      rm_target.copy_(rm_dt == DType::Float32 ? rm_f32 : rm_f32.to(rm_dt));
      rv_target.copy_(rv_dt == DType::Float32 ? rv_f32 : rv_f32.to(rv_dt));
    }
  }
  return std::make_tuple(save_mean, save_var);
}

Tensor batch_norm_elemt_kernel(const Tensor& input,
                               const std::optional<Tensor>& weight_opt,
                               const std::optional<Tensor>& bias_opt,
                               const Tensor& mean, const Tensor& invstd,
                               double eps) {
  (void)eps;
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "batch_norm_elemt: input must be on MPS");
  }
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, "batch_norm_elemt: input must have at least 2 dims");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "batch_norm_elemt MPS supports Float32, Float16, and BFloat16 "
             "only");
  }
  Tensor output = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()), in_dtype,
      input.device());
  if (output.numel() == 0) {
    return output;
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t spatial = input.numel() / (N * C);
  Tensor input_c = materializeForGraph(input);
  Tensor mean_f32 = prepare_f32_param(std::make_optional(mean), C,
                                      "batch_norm_elemt", "mean");
  Tensor invstd_f32 = prepare_f32_param(std::make_optional(invstd), C,
                                        "batch_norm_elemt", "invstd");
  const bool has_weight = weight_opt.has_value() && weight_opt->defined();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  Tensor weight_f32 =
      prepare_f32_param(weight_opt, C, "batch_norm_elemt", "weight");
  Tensor bias_f32 = prepare_f32_param(bias_opt, C, "batch_norm_elemt", "bias");
  const Tensor& w_arg = has_weight ? weight_f32 : mean_f32;
  const Tensor& b_arg = has_bias ? bias_f32 : mean_f32;

  const NormDtypePsos& psos = get_norm_psos(in_dtype);
  const bool use_vec4 = ((spatial & 3) == 0) && is_vec4_aligned(output) &&
                        is_vec4_aligned(input_c);
  id<MTLComputePipelineState> pso =
      use_vec4 ? psos.bn_apply_vec4 : psos.bn_apply;
  const NSUInteger gx =
      static_cast<NSUInteger>(use_vec4 ? (spatial >> 2) : spatial);
  BatchNormParams params{static_cast<uint32_t>(N),
                         static_cast<uint32_t>(C),
                         static_cast<uint32_t>(spatial),
                         (has_weight ? 1u : 0u) | (has_bias ? 2u : 0u),
                         0.0f,
                         0.0f};
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, input_c, mean_f32, invstd_f32, w_arg, b_arg,
                  params);
      mtl_dispatch3DJob(encoder, pso, gx, static_cast<NSUInteger>(C),
                        static_cast<NSUInteger>(N));
    }
  });
  return output;
}

Tensor& batch_norm_elemt_out_kernel(const Tensor& input,
                                    const std::optional<Tensor>& weight_opt,
                                    const std::optional<Tensor>& bias_opt,
                                    const Tensor& mean, const Tensor& invstd,
                                    double eps, Tensor& out) {
  Tensor res =
      batch_norm_elemt_kernel(input, weight_opt, bias_opt, mean, invstd, eps);
  write_out(out, res);
  return out;
}

std::tuple<Tensor, Tensor> batch_norm_gather_stats_with_counts_kernel(
    const Tensor& input, const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, double momentum, double eps,
    const Tensor& counts) {
  (void)input;
  if (!mean.device().is_mps()) {
    TP_THROW(RuntimeError,
             "batch_norm_gather_stats_with_counts: inputs must be on MPS");
  }
  if (mean.dim() != 2 ||
      static_cast<std::vector<int64_t>>(invstd.shape()) !=
          static_cast<std::vector<int64_t>>(mean.shape())) {
    TP_THROW(RuntimeError,
             "batch_norm_gather_stats_with_counts: expected 2D mean/invstd "
             "with matching shapes");
  }
  const int64_t world_size = mean.size(0);
  const int64_t C = mean.size(1);
  if (counts.numel() < world_size) {
    TP_THROW(RuntimeError,
             "batch_norm_gather_stats_with_counts: counts must have at least "
             "world_size elements");
  }

  Tensor mean_f32 = materializeForGraph(
      mean.dtype() == DType::Float32 ? mean : mean.to(DType::Float32));
  Tensor invstd_f32 = materializeForGraph(
      invstd.dtype() == DType::Float32 ? invstd : invstd.to(DType::Float32));
  Tensor counts_f32 = materializeForGraph(
      counts.dtype() == DType::Float32 ? counts : counts.to(DType::Float32));

  Tensor save_mean = Tensor::empty({C}, DType::Float32, mean.device());
  Tensor save_invstd = Tensor::empty({C}, DType::Float32, mean.device());
  if (C == 0) {
    return std::make_tuple(save_mean, save_invstd);
  }

  const bool has_rm =
      running_mean_opt.has_value() && running_mean_opt->defined();
  const bool has_rv =
      running_var_opt.has_value() && running_var_opt->defined();
  const bool direct_f32_upd = has_rm && has_rv &&
      running_mean_opt->dtype() == DType::Float32 &&
      running_var_opt->dtype() == DType::Float32 &&
      running_mean_opt->is_contiguous() && running_var_opt->is_contiguous();
  const bool need_unbiased_var = (has_rm || has_rv) && !direct_f32_upd;
  Tensor unbiased_var = need_unbiased_var
      ? Tensor::empty({C}, DType::Float32, mean.device())
      : save_mean;

  BatchNormGatherStatsParamsHost params{
      static_cast<uint32_t>(world_size),
      static_cast<uint32_t>(C),
      (direct_f32_upd ? 1u : 0u) | (need_unbiased_var ? 2u : 0u),
      static_cast<float>(eps),
      static_cast<float>(momentum)};
  const NormCommonPsos& common_psos = get_norm_common_psos();
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:common_psos.bn_gather_stats];
      set_shader_arg(encoder, save_mean, 0);
      set_shader_arg(encoder, save_invstd, 1);
      if (direct_f32_upd) {
        bind_inplace_buffer(encoder, *running_mean_opt, 2);
        bind_inplace_buffer(encoder, *running_var_opt, 3);
      } else {
        set_shader_arg(encoder, save_mean, 2);
        set_shader_arg(encoder, save_invstd, 3);
      }
      set_shader_arg(encoder, unbiased_var, 4);
      set_shader_arg(encoder, mean_f32, 5);
      set_shader_arg(encoder, invstd_f32, 6);
      set_shader_arg(encoder, counts_f32, 7);
      set_shader_arg(encoder, params, 8);
      mtl_dispatch1DJob(encoder, common_psos.bn_gather_stats,
                        static_cast<NSUInteger>(C));
    }
  });

  if (need_unbiased_var) {
    if (has_rm && has_rv &&
        running_mean_opt->dtype() == running_var_opt->dtype() &&
        is_metal_norm_float(running_mean_opt->dtype()) &&
        running_mean_opt->is_contiguous() && running_var_opt->is_contiguous()) {
      Tensor rm_target = *running_mean_opt;
      Tensor rv_target = *running_var_opt;
      id<MTLComputePipelineState> pso_upd =
          get_norm_psos(rm_target.dtype()).bn_upd_running_unbiased;
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
          [encoder setComputePipelineState:pso_upd];
          bind_inplace_buffer(encoder, rm_target, 0);
          bind_inplace_buffer(encoder, rv_target, 1);
          set_shader_arg(encoder, save_mean, 2);
          set_shader_arg(encoder, unbiased_var, 3);
          set_shader_arg(encoder, params, 4);
          mtl_dispatch1DJob(encoder, pso_upd, static_cast<NSUInteger>(C));
        }
      });
    } else {
      const float mom = static_cast<float>(momentum);
      if (has_rm) {
        Tensor rm_target = *running_mean_opt;
        Tensor updated = rm_target.to(DType::Float32)
                             .mul(Scalar(1.0f - mom))
                             .add(save_mean.mul(Scalar(mom)));
        rm_target.copy_(rm_target.dtype() == DType::Float32
                            ? updated
                            : updated.to(rm_target.dtype()));
      }
      if (has_rv) {
        Tensor rv_target = *running_var_opt;
        Tensor updated = rv_target.to(DType::Float32)
                             .mul(Scalar(1.0f - mom))
                             .add(unbiased_var.mul(Scalar(mom)));
        rv_target.copy_(rv_target.dtype() == DType::Float32
                            ? updated
                            : updated.to(rv_target.dtype()));
      }
    }
  }
  return std::make_tuple(save_mean, save_invstd);
}

std::tuple<Tensor, Tensor> batch_norm_gather_stats_kernel(
    const Tensor& input, const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, double momentum, double eps,
    int64_t count) {
  if (mean.dim() != 2) {
    TP_THROW(RuntimeError,
             "batch_norm_gather_stats: expected mean to be 2-dimensional");
  }
  Tensor counts =
      Tensor::full({mean.size(0)}, Scalar(count), DType::Float32, mean.device());
  return batch_norm_gather_stats_with_counts_kernel(
      input, mean, invstd, running_mean_opt, running_var_opt, momentum, eps,
      counts);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_backward_reduce_kernel(
    const Tensor& grad_out, const Tensor& input, const Tensor& mean,
    const Tensor& invstd, const std::optional<Tensor>& weight_opt, bool input_g,
    bool weight_g, bool bias_g) {
  if (!input.device().is_mps() || !grad_out.device().is_mps()) {
    TP_THROW(RuntimeError,
             "batch_norm_backward_reduce: inputs must be on MPS");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "batch_norm_backward_reduce MPS supports Float32, Float16, and "
             "BFloat16 only");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const bool has_w = weight_opt.has_value() && weight_opt->defined();
  const DType param_dt = has_w ? weight_opt->dtype() : mean.dtype();

  Tensor sum_dy_f32 = Tensor::empty({C}, DType::Float32, input.device());
  Tensor sum_dy_xmu_f32 = Tensor::empty({C}, DType::Float32, input.device());
  Tensor gw_f32 = Tensor::empty({C}, DType::Float32, input.device());
  Tensor gb_f32 = Tensor::empty({C}, DType::Float32, input.device());

  if (input.numel() == 0) {
    sum_dy_f32.fill_(0.0);
    sum_dy_xmu_f32.fill_(0.0);
    gw_f32.fill_(0.0);
    gb_f32.fill_(0.0);
  } else {
    const int64_t spatial = input.numel() / (N * C);
    Tensor input_c = materializeForGraph(input);
    Tensor dy_cast =
        (grad_out.dtype() == in_dtype) ? grad_out : grad_out.to(in_dtype);
    Tensor dy_c = materializeForGraph(dy_cast);
    Tensor mean_f32 = prepare_f32_param(std::make_optional(mean), C,
                                        "batch_norm_backward_reduce", "mean");
    Tensor invstd_f32 = prepare_f32_param(std::make_optional(invstd), C,
                                          "batch_norm_backward_reduce",
                                          "invstd");
    const uint32_t splits = choose_bn_splits(N, C, spatial);
    Tensor part_buf = (splits > 1u)
        ? Tensor::empty({C * static_cast<int64_t>(splits) * 2}, DType::Float32,
                        input.device())
        : sum_dy_f32;
    BatchNormParams params{static_cast<uint32_t>(N),
                           static_cast<uint32_t>(C),
                           static_cast<uint32_t>(spatial),
                           4u | ((splits & 0xFFu) << 8u),
                           0.0f,
                           0.0f};
    const NormDtypePsos& psos = get_norm_psos(in_dtype);
    const NormCommonPsos& common_psos = get_norm_common_psos();
    const uint32_t red_tptg =
        choose_bn_tptg(psos.bn_bwd_red_part, N, spatial, splits);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:psos.bn_bwd_red_part];
        mtl_setArgs(encoder, sum_dy_f32, sum_dy_xmu_f32, gw_f32, gb_f32,
                    part_buf, dy_c, input_c, mean_f32, invstd_f32, params);
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C),
                                                  static_cast<NSUInteger>(splits),
                                                  1)
                threadsPerThreadgroup:MTLSizeMake(red_tptg, 1, 1)];
        if (splits > 1u) {
          [encoder setComputePipelineState:common_psos.bn_bwd_red_fin];
          mtl_setArgs(encoder, sum_dy_f32, sum_dy_xmu_f32, gw_f32, gb_f32,
                      part_buf, invstd_f32, params);
          [encoder
              dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(C), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }
    });
  }

  Tensor out_sum_dy = input_g
      ? (mean.dtype() == DType::Float32 ? sum_dy_f32 : sum_dy_f32.to(mean.dtype()))
      : Tensor();
  Tensor out_sum_dy_xmu = input_g
      ? (mean.dtype() == DType::Float32 ? sum_dy_xmu_f32
                                        : sum_dy_xmu_f32.to(mean.dtype()))
      : Tensor();
  Tensor out_gw = weight_g
      ? (param_dt == DType::Float32 ? gw_f32 : gw_f32.to(param_dt))
      : Tensor();
  Tensor out_gb = bias_g
      ? (param_dt == DType::Float32 ? gb_f32 : gb_f32.to(param_dt))
      : Tensor();
  return std::make_tuple(out_sum_dy, out_sum_dy_xmu, out_gw, out_gb);
}

Tensor batch_norm_backward_elemt_kernel(const Tensor& grad_out,
                                        const Tensor& input, const Tensor& mean,
                                        const Tensor& invstd,
                                        const std::optional<Tensor>& weight_opt,
                                        const Tensor& sum_dy,
                                        const Tensor& sum_dy_xmu,
                                        const Tensor& count) {
  if (!input.device().is_mps() || !grad_out.device().is_mps()) {
    TP_THROW(RuntimeError,
             "batch_norm_backward_elemt: inputs must be on MPS");
  }
  const DType in_dtype = input.dtype();
  if (!is_metal_norm_float(in_dtype)) {
    TP_THROW(NotImplementedError,
             "batch_norm_backward_elemt MPS supports Float32, Float16, and "
             "BFloat16 only");
  }
  Tensor grad_input = Tensor::empty(
      static_cast<std::vector<int64_t>>(input.shape()), in_dtype,
      input.device());
  if (grad_input.numel() == 0) {
    return grad_input;
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t spatial = input.numel() / (N * C);
  Tensor input_c = materializeForGraph(input);
  Tensor dy_c = materializeForGraph(
      grad_out.dtype() == in_dtype ? grad_out : grad_out.to(in_dtype));
  Tensor mean_f32 = prepare_f32_param(std::make_optional(mean), C,
                                      "batch_norm_backward_elemt", "mean");
  Tensor invstd_f32 = prepare_f32_param(std::make_optional(invstd), C,
                                        "batch_norm_backward_elemt", "invstd");
  Tensor sum_dy_f32 = prepare_f32_param(std::make_optional(sum_dy), C,
                                        "batch_norm_backward_elemt", "sum_dy");
  Tensor sum_dy_xmu_f32 = prepare_f32_param(
      std::make_optional(sum_dy_xmu), C, "batch_norm_backward_elemt",
      "sum_dy_xmu");
  const bool has_w = weight_opt.has_value() && weight_opt->defined();
  Tensor weight_f32 =
      prepare_f32_param(weight_opt, C, "batch_norm_backward_elemt", "weight");
  const Tensor& w_arg = has_w ? weight_f32 : mean_f32;
  Tensor count_f32 = materializeForGraph(
      count.dtype() == DType::Float32 ? count : count.to(DType::Float32));

  BatchNormBwdElemtCountParamsHost params{
      static_cast<uint32_t>(N), static_cast<uint32_t>(C),
      static_cast<uint32_t>(spatial),
      static_cast<uint32_t>(count_f32.numel()), has_w ? 1u : 0u};
  id<MTLComputePipelineState> pso = get_norm_psos(in_dtype).bn_bwd_elemt_count;
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, grad_input, dy_c, input_c, mean_f32, invstd_f32,
                  w_arg, sum_dy_f32, sum_dy_xmu_f32, count_f32, params);
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(spatial),
                        static_cast<NSUInteger>(C),
                        static_cast<NSUInteger>(N));
    }
  });
  return grad_input;
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_out_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, bool training,
    double momentum, double eps, Tensor& out, Tensor& save_mean,
    Tensor& save_invstd) {
  std::tuple<Tensor, Tensor, Tensor> res = batch_norm_mps_impl(
      input, weight_opt, bias_opt, running_mean_opt, running_var_opt, training,
      momentum, eps);
  write_out(out, std::get<0>(res));
  write_out(save_mean, std::get<1>(res));
  write_out(save_invstd, std::get<2>(res));
  return std::make_tuple(out, save_mean, save_invstd);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_legit_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, Tensor& running_mean,
    Tensor& running_var, bool training, double momentum, double eps) {
  return batch_norm_mps_impl(input, weight_opt, bias_opt,
                             std::make_optional(running_mean),
                             std::make_optional(running_var), training,
                             momentum, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_legit_out_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, Tensor& running_mean,
    Tensor& running_var, bool training, double momentum, double eps,
    Tensor& out, Tensor& save_mean, Tensor& save_invstd) {
  std::tuple<Tensor, Tensor, Tensor> res = batch_norm_mps_impl(
      input, weight_opt, bias_opt, std::make_optional(running_mean),
      std::make_optional(running_var), training, momentum, eps);
  write_out(out, std::get<0>(res));
  write_out(save_mean, std::get<1>(res));
  write_out(save_invstd, std::get<2>(res));
  return std::make_tuple(out, save_mean, save_invstd);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_legit_no_stats_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, bool training, double momentum,
    double eps) {
  return batch_norm_mps_impl(input, weight_opt, bias_opt, std::nullopt,
                             std::nullopt, training, momentum, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_legit_no_stats_out_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, bool training, double momentum,
    double eps, Tensor& out, Tensor& save_mean, Tensor& save_invstd) {
  std::tuple<Tensor, Tensor, Tensor> res = batch_norm_mps_impl(
      input, weight_opt, bias_opt, std::nullopt, std::nullopt, training,
      momentum, eps);
  write_out(out, std::get<0>(res));
  write_out(save_mean, std::get<1>(res));
  write_out(save_invstd, std::get<2>(res));
  return std::make_tuple(out, save_mean, save_invstd);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_with_update_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, Tensor& running_mean,
    Tensor& running_var, double momentum, double eps) {
  std::tuple<Tensor, Tensor, Tensor> res = batch_norm_mps_impl(
      input, weight_opt, bias_opt, std::make_optional(running_mean),
      std::make_optional(running_var), /*training=*/true, momentum, eps);
  Tensor reserve = Tensor::empty({0}, DType::UInt8, input.device());
  return std::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res),
                         reserve);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_no_update_kernel(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt, double momentum, double eps) {
  std::tuple<Tensor, Tensor, Tensor> res = batch_norm_mps_impl(
      input, weight_opt, bias_opt, running_mean_opt, running_var_opt,
      /*training=*/false, momentum, eps);
  Tensor reserve = Tensor::empty({0}, DType::UInt8, input.device());
  return std::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res),
                         reserve);
}

TENSORPLAY_LIBRARY_IMPL(MPS, NormalizationKernels) {
  m.impl("native_layer_norm", native_layer_norm_kernel);
  m.impl("layer_norm", layer_norm_kernel);
  m.impl("native_layer_norm_backward", native_layer_norm_backward_kernel);
  m.impl("layer_norm_backward", layer_norm_backward_kernel);
  m.impl("batch_norm", batch_norm_kernel);
  m.impl("native_batch_norm", native_batch_norm_kernel);
  m.impl("native_batch_norm.out", native_batch_norm_out_kernel);
  m.impl("_native_batch_norm_legit", native_batch_norm_legit_kernel);
  m.impl("_native_batch_norm_legit.out", native_batch_norm_legit_out_kernel);
  m.impl("_native_batch_norm_legit.no_stats",
         native_batch_norm_legit_no_stats_kernel);
  m.impl("_native_batch_norm_legit.no_stats_out",
         native_batch_norm_legit_no_stats_out_kernel);
  m.impl("_batch_norm_with_update", batch_norm_with_update_kernel);
  m.impl("_batch_norm_no_update", batch_norm_no_update_kernel);
  m.impl("batch_norm_stats", batch_norm_stats_kernel);
  m.impl("batch_norm_update_stats", batch_norm_update_stats_kernel);
  m.impl("batch_norm_elemt", batch_norm_elemt_kernel);
  m.impl("batch_norm_elemt.out", batch_norm_elemt_out_kernel);
  m.impl("batch_norm_gather_stats", batch_norm_gather_stats_kernel);
  m.impl("batch_norm_gather_stats_with_counts",
         batch_norm_gather_stats_with_counts_kernel);
  m.impl("batch_norm_backward_reduce", batch_norm_backward_reduce_kernel);
  m.impl("batch_norm_backward_elemt", batch_norm_backward_elemt_kernel);
  m.impl("batch_norm_backward", batch_norm_backward_kernel);
  m.impl("native_batch_norm_backward", native_batch_norm_backward_kernel);
  m.impl("group_norm", group_norm_kernel);
  m.impl("native_group_norm", native_group_norm_kernel);
  m.impl("group_norm_backward", group_norm_backward_kernel);
  m.impl("native_group_norm_backward", native_group_norm_backward_kernel);
  m.impl("instance_norm", instance_norm_kernel);
  m.impl("instance_norm_backward", instance_norm_backward_kernel);
}

}  // namespace mps
}  // namespace tensorplay
