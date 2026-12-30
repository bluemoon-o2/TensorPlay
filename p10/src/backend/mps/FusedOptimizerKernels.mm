#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "Macros.h"
#include "Scalar.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace {

bool is_mps_tensor(const Tensor& t, const char* op) {
  if (!t.defined() || !t.device().is_mps()) {
    TP_THROW(RuntimeError, op, ": all tensors must be on the MPS device");
  }
  return true;
}

// Returns a contiguous tensor safe for direct buffer binding, preserving
// in-place storage when already contiguous (even with non-zero storage_offset).
Tensor shader_tensor(const Tensor& t) {
  return t.is_contiguous() ? t : t.contiguous();
}

std::pair<id<MTLBuffer>, NSUInteger> mtl_buffer_and_offset(const Tensor& t) {
  const NSUInteger byte_offset =
      static_cast<NSUInteger>(t.storage_offset()) * static_cast<NSUInteger>(t.itemsize());
  void* buf = getMTLBufferFromPointer(t.impl()->storage().data());
  if (!buf && byte_offset == 0) {
    buf = getMTLBufferFromPointer(t.data_ptr());
  }
  if (!buf) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  return {(__bridge id<MTLBuffer>)buf, byte_offset};
}

id<MTLBuffer> mtl_buffer_of(const Tensor& t) {
  return mtl_buffer_and_offset(t).first;
}

id<MTLComputePipelineState> get_cached_opt_pso(const std::string& kernel) {
  thread_local std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  auto it = cache.find(kernel);
  if (it != cache.end()) {
    return it->second;
  }
  id<MTLComputePipelineState> pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  cache.emplace(kernel, pso);
  return pso;
}

// Materializes an optional 0-d float tensor outside `run_serialized` so no
// temporary Tensor is destroyed while holding the stream mutex.
id<MTLBuffer> prepare_optional_float_buffer(const std::optional<Tensor>& t,
                                            Tensor& holder) {
  if (t.has_value() && t->defined()) {
    holder = shader_tensor(*t);
    return mtl_buffer_of(holder);
  }
  return nil;
}

double read_cpu_scalar_lr(const Tensor& lr_cpu, const char* op) {
  switch (lr_cpu.dtype()) {
    case DType::Float32:
      return static_cast<double>(*lr_cpu.data_ptr<float>());
    case DType::Float64:
      return *lr_cpu.data_ptr<double>();
    case DType::Float16:
      return static_cast<double>(static_cast<float>(*lr_cpu.data_ptr<Half>()));
    case DType::BFloat16:
      return static_cast<double>(
          static_cast<float>(*lr_cpu.data_ptr<BFloat16>()));
    default:
      TP_THROW(RuntimeError, op, ": unsupported tensor lr dtype");
  }
}

// Resolves a 0-d / 1-element tensor `lr` without host-device synchronization:
// - CPU tensor lr: reads host scalar directly (zero GPU sync).
// - MPS float32 lr: binds device buffer directly (zero CPU sync, zero copy).
// - MPS float16/bfloat16 lr: casts on GPU to float32 and binds device buffer
//   (zero CPU sync).
void resolve_tensor_lr(const Tensor& lr,
                       const char* op,
                       double& out_scalar_lr,
                       std::optional<Tensor>& out_device_lr) {
  if (lr.numel() != 1) {
    TP_THROW(RuntimeError, op, ": tensor lr must be a scalar");
  }
  if (lr.device().is_cpu()) {
    out_scalar_lr = read_cpu_scalar_lr(lr, op);
    out_device_lr = std::nullopt;
    return;
  }
  if (!lr.device().is_mps()) {
    TP_THROW(RuntimeError, op, ": tensor lr must be on CPU or MPS");
  }
  if (lr.dtype() == DType::Float32) {
    out_scalar_lr = 0.0;
    out_device_lr = shader_tensor(lr);
    return;
  }
  if (lr.dtype() == DType::Float16 || lr.dtype() == DType::BFloat16) {
    out_scalar_lr = 0.0;
    out_device_lr = shader_tensor(lr.to(DType::Float32));
    return;
  }
  if (lr.dtype() == DType::Float64) {
    TP_THROW(RuntimeError,
             op, ": MPS does not support Float64 device tensor lr");
  }
  TP_THROW(RuntimeError, op, ": unsupported tensor lr dtype");
}

float increment_cpu_step(const Tensor& step, const char* op) {
  Tensor& mutable_step = const_cast<Tensor&>(step);
  if (step.dtype() == DType::Float32) {
    float* ptr = mutable_step.data_ptr<float>();
    *ptr += 1.0f;
    return *ptr;
  }
  if (step.dtype() == DType::Float64) {
    double* ptr = mutable_step.data_ptr<double>();
    *ptr += 1.0;
    return static_cast<float>(*ptr);
  }
  TP_THROW(RuntimeError, op, ": CPU state_steps must be float32 or float64");
}

void bind_lr_arg(id<MTLComputeCommandEncoder> encoder,
                 double lr,
                 id<MTLBuffer> lr_buf,
                 unsigned idx) {
  if (lr_buf != nil) {
    [encoder setBuffer:lr_buf offset:0 atIndex:idx];
  } else {
    const float lr_f = static_cast<float>(lr);
    [encoder setBytes:&lr_f length:sizeof(float) atIndex:idx];
  }
}

constexpr int64_t kOptChunkSize = 32768;
constexpr int64_t kOptMaxThreadGroups = 256;
constexpr int64_t kOptMaxTensors = 64;

struct MPSMetadataArguments {
  uint64_t numels[kOptMaxTensors];
  uint32_t threadgroup_to_tensor[kOptMaxThreadGroups];
  uint32_t threadgroup_to_chunk[kOptMaxThreadGroups];
  float host_steps[kOptMaxTensors];
  uint64_t aligned_mask;
};
static_assert(sizeof(MPSMetadataArguments) == 2824,
              "MPSMetadataArguments layout must match FusedOptimizer.metal");

constexpr int64_t kForeachChunkSize = 32768;
constexpr int64_t kForeachMaxTensors = 256;
constexpr int64_t kForeachMaxTGs = 256;

struct ForeachSingleMetadataHost {
  uint64_t numels[kForeachMaxTensors];
  uint32_t threadgroup_to_chunk[kForeachMaxTGs];
  uint16_t threadgroup_to_tensor[kForeachMaxTGs];
  uint64_t aligned_mask[4];
  uint32_t tg_base_offset;
  uint32_t norm_mode;
  float norm_p;
  uint32_t flags;
};
static_assert(sizeof(ForeachSingleMetadataHost) == 3632,
              "ForeachSingleMetadataHost layout must match FusedOptimizer.metal");

struct ClipFinalizeParamsHost {
  uint32_t total_tgs;
  uint32_t norm_mode;
  float norm_p;
  float max_norm;
  uint32_t write_clip_coef;
  uint32_t pad0;
};

struct PerTensorNormFinalizeMetaHost {
  uint32_t starts[kForeachMaxTensors];
  uint32_t ends[kForeachMaxTensors];
  uint32_t norm_mode;
  float norm_p;
  uint32_t out_base;
  uint32_t pad0;
};

struct OptNoGradGuard {
  bool prev;
  OptNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~OptNoGradGuard() {
    GradMode::set_enabled(prev);
  }
};

int opt_float_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    default: return -1;
  }
}

bool is_homogeneous_contiguous_mps_float(const std::vector<Tensor>& tensors,
                                         DType& out_dtype) {
  if (tensors.empty()) {
    return false;
  }
  const Tensor& ref = tensors[0];
  if (!ref.defined() || !ref.device().is_mps() || ref.is_sparse() ||
      !ref.is_contiguous() || opt_float_dtype_slot(ref.dtype()) < 0) {
    return false;
  }
  const Device dev = ref.device();
  const DType dt = ref.dtype();
  for (size_t i = 1; i < tensors.size(); ++i) {
    const Tensor& t = tensors[i];
    if (!t.defined() || t.device() != dev || t.dtype() != dt ||
        t.is_sparse() || !t.is_contiguous()) {
      return false;
    }
  }
  out_dtype = dt;
  return true;
}

bool classify_norm_mode(double p, uint32_t& out_mode) {
  if (p == 2.0) {
    out_mode = 0u;
    return true;
  }
  if (p == 1.0) {
    out_mode = 1u;
    return true;
  }
  if (std::isinf(p) && p > 0.0) {
    out_mode = 2u;
    return true;
  }
  if (p == 0.0) {
    out_mode = 4u;
    return true;
  }
  if (std::isfinite(p) && p > 0.0) {
    out_mode = 3u;
    return true;
  }
  return false;
}

template <typename ExtraBindFn>
void encode_foreach_single_list(
    id<MTLComputeCommandEncoder> computeEncoder,
    id<MTLComputePipelineState> pso,
    const std::vector<Tensor>& tensors,
    uint32_t desired_tptg,
    uint32_t norm_mode,
    float norm_p,
    uint32_t flags,
    MTLResourceUsage usage,
    ExtraBindFn&& bind_extra) {
  [computeEncoder setComputePipelineState:pso];
  const uint32_t max_tptg =
      static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
  const MTLSize tg_size =
      MTLSizeMake(std::min<uint32_t>(max_tptg, desired_tptg), 1, 1);

  GpuAddressTable<kForeachMaxTensors> addressTable(computeEncoder);
  ForeachSingleMetadataHost meta;
  std::memset(&meta, 0, sizeof(meta));
  meta.norm_mode = norm_mode;
  meta.norm_p = norm_p;
  meta.flags = flags;

  int64_t tensor_loc = 0;
  int64_t tg_loc = 0;
  uint32_t tg_base = 0;

  auto bind_slot = [&](size_t tensor_index, int64_t slot) {
    auto [buf, off] = mtl_buffer_and_offset(tensors[tensor_index]);
    addressTable.bind(static_cast<size_t>(slot), buf, off, usage);
    if ((off & 15u) == 0u) {
      meta.aligned_mask[slot >> 6] |= (1ULL << (slot & 63));
    }
  };

  auto reset_batch = [&]() {
    tg_loc = 0;
    addressTable.clear();
    meta.aligned_mask[0] = 0;
    meta.aligned_mask[1] = 0;
    meta.aligned_mask[2] = 0;
    meta.aligned_mask[3] = 0;
  };

  auto flush_batch = [&]() {
    meta.tg_base_offset = tg_base;
    addressTable.bindToEncoder(0, static_cast<size_t>(kForeachMaxTensors));
    [computeEncoder setBytes:&meta length:sizeof(meta) atIndex:1];
    bind_extra(computeEncoder);
    [computeEncoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tg_loc), 1, 1)
                   threadsPerThreadgroup:tg_size];
    tg_base += static_cast<uint32_t>(tg_loc);
  };

  for (size_t i = 0; i < tensors.size(); ++i) {
    const int64_t numel = tensors[i].numel();
    if (numel == 0) {
      continue;
    }
    bind_slot(i, tensor_loc);
    meta.numels[tensor_loc] = static_cast<uint64_t>(numel);
    tensor_loc++;

    const int64_t chunks =
        (numel + kForeachChunkSize - 1) / kForeachChunkSize;
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      meta.threadgroup_to_tensor[tg_loc] =
          static_cast<uint16_t>(tensor_loc - 1);
      meta.threadgroup_to_chunk[tg_loc] = static_cast<uint32_t>(chunk);
      tg_loc++;

      const bool tensor_full =
          (tensor_loc == kForeachMaxTensors) && (chunk == chunks - 1);
      const bool blocks_full = (tg_loc == kForeachMaxTGs);
      if (tensor_full || blocks_full) {
        const uint64_t carried_numel = meta.numels[tensor_loc - 1];
        flush_batch();
        reset_batch();
        if (chunk == chunks - 1) {
          tensor_loc = 0;
        } else {
          meta.numels[0] = carried_numel;
          bind_slot(i, 0);
          tensor_loc = 1;
        }
      }
    }
  }
  if (tg_loc != 0) {
    flush_batch();
  }
}

// Single-parameter fused Adam / AdamW dispatch (device-side `state_steps` & `lr`).
void dispatch_fused_adam_single(
    id<MTLComputeCommandEncoder> computeEncoder,
    const std::string& dtype,
    const Tensor& param,
    const Tensor& grad,
    const Tensor& exp_avg,
    const Tensor& exp_avg_sq,
    const Tensor& max_exp_avg_sq,
    const Tensor& state_steps,
    bool amsgrad,
    bool adamw,
    double lr,
    id<MTLBuffer> lr_buf,
    double beta1,
    double beta2,
    double weight_decay,
    double eps,
    bool maximize,
    id<MTLBuffer> grad_scale_buf,
    id<MTLBuffer> found_inf_buf) {
  if (param.numel() == 0) {
    return;
  }
  const std::string kernel =
      (amsgrad ? (adamw ? "fused_adamw_amsgrad_" : "fused_adam_amsgrad_")
               : (adamw ? "fused_adamw_" : "fused_adam_")) +
      dtype + "_float";
  id<MTLComputePipelineState> PSO = get_cached_opt_pso(kernel);
  [computeEncoder setComputePipelineState:PSO];
  unsigned idx = 0;
  auto [p_buf, p_off] = mtl_buffer_and_offset(param);
  auto [g_buf, g_off] = mtl_buffer_and_offset(grad);
  auto [ea_buf, ea_off] = mtl_buffer_and_offset(exp_avg);
  auto [es_buf, es_off] = mtl_buffer_and_offset(exp_avg_sq);
  [computeEncoder setBuffer:p_buf offset:p_off atIndex:idx++];
  [computeEncoder setBuffer:g_buf offset:g_off atIndex:idx++];
  [computeEncoder setBuffer:ea_buf offset:ea_off atIndex:idx++];
  [computeEncoder setBuffer:es_buf offset:es_off atIndex:idx++];
  if (amsgrad) {
    auto [me_buf, me_off] = mtl_buffer_and_offset(max_exp_avg_sq);
    [computeEncoder setBuffer:me_buf offset:me_off atIndex:idx++];
  }
  auto [st_buf, st_off] = mtl_buffer_and_offset(state_steps);
  [computeEncoder setBuffer:st_buf offset:st_off atIndex:idx++];
  bind_lr_arg(computeEncoder, lr, lr_buf, idx++);
  const float beta1_f = static_cast<float>(beta1);
  const float beta2_f = static_cast<float>(beta2);
  const float wd_f = static_cast<float>(weight_decay);
  const float eps_f = static_cast<float>(eps);
  const uint8_t max_f = maximize ? 1 : 0;
  [computeEncoder setBytes:&beta1_f length:sizeof(float) atIndex:idx++];
  [computeEncoder setBytes:&beta2_f length:sizeof(float) atIndex:idx++];
  [computeEncoder setBytes:&wd_f length:sizeof(float) atIndex:idx++];
  [computeEncoder setBytes:&eps_f length:sizeof(float) atIndex:idx++];
  [computeEncoder setBytes:&max_f length:sizeof(uint8_t) atIndex:idx++];
  [computeEncoder setBuffer:grad_scale_buf offset:0 atIndex:idx++];
  [computeEncoder setBuffer:found_inf_buf offset:0 atIndex:idx++];
  mtl_dispatch1DJob(computeEncoder, PSO,
                    static_cast<NSUInteger>(param.numel()));
}

// Multi-tensor (foreach) fused Adam / AdamW dispatch using zero-allocation
// direct Metal 3+/4 `gpuAddress` tables (`GpuAddressTable<384>` via `setBytes:`)
// and inline `host_steps` inside `MPSMetadataArguments` (zero per-step buffer
// allocation for CPU state_steps).
void dispatch_fused_adam_multi(
    id<MTLComputeCommandEncoder> computeEncoder,
    const std::vector<Tensor>& params,
    const std::vector<Tensor>& grads,
    const std::vector<Tensor>& exp_avgs,
    const std::vector<Tensor>& exp_avg_sqs,
    const std::vector<Tensor>& max_exp_avg_sqs,
    const std::vector<Tensor>& state_steps,
    const std::vector<float>& host_steps,
    bool amsgrad,
    bool adamw,
    double lr,
    id<MTLBuffer> lr_buf,
    double beta1,
    double beta2,
    double weight_decay,
    double eps,
    bool maximize,
    id<MTLBuffer> grad_scale_buf,
    id<MTLBuffer> found_inf_buf) {
  constexpr int64_t kChunkSize = kOptChunkSize;
  constexpr int64_t kMaxThreadGroups = kOptMaxThreadGroups;
  constexpr int64_t kMaxTensors = kOptMaxTensors;
  constexpr int64_t kThreadGroupSize = 512;
  const int64_t depth = amsgrad ? 5 : 4;
  const size_t slot_count = static_cast<size_t>((depth + 1) * kMaxTensors);
  const size_t num_tensors = params.size();
  const bool use_host_steps = !host_steps.empty();
  if (num_tensors == 0) {
    return;
  }

  const std::string dtype = scalarToMetalTypeString(params[0].dtype());
  const std::string kernel =
      (amsgrad
           ? (adamw ? "fused_adamw_amsgrad_multi_"
                    : "fused_adam_amsgrad_multi_")
           : (adamw ? "fused_adamw_multi_" : "fused_adam_multi_")) +
      dtype + "_float";
  id<MTLComputePipelineState> PSO = get_cached_opt_pso(kernel);
  [computeEncoder setComputePipelineState:PSO];
  const uint32_t maxThreadsPerGroup = [PSO maxTotalThreadsPerThreadgroup];
  const MTLSize threadGroupSize = MTLSizeMake(
      std::min<uint32_t>(maxThreadsPerGroup, kThreadGroupSize), 1, 1);

  GpuAddressTable<384> addressTable(computeEncoder);
  int64_t tensor_loc = 0;
  int64_t threadgroup_loc = 0;
  MPSMetadataArguments metadata_arguments;
  std::memset(&metadata_arguments, 0, sizeof(metadata_arguments));

  const float beta1_f = static_cast<float>(beta1);
  const float beta2_f = static_cast<float>(beta2);
  const float wd_f = static_cast<float>(weight_decay);
  const float eps_f = static_cast<float>(eps);
  const uint8_t max_f = maximize ? 1 : 0;

  auto bind_tensor_slots = [&](size_t tensor_index, int64_t slot) {
    bool all_aligned16 = true;
    for (int64_t d = 0; d < depth; ++d) {
      const Tensor* t = nullptr;
      if (d == 0) t = &params[tensor_index];
      else if (d == 1) t = &grads[tensor_index];
      else if (d == 2) t = &exp_avgs[tensor_index];
      else if (d == 3) t = &exp_avg_sqs[tensor_index];
      else t = &max_exp_avg_sqs[tensor_index];
      auto [buf, off] = mtl_buffer_and_offset(*t);
      if ((off & 15u) != 0u) {
        all_aligned16 = false;
      }
      addressTable.bind(static_cast<size_t>(d * kMaxTensors + slot), buf, off);
    }
    if (all_aligned16) {
      metadata_arguments.aligned_mask |= (1ULL << slot);
    }
    if (use_host_steps) {
      addressTable.bind(static_cast<size_t>(depth * kMaxTensors + slot), nil, 0);
      metadata_arguments.host_steps[slot] = host_steps[tensor_index];
    } else {
      auto [st_buf, st_off] = mtl_buffer_and_offset(state_steps[tensor_index]);
      addressTable.bind(static_cast<size_t>(depth * kMaxTensors + slot),
                        st_buf, st_off);
    }
  };

  auto flush_batch = [&]() {
    addressTable.bindToEncoder(0, slot_count);
    [computeEncoder setBytes:&metadata_arguments
                      length:sizeof(MPSMetadataArguments)
                     atIndex:1];
    bind_lr_arg(computeEncoder, lr, lr_buf, 2);
    [computeEncoder setBytes:&beta1_f length:sizeof(float) atIndex:3];
    [computeEncoder setBytes:&beta2_f length:sizeof(float) atIndex:4];
    [computeEncoder setBytes:&wd_f length:sizeof(float) atIndex:5];
    [computeEncoder setBytes:&eps_f length:sizeof(float) atIndex:6];
    [computeEncoder setBytes:&max_f length:sizeof(uint8_t) atIndex:7];
    [computeEncoder setBuffer:grad_scale_buf offset:0 atIndex:8];
    [computeEncoder setBuffer:found_inf_buf offset:0 atIndex:9];
    [computeEncoder dispatchThreadgroups:MTLSizeMake(threadgroup_loc, 1, 1)
                   threadsPerThreadgroup:threadGroupSize];
  };

  for (size_t tensor_index = 0; tensor_index < num_tensors; ++tensor_index) {
    const int64_t numel = params[tensor_index].numel();
    if (numel == 0) {
      continue;
    }
    bind_tensor_slots(tensor_index, tensor_loc);
    metadata_arguments.numels[tensor_loc] = static_cast<uint64_t>(numel);
    tensor_loc++;

    const int64_t chunks = numel / kChunkSize + (numel % kChunkSize != 0);
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      metadata_arguments.threadgroup_to_tensor[threadgroup_loc] =
          static_cast<uint32_t>(tensor_loc - 1);
      metadata_arguments.threadgroup_to_chunk[threadgroup_loc] =
          static_cast<uint32_t>(chunk);
      threadgroup_loc++;

      const bool tensor_full =
          (tensor_loc == kMaxTensors) && (chunk == chunks - 1);
      const bool blocks_full = (threadgroup_loc == kMaxThreadGroups);

      if (tensor_full || blocks_full) {
        const uint64_t carried_numels =
            metadata_arguments.numels[tensor_loc - 1];
        flush_batch();
        threadgroup_loc = 0;
        addressTable.clear();
        metadata_arguments.aligned_mask = 0;
        if (chunk == chunks - 1) {
          tensor_loc = 0;
        } else {
          metadata_arguments.numels[0] = carried_numels;
          bind_tensor_slots(tensor_index, 0);
          tensor_loc = 1;
        }
      }
    }
  }

  if (threadgroup_loc != 0) {
    flush_batch();
  }
}

// Multi-tensor (foreach) fused SGD dispatch using zero-allocation direct
// Metal 3+/4 `gpuAddress` tables (`GpuAddressTable<192>` via `setBytes:`) and
// optional device-resident scalar `lr`.
void dispatch_fused_sgd_multi(
    id<MTLComputeCommandEncoder> computeEncoder,
    const std::vector<Tensor>& params,
    const std::vector<Tensor>& grads,
    const std::vector<Tensor>& momentum_buffers,
    bool momentum,
    double weight_decay,
    double lr,
    id<MTLBuffer> lr_buf,
    double momentum_coeff,
    double dampening,
    bool nesterov,
    bool maximize,
    bool is_first_step,
    id<MTLBuffer> grad_scale_buf,
    id<MTLBuffer> found_inf_buf) {
  constexpr int64_t kChunkSize = kOptChunkSize;
  constexpr int64_t kMaxThreadGroups = kOptMaxThreadGroups;
  constexpr int64_t kMaxTensors = kOptMaxTensors;
  constexpr int64_t kThreadGroupSize = 512;
  const int64_t depth = momentum ? 3 : 2;
  const size_t slot_count = static_cast<size_t>(depth * kMaxTensors);
  const size_t num_tensors = params.size();
  if (num_tensors == 0) {
    return;
  }

  const std::string dtype = scalarToMetalTypeString(params[0].dtype());
  const std::string kernel =
      (momentum ? "fused_sgd_momentum_" : "fused_sgd_") + dtype;
  id<MTLComputePipelineState> PSO = get_cached_opt_pso(kernel);
  [computeEncoder setComputePipelineState:PSO];
  const uint32_t maxThreadsPerGroup = [PSO maxTotalThreadsPerThreadgroup];
  const MTLSize threadGroupSize = MTLSizeMake(
      std::min<uint32_t>(maxThreadsPerGroup, kThreadGroupSize), 1, 1);

  GpuAddressTable<192> addressTable(computeEncoder);
  int64_t tensor_loc = 0;
  int64_t threadgroup_loc = 0;
  MPSMetadataArguments metadata_arguments;
  std::memset(&metadata_arguments, 0, sizeof(metadata_arguments));

  const float wd_f = static_cast<float>(weight_decay);
  const float mom_f = static_cast<float>(momentum_coeff);
  const float damp_f = static_cast<float>(dampening);
  const uint8_t nest_f = nesterov ? 1 : 0;
  const uint8_t max_f = maximize ? 1 : 0;
  const uint8_t first_f = is_first_step ? 1 : 0;

  auto bind_tensor_slots = [&](size_t tensor_index, int64_t slot) {
    bool all_aligned16 = true;
    for (int64_t d = 0; d < depth; ++d) {
      const Tensor* t = (d == 0)   ? &params[tensor_index]
                        : (d == 1) ? &grads[tensor_index]
                                   : &momentum_buffers[tensor_index];
      auto [buf, off] = mtl_buffer_and_offset(*t);
      if ((off & 15u) != 0u) {
        all_aligned16 = false;
      }
      addressTable.bind(static_cast<size_t>(d * kMaxTensors + slot), buf, off);
    }
    if (all_aligned16) {
      metadata_arguments.aligned_mask |= (1ULL << slot);
    }
  };

  auto flush_batch = [&]() {
    addressTable.bindToEncoder(0, slot_count);
    [computeEncoder setBytes:&metadata_arguments
                      length:sizeof(MPSMetadataArguments)
                     atIndex:1];
    [computeEncoder setBytes:&wd_f length:sizeof(float) atIndex:2];
    unsigned idx = 3;
    if (momentum) {
      [computeEncoder setBytes:&mom_f length:sizeof(float) atIndex:idx++];
    }
    bind_lr_arg(computeEncoder, lr, lr_buf, idx++);
    if (momentum) {
      [computeEncoder setBytes:&damp_f length:sizeof(float) atIndex:idx++];
      [computeEncoder setBytes:&nest_f length:sizeof(uint8_t) atIndex:idx++];
      [computeEncoder setBytes:&max_f length:sizeof(uint8_t) atIndex:idx++];
      [computeEncoder setBytes:&first_f length:sizeof(uint8_t) atIndex:idx++];
    } else {
      [computeEncoder setBytes:&max_f length:sizeof(uint8_t) atIndex:idx++];
    }
    [computeEncoder setBuffer:grad_scale_buf offset:0 atIndex:idx++];
    [computeEncoder setBuffer:found_inf_buf offset:0 atIndex:idx++];
    [computeEncoder dispatchThreadgroups:MTLSizeMake(threadgroup_loc, 1, 1)
                   threadsPerThreadgroup:threadGroupSize];
  };

  for (size_t tensor_index = 0; tensor_index < num_tensors; ++tensor_index) {
    const int64_t numel = params[tensor_index].numel();
    if (numel == 0) {
      continue;
    }
    bind_tensor_slots(tensor_index, tensor_loc);
    metadata_arguments.numels[tensor_loc] = static_cast<uint64_t>(numel);
    tensor_loc++;

    const int64_t chunks = numel / kChunkSize + (numel % kChunkSize != 0);
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
      metadata_arguments.threadgroup_to_tensor[threadgroup_loc] =
          static_cast<uint32_t>(tensor_loc - 1);
      metadata_arguments.threadgroup_to_chunk[threadgroup_loc] =
          static_cast<uint32_t>(chunk);
      threadgroup_loc++;

      const bool tensor_full =
          (tensor_loc == kMaxTensors) && (chunk == chunks - 1);
      const bool blocks_full = (threadgroup_loc == kMaxThreadGroups);

      if (tensor_full || blocks_full) {
        const uint64_t carried_numels =
            metadata_arguments.numels[tensor_loc - 1];
        flush_batch();
        threadgroup_loc = 0;
        addressTable.clear();
        metadata_arguments.aligned_mask = 0;
        if (chunk == chunks - 1) {
          tensor_loc = 0;
        } else {
          metadata_arguments.numels[0] = carried_numels;
          bind_tensor_slots(tensor_index, 0);
          tensor_loc = 1;
        }
      }
    }
  }

  if (threadgroup_loc != 0) {
    flush_batch();
  }
}

void fused_adam_impl(std::vector<Tensor> params,
                     const std::vector<Tensor>& grads,
                     const std::vector<Tensor>& exp_avgs,
                     const std::vector<Tensor>& exp_avg_sqs,
                     const std::vector<Tensor>& max_exp_avg_sqs,
                     const std::vector<Tensor>& state_steps,
                     double lr,
                     const std::optional<Tensor>& lr_tensor,
                     double beta1,
                     double beta2,
                     double weight_decay,
                     double eps,
                     bool amsgrad,
                     bool maximize,
                     bool adamw,
                     const std::optional<Tensor>& grad_scale,
                     const std::optional<Tensor>& found_inf) {
  const char* op = adamw ? "_fused_adamw_" : "_fused_adam_";
  const size_t n = params.size();
  if (n == 0) {
    return;
  }
  if (grads.size() != n || exp_avgs.size() != n || exp_avg_sqs.size() != n ||
      state_steps.size() != n || (amsgrad && max_exp_avg_sqs.size() != n)) {
    TP_THROW(ValueError, op, ": parameter list sizes mismatch");
  }
  const bool cpu_steps =
      state_steps[0].defined() && state_steps[0].device().is_cpu();
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(params[i], op);
    is_mps_tensor(grads[i], op);
    is_mps_tensor(exp_avgs[i], op);
    is_mps_tensor(exp_avg_sqs[i], op);
    if (amsgrad) {
      is_mps_tensor(max_exp_avg_sqs[i], op);
    }
    if (cpu_steps) {
      if (!state_steps[i].defined() || !state_steps[i].device().is_cpu() ||
          state_steps[i].numel() != 1) {
        TP_THROW(RuntimeError,
                 op, ": CPU state_steps must all be 1-element CPU tensors");
      }
    } else {
      is_mps_tensor(state_steps[i], op);
    }
  }

  std::vector<Tensor> p_nz, g_nz, ea_nz, es_nz, me_nz, st_nz;
  std::vector<float> host_step_vals;
  p_nz.reserve(n);
  g_nz.reserve(n);
  ea_nz.reserve(n);
  es_nz.reserve(n);
  if (amsgrad) me_nz.reserve(n);
  if (cpu_steps) host_step_vals.reserve(n);
  else st_nz.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (params[i].numel() == 0) {
      continue;
    }
    p_nz.push_back(shader_tensor(params[i]));
    g_nz.push_back(shader_tensor(grads[i]));
    ea_nz.push_back(shader_tensor(exp_avgs[i]));
    es_nz.push_back(shader_tensor(exp_avg_sqs[i]));
    if (amsgrad) {
      me_nz.push_back(shader_tensor(max_exp_avg_sqs[i]));
    }
    if (cpu_steps) {
      // Match the CUDA host-step contract: increment CPU scalar steps in place
      // here and pack the resulting values inline via setBytes (zero GPU alloc).
      host_step_vals.push_back(increment_cpu_step(state_steps[i], op));
    } else {
      st_nz.push_back(shader_tensor(state_steps[i]));
    }
  }
  if (p_nz.empty()) {
    return;
  }
  const std::string dtype = scalarToMetalTypeString(p_nz[0].dtype());
  if (dtype != "float" && dtype != "half" && dtype != "bfloat") {
    TP_THROW(RuntimeError,
             op, ": MPS fused optimizer supports float32/float16/bfloat16");
  }

  id<MTLBuffer> lr_buf = nil;
  Tensor lr_holder;
  if (lr_tensor.has_value() && lr_tensor->defined()) {
    lr_holder = shader_tensor(*lr_tensor);
    lr_buf = mtl_buffer_of(lr_holder);
  }
  Tensor grad_scale_holder;
  Tensor found_inf_holder;
  id<MTLBuffer> grad_scale_buf =
      prepare_optional_float_buffer(grad_scale, grad_scale_holder);
  id<MTLBuffer> found_inf_buf =
      prepare_optional_float_buffer(found_inf, found_inf_holder);

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      if (cpu_steps || p_nz.size() > 1) {
        dispatch_fused_adam_multi(
            computeEncoder, p_nz, g_nz, ea_nz, es_nz, me_nz, st_nz,
            host_step_vals, amsgrad, adamw, lr, lr_buf, beta1, beta2,
            weight_decay, eps, maximize, grad_scale_buf, found_inf_buf);
      } else {
        dispatch_fused_adam_single(
            computeEncoder, dtype, p_nz[0], g_nz[0], ea_nz[0], es_nz[0],
            amsgrad ? me_nz[0] : Tensor(), st_nz[0], amsgrad, adamw, lr,
            lr_buf, beta1, beta2, weight_decay, eps, maximize, grad_scale_buf,
            found_inf_buf);
      }
    }
  });
}

void fused_adam_mps(std::vector<Tensor> params,
                    std::vector<Tensor> grads,
                    std::vector<Tensor> exp_avgs,
                    std::vector<Tensor> exp_avg_sqs,
                    std::vector<Tensor> max_exp_avg_sqs,
                    const std::vector<Tensor>& state_steps,
                    double lr,
                    double beta1,
                    double beta2,
                    double weight_decay,
                    double eps,
                    bool amsgrad,
                    bool maximize,
                    const std::optional<Tensor>& grad_scale,
                    const std::optional<Tensor>& found_inf,
                    bool exact) {
  (void)exact;
  fused_adam_impl(std::move(params), grads, exp_avgs, exp_avg_sqs,
                  max_exp_avg_sqs, state_steps, lr, std::nullopt, beta1, beta2,
                  weight_decay, eps, amsgrad, maximize, false, grad_scale,
                  found_inf);
}

void fused_adamw_mps(std::vector<Tensor> params,
                     std::vector<Tensor> grads,
                     std::vector<Tensor> exp_avgs,
                     std::vector<Tensor> exp_avg_sqs,
                     std::vector<Tensor> max_exp_avg_sqs,
                     const std::vector<Tensor>& state_steps,
                     double lr,
                     double beta1,
                     double beta2,
                     double weight_decay,
                     double eps,
                     bool amsgrad,
                     bool maximize,
                     const std::optional<Tensor>& grad_scale,
                     const std::optional<Tensor>& found_inf,
                     bool exact) {
  (void)exact;
  fused_adam_impl(std::move(params), grads, exp_avgs, exp_avg_sqs,
                  max_exp_avg_sqs, state_steps, lr, std::nullopt, beta1, beta2,
                  weight_decay, eps, amsgrad, maximize, true, grad_scale,
                  found_inf);
}

void fused_adam_tensor_lr_mps(std::vector<Tensor> params,
                              std::vector<Tensor> grads,
                              std::vector<Tensor> exp_avgs,
                              std::vector<Tensor> exp_avg_sqs,
                              std::vector<Tensor> max_exp_avg_sqs,
                              const std::vector<Tensor>& state_steps,
                              const Tensor& lr,
                              double beta1,
                              double beta2,
                              double weight_decay,
                              double eps,
                              bool amsgrad,
                              bool maximize,
                              const std::optional<Tensor>& grad_scale,
                              const std::optional<Tensor>& found_inf,
                              bool exact) {
  (void)exact;
  double scalar_lr = 0.0;
  std::optional<Tensor> device_lr;
  resolve_tensor_lr(lr, "_fused_adam_.tensor_lr", scalar_lr, device_lr);
  fused_adam_impl(std::move(params), grads, exp_avgs, exp_avg_sqs,
                  max_exp_avg_sqs, state_steps, scalar_lr, device_lr, beta1,
                  beta2, weight_decay, eps, amsgrad, maximize, false,
                  grad_scale, found_inf);
}

void fused_adamw_tensor_lr_mps(std::vector<Tensor> params,
                               std::vector<Tensor> grads,
                               std::vector<Tensor> exp_avgs,
                               std::vector<Tensor> exp_avg_sqs,
                               std::vector<Tensor> max_exp_avg_sqs,
                               const std::vector<Tensor>& state_steps,
                               const Tensor& lr,
                               double beta1,
                               double beta2,
                               double weight_decay,
                               double eps,
                               bool amsgrad,
                               bool maximize,
                               const std::optional<Tensor>& grad_scale,
                               const std::optional<Tensor>& found_inf,
                               bool exact) {
  (void)exact;
  double scalar_lr = 0.0;
  std::optional<Tensor> device_lr;
  resolve_tensor_lr(lr, "_fused_adamw_.tensor_lr", scalar_lr, device_lr);
  fused_adam_impl(std::move(params), grads, exp_avgs, exp_avg_sqs,
                  max_exp_avg_sqs, state_steps, scalar_lr, device_lr, beta1,
                  beta2, weight_decay, eps, amsgrad, maximize, true,
                  grad_scale, found_inf);
}

void fused_sgd_impl(std::vector<Tensor> params,
                    const std::vector<Tensor>& grads,
                    const std::vector<Tensor>& momentum_buffers,
                    double weight_decay,
                    double momentum,
                    double lr,
                    const std::optional<Tensor>& lr_tensor,
                    double dampening,
                    bool nesterov,
                    bool maximize,
                    bool is_first_step,
                    const std::optional<Tensor>& grad_scale,
                    const std::optional<Tensor>& found_inf) {
  const char* op = "_fused_sgd_";
  const size_t n = params.size();
  if (n == 0) {
    return;
  }
  if (grads.size() != n) {
    TP_THROW(ValueError, op, ": parameter and gradient list sizes mismatch");
  }
  if (!momentum_buffers.empty() && momentum_buffers.size() != n) {
    TP_THROW(ValueError, op, ": momentum buffer list size mismatch");
  }
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(params[i], op);
    is_mps_tensor(grads[i], op);
  }
  for (size_t i = 0; i < momentum_buffers.size(); ++i) {
    is_mps_tensor(momentum_buffers[i], op);
  }

  const bool use_momentum = !momentum_buffers.empty();
  if (use_momentum && momentum <= 0) {
    TP_THROW(RuntimeError,
             op, ": momentum must be > 0 when momentum buffers are provided");
  }
  if (!use_momentum && momentum != 0) {
    TP_THROW(RuntimeError,
             op, ": momentum must be 0 when momentum buffers are empty");
  }

  std::vector<Tensor> p_nz, g_nz, m_nz;
  p_nz.reserve(n);
  g_nz.reserve(n);
  if (use_momentum) m_nz.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (params[i].numel() == 0) {
      continue;
    }
    p_nz.push_back(shader_tensor(params[i]));
    g_nz.push_back(shader_tensor(grads[i]));
    if (use_momentum) {
      m_nz.push_back(shader_tensor(momentum_buffers[i]));
    }
  }
  if (p_nz.empty()) {
    return;
  }
  const std::string dtype = scalarToMetalTypeString(p_nz[0].dtype());
  if (dtype != "float" && dtype != "half" && dtype != "bfloat") {
    TP_THROW(RuntimeError,
             op, ": MPS fused SGD supports float32/float16/bfloat16");
  }

  id<MTLBuffer> lr_buf = nil;
  Tensor lr_holder;
  if (lr_tensor.has_value() && lr_tensor->defined()) {
    lr_holder = shader_tensor(*lr_tensor);
    lr_buf = mtl_buffer_of(lr_holder);
  }
  Tensor grad_scale_holder;
  Tensor found_inf_holder;
  id<MTLBuffer> grad_scale_buf =
      prepare_optional_float_buffer(grad_scale, grad_scale_holder);
  id<MTLBuffer> found_inf_buf =
      prepare_optional_float_buffer(found_inf, found_inf_holder);

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      dispatch_fused_sgd_multi(computeEncoder, p_nz, g_nz, m_nz, use_momentum,
                               weight_decay, lr, lr_buf, momentum, dampening,
                               nesterov, maximize, is_first_step,
                               grad_scale_buf, found_inf_buf);
    }
  });
}

void fused_sgd_mps(std::vector<Tensor> params,
                   std::vector<Tensor> grads,
                   std::vector<Tensor> momentum_buffers,
                   double weight_decay,
                   double momentum,
                   double lr,
                   double dampening,
                   bool nesterov,
                   bool maximize,
                   bool is_first_step,
                   const std::optional<Tensor>& grad_scale,
                   const std::optional<Tensor>& found_inf) {
  fused_sgd_impl(std::move(params), std::move(grads),
                 std::move(momentum_buffers), weight_decay, momentum, lr,
                 std::nullopt, dampening, nesterov, maximize, is_first_step,
                 grad_scale, found_inf);
}

void fused_sgd_tensor_lr_mps(std::vector<Tensor> params,
                             std::vector<Tensor> grads,
                             std::vector<Tensor> momentum_buffers,
                             double weight_decay,
                             double momentum,
                             const Tensor& lr,
                             double dampening,
                             bool nesterov,
                             bool maximize,
                             bool is_first_step,
                             const std::optional<Tensor>& grad_scale,
                             const std::optional<Tensor>& found_inf) {
  double scalar_lr = 0.0;
  std::optional<Tensor> device_lr;
  resolve_tensor_lr(lr, "_fused_sgd_.tensor_lr", scalar_lr, device_lr);
  fused_sgd_impl(std::move(params), std::move(grads),
                 std::move(momentum_buffers), weight_decay, momentum,
                 scalar_lr, device_lr, dampening, nesterov, maximize,
                 is_first_step, grad_scale, found_inf);
}

// Shared core for zero-sync single-encoder MPS total_norm & clip_grad_norm_.
std::optional<Tensor> mps_grad_norm_and_clip_core(
    const std::vector<Tensor>& grads,
    double max_norm,
    double norm_type,
    bool apply_clip) {
  OptNoGradGuard no_grad;
  DType dt = DType::Undefined;
  if (!is_homogeneous_contiguous_mps_float(grads, dt)) {
    return std::nullopt;
  }
  uint32_t norm_mode = 0u;
  if (!classify_norm_mode(norm_type, norm_mode)) {
    return std::nullopt;
  }
  const Device dev = grads[0].device();
  int64_t total_tgs = 0;
  for (const Tensor& g : grads) {
    const int64_t numel = g.numel();
    if (numel > 0) {
      total_tgs += (numel + kForeachChunkSize - 1) / kForeachChunkSize;
    }
  }
  if (total_tgs == 0) {
    return Tensor::zeros({}, dt, dev);
  }

  const std::string dt_str = scalarToMetalTypeString(dt);
  id<MTLComputePipelineState> part_pso =
      get_cached_opt_pso("foreach_norm_partials_" + dt_str);
  id<MTLComputePipelineState> fin_pso =
      get_cached_opt_pso("clip_grad_norm_finalize_" + dt_str);
  id<MTLComputePipelineState> mul_pso =
      apply_clip ? get_cached_opt_pso("foreach_mul_dev_scalar_" + dt_str) : nil;

  Tensor partials = Tensor::empty({total_tgs}, DType::Float32, dev);
  Tensor total_norm_out = Tensor::empty({}, dt, dev);
  Tensor clip_coef_out =
      apply_clip ? Tensor::empty({1}, DType::Float32, dev)
                 : Tensor::empty({1}, DType::Float32, dev);

  const auto part_bo = mtl_buffer_and_offset(partials);
  id<MTLBuffer> part_buf = part_bo.first;
  const NSUInteger part_off = part_bo.second;
  const auto tn_bo = mtl_buffer_and_offset(total_norm_out);
  id<MTLBuffer> tn_buf = tn_bo.first;
  const NSUInteger tn_off = tn_bo.second;
  const auto cc_bo = mtl_buffer_and_offset(clip_coef_out);
  id<MTLBuffer> cc_buf = cc_bo.first;
  const NSUInteger cc_off = cc_bo.second;

  const float norm_p_f =
      (norm_mode == 3u) ? static_cast<float>(norm_type) : 2.0f;
  ClipFinalizeParamsHost fin_params{
      static_cast<uint32_t>(total_tgs),
      norm_mode,
      norm_p_f,
      static_cast<float>(max_norm),
      apply_clip ? 1u : 0u,
      0u};
  const uint32_t fin_tptg = std::min<uint32_t>(
      256u, static_cast<uint32_t>([fin_pso maxTotalThreadsPerThreadgroup]));

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      // Pass 1: Multi-tensor chunk partial norm accumulation.
      encode_foreach_single_list(
          computeEncoder, part_pso, grads, /*desired_tptg=*/256u, norm_mode,
          norm_p_f, /*flags=*/0u, MTLResourceUsageRead,
          [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:part_buf offset:part_off atIndex:2];
          });

      // Pass 2: Single-threadgroup final reduction -> total_norm & clip_coef.
      [computeEncoder setComputePipelineState:fin_pso];
      [computeEncoder setBuffer:part_buf offset:part_off atIndex:0];
      [computeEncoder setBuffer:tn_buf offset:tn_off atIndex:1];
      [computeEncoder setBuffer:cc_buf offset:cc_off atIndex:2];
      [computeEncoder setBytes:&fin_params length:sizeof(fin_params) atIndex:3];
      [computeEncoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(fin_tptg, 1, 1)];

      // Pass 3: Multi-tensor in-place scaling (GPU early-exits when coef == 1).
      if (apply_clip) {
        encode_foreach_single_list(
            computeEncoder, mul_pso, grads, /*desired_tptg=*/512u, 0u, 0.0f,
            /*flags=*/1u, MTLResourceUsageRead | MTLResourceUsageWrite,
            [&](id<MTLComputeCommandEncoder> enc) {
              [enc setBuffer:cc_buf offset:cc_off atIndex:2];
            });
      }
    }
  });
  return total_norm_out;
}

void foreach_zero_inplace_mps(std::vector<Tensor> self) {
  OptNoGradGuard no_grad;
  if (self.empty()) {
    return;
  }
  DType dt = DType::Undefined;
  if (is_homogeneous_contiguous_mps_float(self, dt)) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    id<MTLComputePipelineState> pso =
        get_cached_opt_pso("foreach_zero_multi_" + dt_str);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        encode_foreach_single_list(
            enc, pso, self, /*desired_tptg=*/512u, 0u, 0.0f, 0u,
            MTLResourceUsageWrite, [](id<MTLComputeCommandEncoder>) {});
      }
    });
    return;
  }
  for (Tensor& t : self) {
    t.zero_();
  }
}

void foreach_mul_scalar_inplace_mps(std::vector<Tensor> self, Scalar scalar) {
  OptNoGradGuard no_grad;
  if (self.empty()) {
    return;
  }
  DType dt = DType::Undefined;
  if (is_homogeneous_contiguous_mps_float(self, dt)) {
    const float scale_f = static_cast<float>(scalar.toDouble());
    const std::string dt_str = scalarToMetalTypeString(dt);
    id<MTLComputePipelineState> pso =
        get_cached_opt_pso("foreach_mul_host_scalar_" + dt_str);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        encode_foreach_single_list(
            enc, pso, self, /*desired_tptg=*/512u, 0u, 0.0f, 0u,
            MTLResourceUsageRead | MTLResourceUsageWrite,
            [&](id<MTLComputeCommandEncoder> ce) {
              [ce setBytes:&scale_f length:sizeof(float) atIndex:2];
            });
      }
    });
    return;
  }
  for (Tensor& t : self) {
    t.mul_(scalar);
  }
}

void foreach_mul_tensor_inplace_mps(std::vector<Tensor> self,
                                    const Tensor& other) {
  OptNoGradGuard no_grad;
  TP_CHECK(other.dim() == 0 && other.numel() == 1,
           "_foreach_mul_: scalar tensor expected to be 0 dim with 1 element");
  if (self.empty()) {
    return;
  }
  DType dt = DType::Undefined;
  if (is_homogeneous_contiguous_mps_float(self, dt)) {
    if (other.device().is_cpu()) {
      const float scale_f =
          static_cast<float>(read_cpu_scalar_lr(other, "_foreach_mul_"));
      const std::string dt_str = scalarToMetalTypeString(dt);
      id<MTLComputePipelineState> pso =
          get_cached_opt_pso("foreach_mul_host_scalar_" + dt_str);
      MPSStream* mpsStream = getCurrentMPSStream();
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
          encode_foreach_single_list(
              enc, pso, self, /*desired_tptg=*/512u, 0u, 0.0f, 0u,
              MTLResourceUsageRead | MTLResourceUsageWrite,
              [&](id<MTLComputeCommandEncoder> ce) {
                [ce setBytes:&scale_f length:sizeof(float) atIndex:2];
              });
        }
      });
      return;
    }
    if (other.device().is_mps() && opt_float_dtype_slot(other.dtype()) >= 0) {
      Tensor scale_f32 = (other.dtype() == DType::Float32)
                             ? shader_tensor(other)
                             : shader_tensor(other.to(DType::Float32));
      const auto s_bo = mtl_buffer_and_offset(scale_f32);
      id<MTLBuffer> s_buf = s_bo.first;
      const NSUInteger s_off = s_bo.second;
      const std::string dt_str = scalarToMetalTypeString(dt);
      id<MTLComputePipelineState> pso =
          get_cached_opt_pso("foreach_mul_dev_scalar_" + dt_str);
      MPSStream* mpsStream = getCurrentMPSStream();
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
          encode_foreach_single_list(
              enc, pso, self, /*desired_tptg=*/512u, 0u, 0.0f, /*flags=*/0u,
              MTLResourceUsageRead | MTLResourceUsageWrite,
              [&](id<MTLComputeCommandEncoder> ce) {
                [ce setBuffer:s_buf offset:s_off atIndex:2];
              });
        }
      });
      return;
    }
  }
  for (Tensor& t : self) {
    t.mul_(other);
  }
}

void foreach_add_scalar_inplace_mps(std::vector<Tensor> self, Scalar scalar) {
  OptNoGradGuard no_grad;
  if (self.empty()) {
    return;
  }
  DType dt = DType::Undefined;
  if (is_homogeneous_contiguous_mps_float(self, dt)) {
    const float alpha_f = static_cast<float>(scalar.toDouble());
    const std::string dt_str = scalarToMetalTypeString(dt);
    id<MTLComputePipelineState> pso =
        get_cached_opt_pso("foreach_add_host_scalar_" + dt_str);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
        encode_foreach_single_list(
            enc, pso, self, /*desired_tptg=*/512u, 0u, 0.0f, 0u,
            MTLResourceUsageRead | MTLResourceUsageWrite,
            [&](id<MTLComputeCommandEncoder> ce) {
              [ce setBytes:&alpha_f length:sizeof(float) atIndex:2];
            });
      }
    });
    return;
  }
  for (Tensor& t : self) {
    t.add_(scalar);
  }
}

std::vector<Tensor> foreach_norm_scalar_mps(const std::vector<Tensor>& self,
                                            Scalar ord,
                                            std::optional<DType> dtype) {
  OptNoGradGuard no_grad;
  if (self.empty()) {
    return {};
  }
  const double p = ord.toDouble();
  if (std::isinf(p)) {
    for (const Tensor& t : self) {
      if (t.numel() == 0) {
        TP_THROW(RuntimeError,
                 "_foreach_norm cannot compute infinity norm on empty tensor");
      }
    }
  }
  DType in_dt = DType::Undefined;
  uint32_t norm_mode = 0u;
  const DType out_dt =
      dtype.value_or(self[0].defined() ? self[0].dtype() : DType::Float32);
  if (is_homogeneous_contiguous_mps_float(self, in_dt) &&
      opt_float_dtype_slot(out_dt) >= 0 && classify_norm_mode(p, norm_mode)) {
    const size_t n = self.size();
    const Device dev = self[0].device();
    std::vector<uint32_t> tg_starts(n, 0u);
    std::vector<uint32_t> tg_ends(n, 0u);
    uint32_t total_tgs = 0u;
    for (size_t i = 0; i < n; ++i) {
      tg_starts[i] = total_tgs;
      const int64_t numel = self[i].numel();
      if (numel > 0) {
        total_tgs += static_cast<uint32_t>(
            (numel + kForeachChunkSize - 1) / kForeachChunkSize);
      }
      tg_ends[i] = total_tgs;
    }

    Tensor norms_flat =
        Tensor::zeros({static_cast<int64_t>(n)}, out_dt, dev);
    if (total_tgs > 0u) {
      Tensor partials =
          Tensor::empty({static_cast<int64_t>(total_tgs)}, DType::Float32, dev);
      const auto part_bo = mtl_buffer_and_offset(partials);
      id<MTLBuffer> part_buf = part_bo.first;
      const NSUInteger part_off = part_bo.second;
      const auto out_bo = mtl_buffer_and_offset(norms_flat);
      id<MTLBuffer> out_buf = out_bo.first;
      const NSUInteger out_off = out_bo.second;
      const float norm_p_f = (norm_mode == 3u) ? static_cast<float>(p) : 2.0f;
      id<MTLComputePipelineState> part_pso = get_cached_opt_pso(
          "foreach_norm_partials_" + scalarToMetalTypeString(in_dt));
      id<MTLComputePipelineState> fin_pso = get_cached_opt_pso(
          "foreach_norm_per_tensor_finalize_" + scalarToMetalTypeString(out_dt));
      const uint32_t fin_tptg = std::min<uint32_t>(
          256u, static_cast<uint32_t>([fin_pso maxTotalThreadsPerThreadgroup]));

      MPSStream* mpsStream = getCurrentMPSStream();
      run_serialized(mpsStream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> enc = mpsStream->commandEncoder();
          encode_foreach_single_list(
              enc, part_pso, self, /*desired_tptg=*/256u, norm_mode, norm_p_f,
              /*flags=*/0u, MTLResourceUsageRead,
              [&](id<MTLComputeCommandEncoder> ce) {
                [ce setBuffer:part_buf offset:part_off atIndex:2];
              });

          [enc setComputePipelineState:fin_pso];
          for (size_t base = 0; base < n;
               base += static_cast<size_t>(kForeachMaxTensors)) {
            const size_t count =
                std::min<size_t>(n - base, static_cast<size_t>(kForeachMaxTensors));
            PerTensorNormFinalizeMetaHost fmeta;
            std::memset(&fmeta, 0, sizeof(fmeta));
            for (size_t k = 0; k < count; ++k) {
              fmeta.starts[k] = tg_starts[base + k];
              fmeta.ends[k] = tg_ends[base + k];
            }
            fmeta.norm_mode = norm_mode;
            fmeta.norm_p = norm_p_f;
            fmeta.out_base = static_cast<uint32_t>(base);
            [enc setBuffer:part_buf offset:part_off atIndex:0];
            [enc setBuffer:out_buf offset:out_off atIndex:1];
            [enc setBytes:&fmeta length:sizeof(fmeta) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(fin_tptg, 1, 1)];
          }
        }
      });
    }
    std::vector<Tensor> result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      result.push_back(norms_flat.select(0, static_cast<int64_t>(i)));
    }
    return result;
  }

  std::vector<Tensor> out;
  out.reserve(self.size());
  for (const Tensor& t : self) {
    Tensor input = dtype.has_value() ? t.to(*dtype) : t;
    out.push_back(input.norm(p));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Extended Fused Optimizers: Adagrad, RMSprop, Adadelta, Adamax, ASGD, Rprop,
// NAdam, RAdam, Adafactor (unfactored & factored)
// ---------------------------------------------------------------------------

struct HostOptAdagradParams {
  uint64_t numel;
  float lr;
  float lr_decay;
  float weight_decay;
  float eps;
  float host_step;
  uint32_t flags;
  uint32_t pad0;
};

struct HostOptElemParams {
  uint64_t numel;
  uint32_t op_id;
  uint32_t flags;
  float c0;
  float c1;
  float c2;
  float c3;
  float c4;
  float c5;
  float c6;
  float c7;
};

struct HostAdafactorParams {
  uint64_t numel;
  uint32_t outer;
  uint32_t rows;
  uint32_t cols;
  uint32_t num_tgs;
  uint32_t flags;
  float beta2_w;
  float rho;
  float eps1;
  float eps2;
  float d_val;
  float decay_scale;
};

double read_opt_scalar_unified(const Tensor& t, const char* op) {
  if (!t.defined() || t.numel() != 1) {
    TP_THROW(RuntimeError, op, ": scalar state tensor must have 1 element");
  }
  if (t.device().is_mps()) {
    synchronizeHostAccess();
  }
  switch (t.dtype()) {
    case DType::Float32:
      return static_cast<double>(*t.data_ptr<float>());
    case DType::Float64:
      return *t.data_ptr<double>();
    case DType::Float16:
      return static_cast<double>(static_cast<float>(*t.data_ptr<Half>()));
    case DType::BFloat16:
      return static_cast<double>(static_cast<float>(*t.data_ptr<BFloat16>()));
    case DType::Int64:
      return static_cast<double>(*t.data_ptr<int64_t>());
    default:
      TP_THROW(RuntimeError, op, ": unsupported scalar state dtype");
  }
}

void write_opt_scalar_unified(Tensor& t, double val, const char* op) {
  if (!t.defined() || t.numel() != 1) {
    TP_THROW(RuntimeError, op, ": scalar state tensor must have 1 element");
  }
  if (t.device().is_mps()) {
    synchronizeHostAccess();
  }
  switch (t.dtype()) {
    case DType::Float32:
      *t.data_ptr<float>() = static_cast<float>(val);
      return;
    case DType::Float64:
      *t.data_ptr<double>() = val;
      return;
    case DType::Float16:
      *t.data_ptr<Half>() = Half(static_cast<float>(val));
      return;
    case DType::BFloat16:
      *t.data_ptr<BFloat16>() = BFloat16(static_cast<float>(val));
      return;
    case DType::Int64:
      *t.data_ptr<int64_t>() = static_cast<int64_t>(val);
      return;
    default:
      TP_THROW(RuntimeError, op, ": unsupported scalar state dtype");
  }
}

double increment_opt_step_unified(Tensor& step, const char* op) {
  const double next = read_opt_scalar_unified(step, op) + 1.0;
  write_opt_scalar_unified(step, next, op);
  return read_opt_scalar_unified(step, op);
}

void validate_ext_opt_lists(const std::vector<Tensor>& params,
                            const std::vector<Tensor>& grads,
                            const char* op) {
  if (params.size() != grads.size()) {
    TP_THROW(ValueError, op, ": parameter and gradient list sizes mismatch");
  }
  for (size_t i = 0; i < params.size(); ++i) {
    is_mps_tensor(params[i], op);
    is_mps_tensor(grads[i], op);
    if (opt_float_dtype_slot(params[i].dtype()) < 0) {
      TP_THROW(NotImplementedError,
               op, ": MPS fused optimizer supports float32/float16/bfloat16");
    }
    if (params[i].dtype() != grads[i].dtype() ||
        params[i].numel() != grads[i].numel()) {
      TP_THROW(ValueError, op, ": parameter and gradient mismatch");
    }
  }
}

void dispatch_elem_opt_single(
    const Tensor& param_in,
    const Tensor& grad_in,
    const Tensor& s0_in,
    const Tensor& s1_in,
    const Tensor& s2_in,
    uint32_t op_id,
    uint32_t flags,
    float c0, float c1, float c2, float c3,
    float c4, float c5, float c6, float c7) {
  const int64_t numel = param_in.numel();
  if (numel == 0) {
    return;
  }
  Tensor p_c = shader_tensor(param_in);
  Tensor g_c = shader_tensor(grad_in);
  Tensor s0_c = shader_tensor(s0_in);
  Tensor s1_c = s1_in.defined() ? shader_tensor(s1_in) : p_c;
  Tensor s2_c = s2_in.defined() ? shader_tensor(s2_in) : p_c;

  const auto p_bo = mtl_buffer_and_offset(p_c);
  const auto g_bo = mtl_buffer_and_offset(g_c);
  const auto s0_bo = mtl_buffer_and_offset(s0_c);
  const auto s1_bo = mtl_buffer_and_offset(s1_c);
  const auto s2_bo = mtl_buffer_and_offset(s2_c);

  id<MTLBuffer> p_buf = p_bo.first;   const NSUInteger p_off = p_bo.second;
  id<MTLBuffer> g_buf = g_bo.first;   const NSUInteger g_off = g_bo.second;
  id<MTLBuffer> s0_buf = s0_bo.first; const NSUInteger s0_off = s0_bo.second;
  id<MTLBuffer> s1_buf = s1_bo.first; const NSUInteger s1_off = s1_bo.second;
  id<MTLBuffer> s2_buf = s2_bo.first; const NSUInteger s2_off = s2_bo.second;

  id<MTLComputePipelineState> pso = get_cached_opt_pso(
      "fused_elem_opt_step_" + scalarToMetalTypeString(p_c.dtype()));
  HostOptElemParams params{
      static_cast<uint64_t>(numel), op_id, flags,
      c0, c1, c2, c3, c4, c5, c6, c7};

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:p_buf offset:p_off atIndex:0];
      [encoder setBuffer:g_buf offset:g_off atIndex:1];
      [encoder setBuffer:s0_buf offset:s0_off atIndex:2];
      [encoder setBuffer:s1_buf offset:s1_off atIndex:3];
      [encoder setBuffer:s2_buf offset:s2_off atIndex:4];
      [encoder setBytes:&params length:sizeof(params) atIndex:5];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(numel));
    }
  });
  if (!param_in.is_contiguous()) {
    const_cast<Tensor&>(param_in).copy_(p_c);
  }
  if (!s0_in.is_contiguous()) {
    const_cast<Tensor&>(s0_in).copy_(s0_c);
  }
  if (s1_in.defined() && !s1_in.is_contiguous()) {
    const_cast<Tensor&>(s1_in).copy_(s1_c);
  }
  if (s2_in.defined() && !s2_in.is_contiguous()) {
    const_cast<Tensor&>(s2_in).copy_(s2_c);
  }
}

void fused_adagrad_mps_impl(std::vector<Tensor> params,
                            std::vector<Tensor> grads,
                            std::vector<Tensor> state_sums,
                            std::vector<Tensor> state_steps,
                            double lr,
                            const std::optional<Tensor>& lr_tensor,
                            double lr_decay,
                            double weight_decay,
                            double eps,
                            bool maximize,
                            const std::optional<Tensor>& grad_scale,
                            const std::optional<Tensor>& found_inf) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_adagrad_";
  validate_ext_opt_lists(params, grads, op);
  const size_t n = params.size();
  if (n == 0) {
    return;
  }
  if (state_sums.size() != n || state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  Tensor lr_holder;
  id<MTLBuffer> lr_buf = nil;
  NSUInteger lr_off = 0;
  if (lr_tensor.has_value() && lr_tensor->defined()) {
    lr_holder = shader_tensor(*lr_tensor);
    const auto lr_bo = mtl_buffer_and_offset(lr_holder);
    lr_buf = lr_bo.first;
    lr_off = lr_bo.second;
  }
  Tensor gs_holder;
  Tensor fi_holder;
  id<MTLBuffer> gs_buf = prepare_optional_float_buffer(grad_scale, gs_holder);
  id<MTLBuffer> fi_buf = prepare_optional_float_buffer(found_inf, fi_holder);

  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(state_sums[i], op);
    const int64_t numel = params[i].numel();
    if (numel == 0) {
      continue;
    }
    const bool dev_step = state_steps[i].defined() &&
                          state_steps[i].device().is_mps() &&
                          state_steps[i].dtype() == DType::Float32;
    Tensor step_holder;
    id<MTLBuffer> step_buf = nil;
    NSUInteger step_off = 0;
    float host_step = 1.0f;
    if (dev_step) {
      step_holder = shader_tensor(state_steps[i]);
      const auto st_bo = mtl_buffer_and_offset(step_holder);
      step_buf = st_bo.first;
      step_off = st_bo.second;
    } else {
      host_step = static_cast<float>(read_opt_scalar_unified(state_steps[i], op));
    }

    Tensor p_c = shader_tensor(params[i]);
    Tensor g_c = shader_tensor(grads[i]);
    Tensor s_c = shader_tensor(state_sums[i]);
    const auto p_bo = mtl_buffer_and_offset(p_c);
    const auto g_bo = mtl_buffer_and_offset(g_c);
    const auto s_bo = mtl_buffer_and_offset(s_c);
    id<MTLBuffer> p_buf = p_bo.first; const NSUInteger p_off = p_bo.second;
    id<MTLBuffer> g_buf = g_bo.first; const NSUInteger g_off = g_bo.second;
    id<MTLBuffer> s_buf = s_bo.first; const NSUInteger s_off = s_bo.second;

    id<MTLComputePipelineState> pso = get_cached_opt_pso(
        "fused_adagrad_step_" + scalarToMetalTypeString(p_c.dtype()));
    const uint32_t flags = (maximize ? 1u : 0u) | (dev_step ? 2u : 0u) |
                           (lr_buf != nil ? 4u : 0u);
    HostOptAdagradParams hparams{
        static_cast<uint64_t>(numel),
        static_cast<float>(lr),
        static_cast<float>(lr_decay),
        static_cast<float>(weight_decay),
        static_cast<float>(eps),
        host_step,
        flags,
        0u};
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:p_buf offset:p_off atIndex:0];
        [encoder setBuffer:g_buf offset:g_off atIndex:1];
        [encoder setBuffer:s_buf offset:s_off atIndex:2];
        [encoder setBuffer:step_buf offset:step_off atIndex:3];
        [encoder setBuffer:lr_buf offset:lr_off atIndex:4];
        [encoder setBuffer:gs_buf offset:0 atIndex:5];
        [encoder setBuffer:fi_buf offset:0 atIndex:6];
        [encoder setBytes:&hparams length:sizeof(hparams) atIndex:7];
        mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(numel));
      }
    });
    if (!params[i].is_contiguous()) params[i].copy_(p_c);
    if (!grads[i].is_contiguous() && gs_buf != nil) grads[i].copy_(g_c);
    if (!state_sums[i].is_contiguous()) state_sums[i].copy_(s_c);
    params[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_adagrad_mps(std::vector<Tensor> self,
                       std::vector<Tensor> grads,
                       std::vector<Tensor> state_sums,
                       std::vector<Tensor> state_steps,
                       double lr,
                       double lr_decay,
                       double weight_decay,
                       double eps,
                       bool maximize,
                       const std::optional<Tensor>& grad_scale,
                       const std::optional<Tensor>& found_inf) {
  fused_adagrad_mps_impl(std::move(self), std::move(grads),
                         std::move(state_sums), std::move(state_steps), lr,
                         std::nullopt, lr_decay, weight_decay, eps, maximize,
                         grad_scale, found_inf);
}

void fused_adagrad_tensor_lr_mps(std::vector<Tensor> self,
                                 std::vector<Tensor> grads,
                                 std::vector<Tensor> state_sums,
                                 std::vector<Tensor> state_steps,
                                 const Tensor& lr,
                                 double lr_decay,
                                 double weight_decay,
                                 double eps,
                                 bool maximize,
                                 const std::optional<Tensor>& grad_scale,
                                 const std::optional<Tensor>& found_inf) {
  double scalar_lr = 0.0;
  std::optional<Tensor> device_lr;
  resolve_tensor_lr(lr, "_fused_adagrad_.tensor_lr", scalar_lr, device_lr);
  fused_adagrad_mps_impl(std::move(self), std::move(grads),
                         std::move(state_sums), std::move(state_steps),
                         scalar_lr, device_lr, lr_decay, weight_decay, eps,
                         maximize, grad_scale, found_inf);
}

void fused_rmsprop_mps(std::vector<Tensor> self,
                       const std::vector<Tensor>& grads,
                       std::vector<Tensor> square_avgs,
                       std::vector<Tensor> grad_avgs,
                       std::vector<Tensor> momentum_buffer_list,
                       std::vector<Tensor> state_steps,
                       double lr,
                       double alpha,
                       double eps,
                       double weight_decay,
                       double momentum,
                       bool centered,
                       bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_rmsprop_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  const bool has_mom = (momentum != 0.0);
  if (square_avgs.size() != n || state_steps.size() != n ||
      (centered && grad_avgs.size() != n) ||
      (has_mom && momentum_buffer_list.size() != n)) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags = (maximize ? 1u : 0u) | (centered ? 2u : 0u) |
                         (has_mom ? 4u : 0u);
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(square_avgs[i], op);
    if (centered) is_mps_tensor(grad_avgs[i], op);
    if (has_mom) is_mps_tensor(momentum_buffer_list[i], op);
    increment_opt_step_unified(state_steps[i], op);
    dispatch_elem_opt_single(
        self[i], grads[i], square_avgs[i],
        centered ? grad_avgs[i] : Tensor(),
        has_mom ? momentum_buffer_list[i] : Tensor(),
        /*op_id=*/0u, flags,
        static_cast<float>(lr), static_cast<float>(alpha),
        static_cast<float>(eps), static_cast<float>(weight_decay),
        static_cast<float>(momentum), 0.0f, 0.0f, 0.0f);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_adadelta_mps(std::vector<Tensor> self,
                        const std::vector<Tensor>& grads,
                        std::vector<Tensor> square_avgs,
                        std::vector<Tensor> acc_deltas,
                        std::vector<Tensor> state_steps,
                        double lr,
                        double rho,
                        double eps,
                        double weight_decay,
                        bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_adadelta_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (square_avgs.size() != n || acc_deltas.size() != n ||
      state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags = maximize ? 1u : 0u;
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(square_avgs[i], op);
    is_mps_tensor(acc_deltas[i], op);
    increment_opt_step_unified(state_steps[i], op);
    dispatch_elem_opt_single(
        self[i], grads[i], square_avgs[i], acc_deltas[i], Tensor(),
        /*op_id=*/1u, flags,
        static_cast<float>(lr), static_cast<float>(rho),
        static_cast<float>(eps), static_cast<float>(weight_decay),
        0.0f, 0.0f, 0.0f, 0.0f);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_adamax_mps(std::vector<Tensor> self,
                      const std::vector<Tensor>& grads,
                      std::vector<Tensor> exp_avgs,
                      std::vector<Tensor> exp_infs,
                      std::vector<Tensor> state_steps,
                      double lr,
                      double beta1,
                      double beta2,
                      double eps,
                      double weight_decay,
                      bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_adamax_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (exp_avgs.size() != n || exp_infs.size() != n ||
      state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags = maximize ? 1u : 0u;
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(exp_avgs[i], op);
    is_mps_tensor(exp_infs[i], op);
    const double step = increment_opt_step_unified(state_steps[i], op);
    const double clr = -lr / (1.0 - std::pow(beta1, step));
    dispatch_elem_opt_single(
        self[i], grads[i], exp_avgs[i], exp_infs[i], Tensor(),
        /*op_id=*/2u, flags,
        static_cast<float>(clr), static_cast<float>(beta1),
        static_cast<float>(beta2), static_cast<float>(eps),
        static_cast<float>(weight_decay), 0.0f, 0.0f, 0.0f);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_asgd_mps(std::vector<Tensor> self,
                    const std::vector<Tensor>& grads,
                    std::vector<Tensor> axs,
                    std::vector<Tensor> mus,
                    std::vector<Tensor> etas,
                    std::vector<Tensor> state_steps,
                    double lr,
                    double lambd,
                    double t0,
                    double alpha,
                    double weight_decay,
                    bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_asgd_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (axs.size() != n || mus.size() != n || etas.size() != n ||
      state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags = maximize ? 1u : 0u;
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(axs[i], op);
    const double step = increment_opt_step_unified(state_steps[i], op);
    const double eta = read_opt_scalar_unified(etas[i], op);
    const double mu = read_opt_scalar_unified(mus[i], op);
    const double new_eta = lr / std::pow(1.0 + lambd * lr * step, alpha);
    const double new_mu = 1.0 / std::max(1.0, step - t0);
    write_opt_scalar_unified(etas[i], new_eta, op);
    write_opt_scalar_unified(mus[i], new_mu, op);
    dispatch_elem_opt_single(
        self[i], grads[i], axs[i], Tensor(), Tensor(),
        /*op_id=*/3u, flags,
        static_cast<float>(eta), static_cast<float>(mu),
        static_cast<float>(lambd), static_cast<float>(weight_decay),
        0.0f, 0.0f, 0.0f, 0.0f);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_rprop_mps(std::vector<Tensor> self,
                     const std::vector<Tensor>& grads,
                     std::vector<Tensor> prevs,
                     std::vector<Tensor> step_sizes,
                     std::vector<Tensor> state_steps,
                     double step_size_min,
                     double step_size_max,
                     double etaminus,
                     double etaplus,
                     bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_rprop_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (prevs.size() != n || step_sizes.size() != n || state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags = maximize ? 1u : 0u;
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(prevs[i], op);
    is_mps_tensor(step_sizes[i], op);
    increment_opt_step_unified(state_steps[i], op);
    dispatch_elem_opt_single(
        self[i], grads[i], prevs[i], step_sizes[i], Tensor(),
        /*op_id=*/4u, flags,
        static_cast<float>(step_size_min), static_cast<float>(step_size_max),
        static_cast<float>(etaminus), static_cast<float>(etaplus),
        0.0f, 0.0f, 0.0f, 0.0f);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_nadam_mps(std::vector<Tensor> self,
                     const std::vector<Tensor>& grads,
                     std::vector<Tensor> exp_avgs,
                     std::vector<Tensor> exp_avg_sqs,
                     std::vector<Tensor> mu_products,
                     std::vector<Tensor> state_steps,
                     double lr,
                     double beta1,
                     double beta2,
                     double eps,
                     double weight_decay,
                     double momentum_decay,
                     bool decoupled_weight_decay,
                     bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_nadam_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (exp_avgs.size() != n || exp_avg_sqs.size() != n ||
      mu_products.size() != n || state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags =
      (maximize ? 1u : 0u) | (decoupled_weight_decay ? 2u : 0u);
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(exp_avgs[i], op);
    is_mps_tensor(exp_avg_sqs[i], op);
    const double step = increment_opt_step_unified(state_steps[i], op);
    const double mu =
        beta1 * (1.0 - 0.5 * std::pow(0.96, step * momentum_decay));
    const double mu_next =
        beta1 * (1.0 - 0.5 * std::pow(0.96, (step + 1.0) * momentum_decay));
    const double old_mp = read_opt_scalar_unified(mu_products[i], op);
    write_opt_scalar_unified(mu_products[i], old_mp * mu, op);
    const double next_mp = read_opt_scalar_unified(mu_products[i], op);
    const double c_g = -lr * (1.0 - mu) / (1.0 - next_mp);
    const double c_m = -lr * mu_next / (1.0 - next_mp * mu_next);
    const double bc2_sqrt = std::sqrt(1.0 - std::pow(beta2, step));
    dispatch_elem_opt_single(
        self[i], grads[i], exp_avgs[i], exp_avg_sqs[i], Tensor(),
        /*op_id=*/5u, flags,
        static_cast<float>(lr), static_cast<float>(beta1),
        static_cast<float>(beta2), static_cast<float>(eps),
        static_cast<float>(weight_decay), static_cast<float>(c_g),
        static_cast<float>(c_m), static_cast<float>(bc2_sqrt));
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_radam_mps(std::vector<Tensor> self,
                     const std::vector<Tensor>& grads,
                     std::vector<Tensor> exp_avgs,
                     std::vector<Tensor> exp_avg_sqs,
                     std::vector<Tensor> state_steps,
                     double lr,
                     double beta1,
                     double beta2,
                     double eps,
                     double weight_decay,
                     bool decoupled_weight_decay,
                     bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_radam_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (exp_avgs.size() != n || exp_avg_sqs.size() != n ||
      state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags =
      (maximize ? 1u : 0u) | (decoupled_weight_decay ? 2u : 0u);
  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(exp_avgs[i], op);
    is_mps_tensor(exp_avg_sqs[i], op);
    const double step = increment_opt_step_unified(state_steps[i], op);
    const double bc1 = 1.0 - std::pow(beta1, step);
    const double bc2 = 1.0 - std::pow(beta2, step);
    const double rho_inf = 2.0 / (1.0 - beta2) - 1.0;
    const double rho_t = rho_inf - 2.0 * step * std::pow(beta2, step) / bc2;
    const double unrect = -lr / bc1;
    const double rect =
        (rho_t > 5.0)
            ? (-lr * std::sqrt(bc2) *
               std::sqrt((rho_t - 4.0) * (rho_t - 2.0) * rho_inf /
                         ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t)) /
               bc1)
            : 0.0;
    dispatch_elem_opt_single(
        self[i], grads[i], exp_avgs[i], exp_avg_sqs[i], Tensor(),
        /*op_id=*/6u, flags,
        static_cast<float>(lr), static_cast<float>(beta1),
        static_cast<float>(beta2), static_cast<float>(eps),
        static_cast<float>(weight_decay), static_cast<float>(unrect),
        static_cast<float>(rect), 0.0f);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_adafactor_mps(std::vector<Tensor> self,
                         const std::vector<Tensor>& grads,
                         std::vector<Tensor> variances,
                         std::vector<Tensor> state_steps,
                         double lr,
                         double beta2_decay,
                         double eps1,
                         double eps2,
                         double d,
                         double weight_decay,
                         bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_adafactor_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (variances.size() != n || state_steps.size() != n) {
    TP_THROW(ValueError, op, ": state list sizes mismatch");
  }
  const uint32_t flags =
      (maximize ? 1u : 0u) | (weight_decay != 0.0 ? 2u : 0u);
  const float decay_scale = static_cast<float>(1.0 - lr * weight_decay);

  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(variances[i], op);
    const double step = increment_opt_step_unified(state_steps[i], op);
    const int64_t numel = self[i].numel();
    if (numel == 0) continue;
    const double beta2_w = std::pow(step, beta2_decay);
    const double rho = std::min(lr, 1.0 / std::sqrt(step));

    Tensor p_c = shader_tensor(self[i]);
    Tensor g_c = shader_tensor(grads[i]);
    Tensor v_c = shader_tensor(variances[i]);
    const uint32_t num_tgs = static_cast<uint32_t>(
        std::clamp<int64_t>((numel + 255) / 256, 1, 256));
    Tensor partials = Tensor::empty(
        {static_cast<int64_t>(num_tgs) * 2}, DType::Float32, p_c.device());

    const auto p_bo = mtl_buffer_and_offset(p_c);
    const auto g_bo = mtl_buffer_and_offset(g_c);
    const auto v_bo = mtl_buffer_and_offset(v_c);
    const auto pt_bo = mtl_buffer_and_offset(partials);
    id<MTLBuffer> p_buf = p_bo.first;   const NSUInteger p_off = p_bo.second;
    id<MTLBuffer> g_buf = g_bo.first;   const NSUInteger g_off = g_bo.second;
    id<MTLBuffer> v_buf = v_bo.first;   const NSUInteger v_off = v_bo.second;
    id<MTLBuffer> pt_buf = pt_bo.first; const NSUInteger pt_off = pt_bo.second;

    const std::string dt_str = scalarToMetalTypeString(p_c.dtype());
    id<MTLComputePipelineState> stats_pso =
        get_cached_opt_pso("adafactor_vec_stats_" + dt_str);
    id<MTLComputePipelineState> apply_pso =
        get_cached_opt_pso("adafactor_vec_apply_" + dt_str);

    HostAdafactorParams hparams{
        static_cast<uint64_t>(numel),
        1u, 1u, static_cast<uint32_t>(numel),
        num_tgs, flags,
        static_cast<float>(beta2_w),
        static_cast<float>(rho),
        static_cast<float>(eps1),
        static_cast<float>(eps2),
        static_cast<float>(d),
        decay_scale};

    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:stats_pso];
        [encoder setBuffer:p_buf offset:p_off atIndex:0];
        [encoder setBuffer:g_buf offset:g_off atIndex:1];
        [encoder setBuffer:v_buf offset:v_off atIndex:2];
        [encoder setBuffer:pt_buf offset:pt_off atIndex:3];
        [encoder setBytes:&hparams length:sizeof(hparams) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [encoder setComputePipelineState:apply_pso];
        [encoder setBuffer:p_buf offset:p_off atIndex:0];
        [encoder setBuffer:g_buf offset:g_off atIndex:1];
        [encoder setBuffer:v_buf offset:v_off atIndex:2];
        [encoder setBuffer:pt_buf offset:pt_off atIndex:3];
        [encoder setBytes:&hparams length:sizeof(hparams) atIndex:4];
        mtl_dispatch1DJob(encoder, apply_pso, static_cast<NSUInteger>(numel));
      }
    });
    if (!self[i].is_contiguous()) self[i].copy_(p_c);
    if (!variances[i].is_contiguous()) variances[i].copy_(v_c);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

void fused_adafactor_factored_mps(std::vector<Tensor> self,
                                  const std::vector<Tensor>& grads,
                                  std::vector<Tensor> row_vars,
                                  std::vector<Tensor> col_vars,
                                  std::vector<Tensor> state_steps,
                                  double lr,
                                  double beta2_decay,
                                  double eps1,
                                  double eps2,
                                  double d,
                                  double weight_decay,
                                  bool maximize) {
  OptNoGradGuard no_grad;
  const char* op = "_fused_adafactor_factored_";
  validate_ext_opt_lists(self, grads, op);
  const size_t n = self.size();
  if (n == 0) return;
  if (row_vars.size() != n || col_vars.size() != n || state_steps.size() != n) {
    TP_THROW(ValueError, op, ": factored state lists must match parameter list");
  }
  const uint32_t flags =
      (maximize ? 1u : 0u) | (weight_decay != 0.0 ? 2u : 0u);
  const float decay_scale = static_cast<float>(1.0 - lr * weight_decay);

  for (size_t i = 0; i < n; ++i) {
    is_mps_tensor(row_vars[i], op);
    is_mps_tensor(col_vars[i], op);
    if (self[i].dim() < 2) {
      TP_THROW(NotImplementedError,
               op, ": factored state requires tensors with at least 2 dimensions");
    }
    const double step = increment_opt_step_unified(state_steps[i], op);
    const int64_t numel = self[i].numel();
    if (numel == 0) continue;
    const int64_t rows = self[i].size(-2);
    const int64_t cols = self[i].size(-1);
    const int64_t outer = numel / (rows * cols);
    const double beta2_w = std::pow(step, beta2_decay);
    const double rho = std::min(lr, 1.0 / std::sqrt(step));

    Tensor p_c = shader_tensor(self[i]);
    Tensor g_c = shader_tensor(grads[i]);
    Tensor rv_c = shader_tensor(row_vars[i]);
    Tensor cv_c = shader_tensor(col_vars[i]);
    const uint32_t num_tgs = static_cast<uint32_t>(
        std::clamp<int64_t>((numel + 255) / 256, 1, 256));
    Tensor row_denom = Tensor::empty({outer}, DType::Float32, p_c.device());
    Tensor partials = Tensor::empty(
        {static_cast<int64_t>(num_tgs) * 2}, DType::Float32, p_c.device());

    const auto p_bo = mtl_buffer_and_offset(p_c);
    const auto g_bo = mtl_buffer_and_offset(g_c);
    const auto rv_bo = mtl_buffer_and_offset(rv_c);
    const auto cv_bo = mtl_buffer_and_offset(cv_c);
    const auto rd_bo = mtl_buffer_and_offset(row_denom);
    const auto pt_bo = mtl_buffer_and_offset(partials);
    id<MTLBuffer> p_buf = p_bo.first;   const NSUInteger p_off = p_bo.second;
    id<MTLBuffer> g_buf = g_bo.first;   const NSUInteger g_off = g_bo.second;
    id<MTLBuffer> rv_buf = rv_bo.first; const NSUInteger rv_off = rv_bo.second;
    id<MTLBuffer> cv_buf = cv_bo.first; const NSUInteger cv_off = cv_bo.second;
    id<MTLBuffer> rd_buf = rd_bo.first; const NSUInteger rd_off = rd_bo.second;
    id<MTLBuffer> pt_buf = pt_bo.first; const NSUInteger pt_off = pt_bo.second;

    const std::string dt_str = scalarToMetalTypeString(p_c.dtype());
    id<MTLComputePipelineState> rc_pso =
        get_cached_opt_pso("adafactor_factored_rc_" + dt_str);
    id<MTLComputePipelineState> stats_pso =
        get_cached_opt_pso("adafactor_factored_stats_" + dt_str);
    id<MTLComputePipelineState> apply_pso =
        get_cached_opt_pso("adafactor_factored_apply_" + dt_str);

    HostAdafactorParams hparams{
        static_cast<uint64_t>(numel),
        static_cast<uint32_t>(outer),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(cols),
        num_tgs, flags,
        static_cast<float>(beta2_w),
        static_cast<float>(rho),
        static_cast<float>(eps1),
        static_cast<float>(eps2),
        static_cast<float>(d),
        decay_scale};

    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:rc_pso];
        [encoder setBuffer:g_buf offset:g_off atIndex:0];
        [encoder setBuffer:rv_buf offset:rv_off atIndex:1];
        [encoder setBuffer:cv_buf offset:cv_off atIndex:2];
        [encoder setBuffer:rd_buf offset:rd_off atIndex:3];
        [encoder setBytes:&hparams length:sizeof(hparams) atIndex:4];
        mtl_dispatch1DJob(encoder, rc_pso, static_cast<NSUInteger>(outer));

        [encoder setComputePipelineState:stats_pso];
        [encoder setBuffer:p_buf offset:p_off atIndex:0];
        [encoder setBuffer:g_buf offset:g_off atIndex:1];
        [encoder setBuffer:rv_buf offset:rv_off atIndex:2];
        [encoder setBuffer:cv_buf offset:cv_off atIndex:3];
        [encoder setBuffer:rd_buf offset:rd_off atIndex:4];
        [encoder setBuffer:pt_buf offset:pt_off atIndex:5];
        [encoder setBytes:&hparams length:sizeof(hparams) atIndex:6];
        [encoder dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [encoder setComputePipelineState:apply_pso];
        [encoder setBuffer:p_buf offset:p_off atIndex:0];
        [encoder setBuffer:g_buf offset:g_off atIndex:1];
        [encoder setBuffer:rv_buf offset:rv_off atIndex:2];
        [encoder setBuffer:cv_buf offset:cv_off atIndex:3];
        [encoder setBuffer:rd_buf offset:rd_off atIndex:4];
        [encoder setBuffer:pt_buf offset:pt_off atIndex:5];
        [encoder setBytes:&hparams length:sizeof(hparams) atIndex:6];
        mtl_dispatch1DJob(encoder, apply_pso, static_cast<NSUInteger>(numel));
      }
    });
    if (!self[i].is_contiguous()) self[i].copy_(p_c);
    if (!row_vars[i].is_contiguous()) row_vars[i].copy_(rv_c);
    if (!col_vars[i].is_contiguous()) col_vars[i].copy_(cv_c);
    self[i].unsafeGetTensorImpl()->bump_version();
  }
}

} // namespace

P10_API std::optional<Tensor> clip_grad_norm_mps(
    const std::vector<Tensor>& grads,
    double max_norm,
    double norm_type) {
  return mps_grad_norm_and_clip_core(grads, max_norm, norm_type,
                                     /*apply_clip=*/true);
}

P10_API std::optional<Tensor> total_norm_mps(
    const std::vector<Tensor>& tensors,
    double norm_type) {
  return mps_grad_norm_and_clip_core(tensors, /*max_norm=*/1.0, norm_type,
                                     /*apply_clip=*/false);
}

TENSORPLAY_LIBRARY_IMPL(MPS, FusedOptimizerKernels) {
  m.impl("_fused_adam_", fused_adam_mps);
  m.impl("_fused_adamw_", fused_adamw_mps);
  m.impl("_fused_adam_.tensor_lr", fused_adam_tensor_lr_mps);
  m.impl("_fused_adamw_.tensor_lr", fused_adamw_tensor_lr_mps);
  m.impl("_fused_sgd_", fused_sgd_mps);
  m.impl("_fused_sgd_.tensor_lr", fused_sgd_tensor_lr_mps);
  m.impl("_fused_adagrad_", fused_adagrad_mps);
  m.impl("_fused_adagrad_.tensor_lr", fused_adagrad_tensor_lr_mps);
  m.impl("_fused_rmsprop_", fused_rmsprop_mps);
  m.impl("_fused_adadelta_", fused_adadelta_mps);
  m.impl("_fused_adamax_", fused_adamax_mps);
  m.impl("_fused_asgd_", fused_asgd_mps);
  m.impl("_fused_rprop_", fused_rprop_mps);
  m.impl("_fused_nadam_", fused_nadam_mps);
  m.impl("_fused_radam_", fused_radam_mps);
  m.impl("_fused_adafactor_", fused_adafactor_mps);
  m.impl("_fused_adafactor_factored_", fused_adafactor_factored_mps);
  m.impl("_foreach_zero_", foreach_zero_inplace_mps);
  m.impl("_foreach_mul_.Scalar", foreach_mul_scalar_inplace_mps);
  m.impl("_foreach_mul_.Tensor", foreach_mul_tensor_inplace_mps);
  m.impl("_foreach_add_.Scalar", foreach_add_scalar_inplace_mps);
  m.impl("_foreach_norm.Scalar", foreach_norm_scalar_mps);
}

} // namespace mps
} // namespace tensorplay
