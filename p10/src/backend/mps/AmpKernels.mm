#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace mps {

namespace {

bool is_mps_tensor(const Tensor& t, const char* op) {
  if (!t.defined() || !t.device().is_mps()) {
    TP_THROW(RuntimeError, op, ": all tensors must be on the MPS device");
  }
  return true;
}

// Returns a contiguous, offset-0 tensor safe for direct buffer binding.
Tensor shader_tensor(const Tensor& t) {
  return (t.is_contiguous() && t.impl()->storage_offset() == 0)
      ? t
      : t.contiguous();
}

id<MTLBuffer> mtl_buffer_of(const Tensor& t) {
  void* buf = getMTLBufferFromPointer(t.data_ptr());
  if (!buf) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  return (__bridge id<MTLBuffer>)buf;
}

struct MPSMetadataArguments {
  uint64_t numels[32];
  uint64_t threadgroup_to_tensor[32];
  uint64_t threadgroup_to_chunk[32];
};

// Asynchronous multi-tensor dispatch for ampNonFiniteCheckAndUnscale using
// zero-allocation direct Metal 3+/4 `gpuAddress` pointer tables (`setBytes:`).
// Each tensor is processed in 64K-element chunks mapped to threadgroups; up
// to 32 tensors/chunks per launch, fully coalesced with zero host sync.
void dispatch_amp_multi(const std::string& kernel_name,
                        const std::vector<Tensor>& tensor_list,
                        Tensor& found_inf,
                        const Tensor& inv_scale) {
  const size_t num_tensors = tensor_list.size();
  if (num_tensors == 0) {
    return;
  }
  constexpr int64_t kChunkSize = 65536;
  constexpr int64_t kMaxTensors = 32;
  constexpr int64_t kMaxThreadGroups = 32;

  Tensor found_c = shader_tensor(found_inf);
  Tensor inv_c = shader_tensor(inv_scale);
  id<MTLBuffer> found_buf = mtl_buffer_of(found_c);
  id<MTLBuffer> inv_buf = mtl_buffer_of(inv_c);

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              kernel_name);
      [computeEncoder setComputePipelineState:PSO];
      const uint32_t maxThreads = [PSO maxTotalThreadsPerThreadgroup];
      const MTLSize threadGroupSize =
          MTLSizeMake(std::min(maxThreads, static_cast<uint32_t>(64)), 1, 1);

      GpuAddressTable<kMaxTensors> addressTable(computeEncoder);
      int tensor_loc = 0;
      int threadgroup_loc = 0;
      MPSMetadataArguments metadata_arguments;
      std::memset(&metadata_arguments, 0, sizeof(metadata_arguments));

      auto flush_batch = [&]() {
        addressTable.bindToEncoder(0, kMaxTensors);
        [computeEncoder setBytes:&metadata_arguments
                          length:sizeof(MPSMetadataArguments)
                         atIndex:1];
        [computeEncoder setBuffer:found_buf offset:0 atIndex:2];
        [computeEncoder setBuffer:inv_buf offset:0 atIndex:3];
        [computeEncoder dispatchThreadgroups:MTLSizeMake(threadgroup_loc, 1, 1)
                       threadsPerThreadgroup:threadGroupSize];
      };

      for (size_t t = 0; t < num_tensors; ++t) {
        const int64_t numel = tensor_list[t].numel();
        if (numel == 0) {
          continue;
        }
        id<MTLBuffer> t_buf = mtl_buffer_of(tensor_list[t]);
        addressTable.bind(static_cast<size_t>(tensor_loc), t_buf);
        metadata_arguments.numels[tensor_loc] = static_cast<uint64_t>(numel);
        tensor_loc++;
        const int64_t chunks =
            numel / kChunkSize + ((numel % kChunkSize) ? 1 : 0);
        for (int64_t chunk = 0; chunk < chunks; ++chunk) {
          metadata_arguments.threadgroup_to_tensor[threadgroup_loc] =
              static_cast<uint64_t>(tensor_loc - 1);
          metadata_arguments.threadgroup_to_chunk[threadgroup_loc] =
              static_cast<uint64_t>(chunk);
          threadgroup_loc++;

          const bool blocks_full = (threadgroup_loc == kMaxThreadGroups);
          const bool tensors_full =
              (tensor_loc == kMaxTensors) && (chunk == chunks - 1);
          if (blocks_full || tensors_full) {
            const bool partial = (chunk != chunks - 1);
            const uint64_t carried_numels =
                partial ? metadata_arguments.numels[tensor_loc - 1] : 0;

            flush_batch();

            threadgroup_loc = 0;
            addressTable.clear();
            if (partial) {
              addressTable.bind(0, t_buf);
              metadata_arguments.numels[0] = carried_numels;
              tensor_loc = 1;
            } else {
              tensor_loc = 0;
            }
          }
        }
      }

      if (threadgroup_loc != 0) {
        flush_batch();
      }
    }
  });
}

// Asynchronous single-tensor path for non-contiguous or offset views.
void amp_non_finite_check_and_unscale_single_impl(const Tensor& scaled_grad,
                                                  Tensor& found_inf,
                                                  const Tensor& inv_scale) {
  if (scaled_grad.numel() == 0) {
    return;
  }
  if (scaled_grad.numel() > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "scaled_grad is too large");
  }
  Tensor data = shader_tensor(scaled_grad);
  const bool need_copy_back = !(scaled_grad.is_contiguous() &&
                                scaled_grad.impl()->storage_offset() == 0);
  Tensor found_c = shader_tensor(found_inf);
  Tensor inv_c = shader_tensor(inv_scale);

  const std::string kernel = "ampNonFiniteCheckAndUnscaleSingle_" +
      scalarToMetalTypeString(scaled_grad.dtype());
  const uint32_t numel = static_cast<uint32_t>(scaled_grad.numel());
  id<MTLBuffer> data_buf = mtl_buffer_of(data);
  id<MTLBuffer> found_buf = mtl_buffer_of(found_c);
  id<MTLBuffer> inv_buf = mtl_buffer_of(inv_c);

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              kernel);
      [computeEncoder setComputePipelineState:PSO];
      [computeEncoder setBuffer:data_buf offset:0 atIndex:0];
      [computeEncoder setBuffer:found_buf offset:0 atIndex:1];
      [computeEncoder setBuffer:inv_buf offset:0 atIndex:2];
      mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(numel));
    }
  });

  if (need_copy_back) {
    // Runs asynchronously on the GPU via strided copy in CopyKernels.mm.
    const_cast<Tensor&>(scaled_grad).copy_(data);
  }
}

void amp_update_scale_impl(Tensor& self,
                           Tensor& growth_tracker,
                           const Tensor& found_inf,
                           float scale_growth_factor,
                           float scale_backoff_factor,
                           int32_t growth_interval) {
  Tensor self_c = shader_tensor(self);
  Tensor gt_c = shader_tensor(growth_tracker);
  Tensor found_c = shader_tensor(found_inf);
  id<MTLBuffer> self_buf = mtl_buffer_of(self_c);
  id<MTLBuffer> gt_buf = mtl_buffer_of(gt_c);
  id<MTLBuffer> found_buf = mtl_buffer_of(found_c);

  const std::string kernel =
      "ampUpdateScale_" + scalarToMetalTypeString(self.dtype());
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              kernel);
      [computeEncoder setComputePipelineState:PSO];
      [computeEncoder setBuffer:self_buf offset:0 atIndex:0];
      [computeEncoder setBuffer:gt_buf offset:0 atIndex:1];
      [computeEncoder setBuffer:found_buf offset:0 atIndex:2];
      [computeEncoder setBytes:&scale_growth_factor length:sizeof(float) atIndex:3];
      [computeEncoder setBytes:&scale_backoff_factor length:sizeof(float) atIndex:4];
      [computeEncoder setBytes:&growth_interval length:sizeof(int32_t) atIndex:5];
      mtl_dispatch1DJob(computeEncoder, PSO, 1);
    }
  });
}

} // namespace

void amp_foreach_non_finite_check_and_unscale_mps(
    std::vector<Tensor> self, Tensor& found_inf, const Tensor& inv_scale) {
  if (self.empty()) {
    return;
  }
  is_mps_tensor(found_inf, "_amp_foreach_non_finite_check_and_unscale_");
  is_mps_tensor(inv_scale, "_amp_foreach_non_finite_check_and_unscale_");
  if (found_inf.numel() != 1 || inv_scale.numel() != 1) {
    TP_THROW(RuntimeError,
             "_amp_foreach_non_finite_check_and_unscale_: found_inf and "
             "inv_scale must be 1-element tensors");
  }
  if (found_inf.dtype() != DType::Float32 ||
      inv_scale.dtype() != DType::Float32) {
    TP_THROW(RuntimeError,
             "_amp_foreach_non_finite_check_and_unscale_: found_inf and "
             "inv_scale must be float32");
  }

  // Group contiguous offset-0 gradients by dtype so mixed-precision lists
  // dispatch directly to the matching multi-tensor kernel.
  std::vector<DType> dtype_order;
  std::unordered_map<int, std::vector<Tensor>> by_dtype;
  for (const Tensor& t : self) {
    is_mps_tensor(t, "_amp_foreach_non_finite_check_and_unscale_");
    if (t.is_contiguous() && t.impl()->storage_offset() == 0) {
      const int key = static_cast<int>(t.dtype());
      auto it = by_dtype.find(key);
      if (it == by_dtype.end()) {
        dtype_order.push_back(t.dtype());
      }
      by_dtype[key].push_back(t);
    } else {
      amp_non_finite_check_and_unscale_single_impl(t, found_inf, inv_scale);
    }
  }

  for (DType dt : dtype_order) {
    const std::string kernel_name =
        "ampNonFiniteCheckAndUnscale_" + scalarToMetalTypeString(dt);
    dispatch_amp_multi(kernel_name, by_dtype[static_cast<int>(dt)], found_inf,
                       inv_scale);
  }
}

Tensor& amp_update_scale_mps(Tensor& self,
                             Tensor& growth_tracker,
                             const Tensor& found_inf,
                             double growth_factor,
                             double backoff_factor,
                             int64_t growth_interval) {
  if (growth_interval > std::numeric_limits<int32_t>::max() ||
      growth_interval < std::numeric_limits<int32_t>::min()) {
    TP_THROW(RuntimeError, "_amp_update_scale_: growth_interval out of range");
  }
  amp_update_scale_impl(self, growth_tracker, found_inf,
                        static_cast<float>(growth_factor),
                        static_cast<float>(backoff_factor),
                        static_cast<int32_t>(growth_interval));
  return self;
}

TENSORPLAY_LIBRARY_IMPL(MPS, AmpKernels) {
  m.impl("_amp_foreach_non_finite_check_and_unscale_",
         amp_foreach_non_finite_check_and_unscale_mps);
  m.impl("_amp_update_scale_", amp_update_scale_mps);
}

} // namespace mps
} // namespace tensorplay
