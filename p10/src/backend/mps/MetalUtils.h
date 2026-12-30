#pragma once

// Shared helpers for dispatching Metal compute kernels from the MPS backend.

#include "Exception.h"
#include "Tensor.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/OperationUtils.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensorplay {
namespace mps {

// Maps a storage dtype to the suffix used in Metal kernel host names.
inline std::string scalarToMetalTypeString(DType dtype) {
  switch (dtype) {
    case DType::Float32:
      return "float";
    case DType::Float16:
      return "half";
    case DType::BFloat16:
      return "bfloat";
    case DType::Int64:
      return "long";
    case DType::Int32:
      return "int";
    case DType::Int16:
      return "short";
    case DType::Int8:
      return "char";
    case DType::UInt8:
      return "uchar";
    case DType::Bool:
      return "bool";
    default:
      TP_THROW(RuntimeError,
               "unsupported dtype for Metal shader: ",
               toString(dtype));
  }
}

// Binds a contiguous, offset-0 tensor's storage to a shader buffer slot.
inline void set_shader_arg(id<MTLComputeCommandEncoder> encoder,
                           const Tensor& t,
                           unsigned idx) {
  const Tensor c = (t.is_contiguous() && t.storage_offset() == 0)
      ? t
      : materializeForGraph(t);
  void* buf = getMTLBufferFromPointer(c.data_ptr());
  if (!buf) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  [encoder setBuffer:(__bridge id<MTLBuffer>)buf offset:0 atIndex:idx];
}

inline void set_shader_arg(id<MTLComputeCommandEncoder> encoder,
                           id<MTLBuffer> val,
                           unsigned idx) {
  [encoder setBuffer:val offset:0 atIndex:idx];
}

template <typename T>
inline void set_shader_arg(id<MTLComputeCommandEncoder> encoder,
                           const T& val,
                           unsigned idx) {
  static_assert(std::is_trivially_copyable_v<T>, "shader arg must be POD");
  [encoder setBytes:&val length:sizeof(T) atIndex:idx];
}

template <typename T, size_t N>
inline void set_shader_arg(id<MTLComputeCommandEncoder> encoder,
                           const std::array<T, N>& values,
                           unsigned idx) {
  [encoder setBytes:values.data() length:sizeof(T) * values.size() atIndex:idx];
}

template <typename T, typename Alloc>
inline void set_shader_arg(id<MTLComputeCommandEncoder> encoder,
                           const std::vector<T, Alloc>& values,
                           unsigned idx) {
  [encoder setBytes:values.data() length:sizeof(T) * values.size() atIndex:idx];
}

template <unsigned idx = 0, typename T>
inline void mtl_setArgs(id<MTLComputeCommandEncoder> encoder, const T& val) {
  set_shader_arg(encoder, val, idx);
}

template <unsigned idx = 0, typename T, typename... Args>
inline void mtl_setArgs(id<MTLComputeCommandEncoder> encoder,
                        const T& val,
                        Args&&... args) {
  set_shader_arg(encoder, val, idx);
  mtl_setArgs<idx + 1>(encoder, std::forward<Args>(args)...);
}

inline void mtl_dispatch1DJob(id<MTLComputeCommandEncoder> encoder,
                              id<MTLComputePipelineState> cplState,
                              NSUInteger length) {
  const auto maxThreadsPerGroup = [cplState maxTotalThreadsPerThreadgroup];
  const NSUInteger size = std::max<NSUInteger>(length, 1);
  const NSUInteger tg = std::min<NSUInteger>(size, maxThreadsPerGroup);
  [encoder dispatchThreads:MTLSizeMake(size, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

// Dispatches a grid whose threads read their position from
// thread_position_in_grid, which avoids the div/mod a flat index needs. The
// threadgroup fills the trailing dimensions first and never exceeds the
// pipeline's thread limit.
inline void mtl_dispatch3DJob(id<MTLComputeCommandEncoder> encoder,
                              id<MTLComputePipelineState> cplState,
                              NSUInteger x,
                              NSUInteger y,
                              NSUInteger z) {
  const auto maxThreadsPerGroup = [cplState maxTotalThreadsPerThreadgroup];
  x = std::max<NSUInteger>(x, 1);
  y = std::max<NSUInteger>(y, 1);
  z = std::max<NSUInteger>(z, 1);
  const NSUInteger tgX = std::min<NSUInteger>(x, maxThreadsPerGroup);
  const NSUInteger tgY = std::min<NSUInteger>(
      y, std::max<NSUInteger>(1, maxThreadsPerGroup / tgX));
  const NSUInteger tgZ = std::min<NSUInteger>(
      z, std::max<NSUInteger>(1, maxThreadsPerGroup / (tgX * tgY)));
  [encoder dispatchThreads:MTLSizeMake(x, y, z)
      threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
}

// Apple Silicon Metal 3.2+/4 natively supports Tier 2 indirect GPU virtual
// address tables (`buffer.gpuAddress`), so multi-tensor foreach dispatch is
// always available without allocating an MTLArgumentEncoder.
inline constexpr bool argumentEncodersAvailable(id<MTLFunction>) {
  return true;
}

// Zero-allocation Metal 3+/4 direct GPU virtual address pointer table for
// multi-tensor kernels. Packs 64-bit `buffer.gpuAddress` values inline and
// binds them via `setBytes:` (<= 4096 bytes) without allocating a per-launch
// MTLArgumentEncoder or MTLBuffer, while declaring resource residency via
// `useResource:usage:`.
template <size_t MaxSlots = 256>
class GpuAddressTable {
 public:
  explicit GpuAddressTable(id<MTLComputeCommandEncoder> computeEncoder)
      : computeEncoder_(computeEncoder) {
    addresses_.fill(0);
  }

  void clear() {
    addresses_.fill(0);
    used_slots_ = 0;
  }

  void bind(size_t index,
            id<MTLBuffer> storage,
            uint64_t byte_offset = 0,
            MTLResourceUsage usage =
                MTLResourceUsageRead | MTLResourceUsageWrite) {
    if (index >= MaxSlots) {
      TP_THROW(RuntimeError,
               "GpuAddressTable slot index ",
               index,
               " exceeds capacity ",
               MaxSlots);
    }
    addresses_[index] =
        storage != nil ? ([storage gpuAddress] + byte_offset) : 0ULL;
    if (index + 1 > used_slots_) {
      used_slots_ = index + 1;
    }
    if (storage != nil) {
      [computeEncoder_ useResource:storage usage:usage];
    }
  }

  const uint64_t* data() const {
    return addresses_.data();
  }

  size_t byteSize(size_t slot_count = MaxSlots) const {
    return std::min(slot_count, MaxSlots) * sizeof(uint64_t);
  }

  void bindToEncoder(unsigned buffer_index,
                     size_t slot_count = MaxSlots,
                     id<MTLDevice> device = nil) const {
    const size_t bytes = byteSize(slot_count);
    if (bytes <= 4096) {
      [computeEncoder_ setBytes:addresses_.data()
                         length:bytes
                        atIndex:buffer_index];
      return;
    }
    id<MTLDevice> dev = device != nil ? device : [computeEncoder_ device];
    id<MTLBuffer> buf =
        [[dev newBufferWithBytes:addresses_.data()
                          length:bytes
                         options:MTLResourceStorageModeShared] autorelease];
    [computeEncoder_ setBuffer:buf offset:0 atIndex:buffer_index];
  }

 private:
  id<MTLComputeCommandEncoder> computeEncoder_ = nil;
  std::array<uint64_t, MaxSlots> addresses_{};
  size_t used_slots_ = 0;
};

// Multi-tensor argument-buffer packer backed directly by Metal 3+/4 64-bit
// `MTLBuffer.gpuAddress` device pointers (no per-launch MTLArgumentEncoder).
// On Apple Silicon Tier 2 argument buffers, `metal::array<device T*, N>`
// fields lay out contiguously as 8-byte GPU virtual addresses indexed by slot.
class ForeachArguments {
 public:
  static constexpr NSUInteger kDefaultSlotCapacity = 256;

  // `computeEncoder` is borrowed for the lifetime of this object.
  // `func` is accepted for call-site compatibility and is not queried for an
  // MTLArgumentEncoder.
  ForeachArguments(id<MTLComputeCommandEncoder> computeEncoder,
                   id<MTLFunction> /*func*/,
                   id<MTLDevice> device,
                   NSUInteger slot_capacity = kDefaultSlotCapacity)
      : computeEncoder_(computeEncoder),
        device_(device),
        slot_capacity_(slot_capacity),
        bytes_(slot_capacity * sizeof(uint64_t)) {}

  ~ForeachArguments() = default;
  ForeachArguments(const ForeachArguments&) = delete;
  ForeachArguments& operator=(const ForeachArguments&) = delete;

  // Allocates a fresh zero-initialized pointer table buffer for one launch's
  // bindings (unbound slots read as null device pointers).
  id<MTLBuffer> buffer() const {
    id<MTLBuffer> argument_buffer =
        [[device_ newBufferWithLength:bytes_
                              options:MTLResourceStorageModeShared] autorelease];
    if (!argument_buffer) {
      TP_THROW(RuntimeError,
               "Failed to allocate Metal foreach pointer table buffer (",
               static_cast<size_t>(bytes_),
               " bytes)");
    }
    std::memset(argument_buffer.contents, 0, bytes_);
    current_slots_ = static_cast<uint64_t*>(argument_buffer.contents);
    return argument_buffer;
  }

  // Writes `storage.gpuAddress + offset` directly into slot `index` of the
  // most recently allocated buffer and declares residency/hazard usage on the
  // compute encoder.
  void bind(NSUInteger index,
            id<MTLBuffer> storage,
            NSUInteger offset = 0) const {
    if (!current_slots_) {
      TP_THROW(RuntimeError,
               "ForeachArguments::bind called before ForeachArguments::buffer");
    }
    if (index >= slot_capacity_) {
      TP_THROW(RuntimeError,
               "ForeachArguments slot index ",
               static_cast<size_t>(index),
               " exceeds capacity ",
               static_cast<size_t>(slot_capacity_));
    }
    current_slots_[index] =
        storage != nil ? ([storage gpuAddress] + offset) : 0ULL;
    if (storage != nil) {
      [computeEncoder_ useResource:storage
                             usage:MTLResourceUsageRead |
                                   MTLResourceUsageWrite];
    }
  }

 private:
  id<MTLComputeCommandEncoder> computeEncoder_ = nil;
  id<MTLDevice> device_ = nil;
  NSUInteger slot_capacity_ = kDefaultSlotCapacity;
  NSUInteger bytes_ = kDefaultSlotCapacity * sizeof(uint64_t);
  mutable uint64_t* current_slots_ = nullptr;
};

// Runs an encoding block against the stream that owns `queue`, keeping
// launches from interleaving. The block runs on the calling thread under the
// lock the stream attached to the queue: handing every launch to the queue's
// worker costs a thread handoff, and the lock provides the same exclusion
// without one. Exceptions reach the caller as they would from any other call.
//
// A queue without a lock is not a stream queue; it keeps its own ordering.
inline void run_serialized(dispatch_queue_t queue, void (^block)()) {
  auto* lock = static_cast<std::mutex*>(dispatch_get_context(queue));
  if (!lock) {
    dispatch_sync(queue, block);
    return;
  }
  std::lock_guard<std::mutex> guard(*lock);
  block();
}

} // namespace mps
} // namespace tensorplay
