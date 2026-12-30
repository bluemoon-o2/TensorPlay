#pragma once

#include "Allocator.h"
#include "Macros.h"
#include "backend/mps/MPSDevice.h"

#include <cstddef>
#include <cstdint>

#include <sys/types.h>

#ifndef MB
#define MB(x) ((static_cast<size_t>(x)) * 1048576UL)
#endif

namespace tensorplay {
namespace mps {

// Public interface to the MPS unified-memory caching allocator.
//
// Allocates small and medium tensors via sub-allocated placement MTLHeaps
// backed by an MTLResidencySet, large tensors via pooled MTLBuffers with
// bounded best-fit reuse, tracks asynchronous reclamation through
// per-stream monotonic MTLSharedEvent timeline fences, and emits profiler
// memory-event records when memory profiling is active.
//
// No Metal or Objective-C types appear in this header so it remains usable
// from plain C++ translation units.
class P10_API IMPSAllocator : public Allocator {
 public:
  // Reclaims ready pending buffers whose GPU timeline fences have completed
  // and releases cached standalone buffers and empty heaps back to Metal.
  virtual void freeInactiveBuffers() const = 0;

  // Requested (pre-alignment) byte size of the buffer backing `ptr`, or -1 if
  // `ptr` is not tracked by the MPS allocator.
  virtual ssize_t getUnalignedBufferSize(const void* ptr) const = 0;

  // Unique identifier of the buffer backing `ptr`, or 0 if not tracked.
  virtual uint64_t getBufferId(const void* ptr) const = 0;

  // Whether the buffer backing `ptr` uses shared (host-visible) storage.
  virtual bool isSharedBuffer(const void* ptr) const = 0;

  // Total bytes currently reserved from Metal across all live heaps and
  // pooled large buffers.
  virtual size_t getTotalAllocatedMemory() const = 0;

  // Bytes currently occupied by live tensors (cached blocks excluded).
  virtual size_t getCurrentAllocatedMemory() const = 0;

  // Real bytes currently allocated by Metal for this process
  // ([MTLDevice currentAllocatedSize]).
  virtual size_t getDriverAllocatedMemory() const = 0;

  // Recommended maximum working set size for the current Metal device.
  virtual size_t getRecommendedMaxMemory() const = 0;

  // Caps this process at `fraction` times the device's recommended maximum
  // working set; allocations past the cap fail with an out-of-memory error
  // after reclaiming ready pending buffers and releasing unused caches.
  // Zero means no cap. Accepted range is [0, 2].
  virtual void setMemoryFraction(double fraction) = 0;

  // How far, in megabytes, live allocations still sit below the low-watermark
  // threshold used to trigger adaptive command buffer commits. Zero indicates
  // memory pressure.
  virtual ssize_t getLowWatermarkValue() const = 0;

  // Peak bytes owned by live tensors since the last reset.
  virtual size_t getPeakAllocatedMemory() const = 0;

  // Peak bytes reserved from Metal since the last reset, cached pools
  // included.
  virtual size_t getPeakTotalAllocatedMemory() const = 0;

  // Resets both peak counters to their current values.
  virtual void resetPeakMemoryStats() = 0;

  // Fraction most recently passed to setMemoryFraction(); 0 means no cap.
  virtual double getMemoryFraction() const = 0;

  // Returns a previously allocated block to the allocator, deferring reuse
  // behind per-stream GPU timeline fences when work is in flight.
  virtual void freeBuffer(void* ptr) = 0;

  // Returns the MTLBuffer backing `ptr` as an opaque pointer (bit-castable
  // to id<MTLBuffer>), or nullptr when `ptr` is not MPS-managed.
  virtual void* getMTLBuffer(const void* ptr) const = 0;

  // Synchronizes streams with pending frees, reclaims all pending blocks, and
  // releases every cached large buffer and empty heap back to Metal.
  virtual void emptyCache() = 0;

  // Wraps an existing page-aligned host allocation in a zero-copy shared
  // MTLBuffer (unified memory). Both `ptr` and `nbytes` must be multiples of
  // the system VM page size (16 KiB on Apple Silicon). If `host_deleter` is
  // provided, it is invoked with `host_ctx` once the returned DataPtr is
  // released and Metal finishes executing any GPU work referencing the buffer.
  virtual DataPtr allocateFromHostNoCopy(
      void* ptr,
      size_t nbytes,
      DeleterFnPtr host_deleter = nullptr,
      void* host_ctx = nullptr) = 0;

  // Allocates page-aligned host memory and wraps it in a zero-copy shared
  // MTLBuffer suitable for pinned unified transfers and paged caches.
  virtual DataPtr allocatePinnedHost(size_t nbytes) = 0;

  // Returns the allocator's opaque MTLResidencySet handle (bit-castable to
  // id<MTLResidencySet>), or nullptr if residency sets are unavailable.
  virtual void* getResidencySet() const = 0;
};

// Returns the process-wide MPS caching allocator.
P10_API IMPSAllocator* getIMPSAllocator();

// Returns the MTLBuffer (as an opaque pointer, bit-castable to id<MTLBuffer>)
// backing a host-visible pointer previously handed out by the MPS allocator.
// Returns nullptr when the pointer is not MPS-managed.
P10_API void* getMTLBufferFromPointer(const void* ptr);

} // namespace mps

// Global-namespace entry point used by getAllocator(DeviceType::MPS).
P10_API Allocator* getMPSAllocator();

#if defined(USE_MPS) && !defined(USE_CUDA)
// Host-visible 16 KiB page-aligned pinned allocator backed by zero-copy shared
// MTLBuffers so CPU tensors allocated with pin_memory=True can participate in
// asynchronous Metal GPU blits without staging copies or host syncs.
P10_API Allocator* getPinnedMemoryAllocator();
#endif

} // namespace tensorplay
