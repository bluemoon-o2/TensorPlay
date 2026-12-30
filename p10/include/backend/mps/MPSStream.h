#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "Device.h"
#include "Macros.h"
#include "Stream.h"
#include "backend/mps/MPSDevice.h"

#ifdef __OBJC__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <Metal/Metal.h>
#pragma clang diagnostic pop

// Forward-declare MPSGraph / MPSCommandBuffer types to keep MPSStream.h lean.
// Translation units that invoke MPSGraph methods directly should include
// OperationUtils.h or MPSGraphBridge.h.
@class MPSCommandBuffer;
@class MPSGraph;
@class MPSGraphExecutionDescriptor;
@class MPSGraphCompilationDescriptor;

typedef MPSCommandBuffer* MPSCommandBuffer_t;
typedef id<MTLCommandBuffer> MTLCommandBuffer_t;
typedef id<MTLCommandQueue> MTLCommandQueue_t;
typedef id<MTLComputeCommandEncoder> MTLComputeCommandEncoder_t;
typedef id<MTLSharedEvent> MTLSharedEvent_t;
typedef MTLSharedEventListener* MTLSharedEventListener_t;
typedef id<MTLDevice> MTLDevice_t;
typedef id<MTLBuffer> MTLBuffer_t;
typedef id MTLObject_t;
#else
#include <dispatch/dispatch.h>
typedef void* MPSCommandBuffer_t;
typedef void* MTLCommandBuffer_t;
typedef void* MPSGraph;
typedef void* MPSGraphExecutionDescriptor;
typedef void* MPSGraphCompilationDescriptor;
typedef void* MTLCommandQueue_t;
typedef void* MTLComputeCommandEncoder_t;
typedef void* MTLSharedEvent_t;
typedef void* MTLSharedEventListener_t;
typedef void* MTLDevice_t;
typedef void* MTLBuffer_t;
typedef void* MTLCommandBufferHandler;
typedef void* NSDictionary;
typedef void* MTLObject_t;
#define nil NULL
#endif

namespace tensorplay {
namespace mps {

//-----------------------------------------------------------------
//  MPSStream
//-----------------------------------------------------------------

enum class SyncType {
  NONE,                 // no commit to command buffer
  COMMIT,               // commit and flush the command buffer
  COMMIT_AND_WAIT,      // flush and wait for command buffer execution to finish
  COMMIT_AND_CONTINUE,  // commit and continue with a new underlying command buffer
  COMMIT_ADAPTIVE,      // commit adaptively based on available memory
};

class P10_API MPSStream {
 public:
  enum Unchecked { UNCHECKED };

  // Construct an MPSStream from a Stream; throws if not an MPS stream.
  explicit MPSStream(Stream stream);

  ~MPSStream();

  MPSStream(const MPSStream&) = delete;
  MPSStream& operator=(const MPSStream&) = delete;

  MTLCommandQueue_t commandQueue() const {
    return _commandQueue;
  }

  dispatch_queue_t queue() const {
    return _serialQueue;
  }

  // Per-stream serialization mutex shared with run_serialized(queue(), ...).
  // All stream encoding, event signaling, and synchronization must hold this
  // mutex to prevent concurrent mutations of active command buffers/encoders.
  std::mutex& mutex() const {
    return *_streamMutex;
  }

  // Stream identifier: 0 = default stream, 1..streamPoolSize() = pool streams.
  uint32_t streamId() const {
    return static_cast<uint32_t>(_stream.id());
  }

  MPSCommandBuffer_t commandBuffer();
  // Returns the active command buffer typed as id<MTLCommandBuffer>, usable in
  // pure-Metal translation units without including MPSGraph headers.
  MTLCommandBuffer_t metalCommandBuffer();
  MTLComputeCommandEncoder_t commandEncoder();
  void endKernelCoalescing();
  void synchronize(SyncType syncType);

  /// Device buffer a kernel can use to report an asynchronous validation
  /// failure; the report is raised by the wait that drains the work. Layout is
  /// [reported, value, dimension size, reserved] as 64-bit words.
  MTLBuffer_t errorBuffer() const {
    return _errorBuffer;
  }

  /// True while this stream holds work that has not been waited on yet, either
  /// still being encoded or already committed. A host read of shared storage
  /// only has to wait when this is set.
  bool hasPendingWork() const {
    return _pendingWork.load(std::memory_order_acquire);
  }

  //-----------------------------------------------------------------
  //  Per-stream monotonic MTLSharedEvent timeline fence
  //-----------------------------------------------------------------

  // Lock-free read of the most recently issued fence value on this stream
  // (0 if no fence has been signaled yet).
  uint64_t currentFenceValue() const {
    return _fenceCounter.load(std::memory_order_acquire);
  }

  // Thread-safe: acquires the stream mutex and returns a monotonic timeline
  // fence value guaranteed to complete only after all work currently encoded on
  // this stream finishes. On the active Metal 3 lane, defers encoding the
  // underlying MTLSharedEvent signal until the command buffer commits so
  // frequent buffer frees never break compute-encoder coalescing.
  // Locking rule: do NOT hold allocator mutexes when calling signalFence().
  uint64_t signalFence();

  // Lock-free read of the highest fence value already committed to a GPU queue.
  uint64_t committedFenceValue() const {
    return _committedFence.load(std::memory_order_acquire);
  }

  // Lock-free read of the highest fence value known completed on CPU (without
  // querying the underlying MTLSharedEvent).
  uint64_t completedFenceHint() const {
    return _completedFence.load(std::memory_order_acquire);
  }

  // Lock-free read of the highest fence value completed by the GPU
  // ([sharedEvent signaledValue] or CPU-completed synchronous wait).
  uint64_t completedFenceValue() const;

  //-----------------------------------------------------------------
  //  MTLResidencySet attachment (Metal 3.2+ and Metal 4 queues)
  //-----------------------------------------------------------------

  // Attaches/detaches an id<MTLResidencySet> (passed as opaque void*) to both
  // the Metal 3 MTLCommandQueue and Metal 4 MTL4CommandQueue (when available).
  void attachResidencySet(void* residency_set);
  void detachResidencySet(void* residency_set);

  //-----------------------------------------------------------------
  //  Metal 4 runtime lane (active when MPSDeviceCaps::hasMetal4)
  //-----------------------------------------------------------------

  // True when Metal 4 command infrastructure (MTL4CommandQueue, pooled
  // MTL4CommandAllocator, MTL4ArgumentTable) is initialized on this stream.
  bool hasMetal4() const {
    return _hasMetal4;
  }

#if defined(__OBJC__) && defined(__MAC_26_0)
  API_AVAILABLE(macos(26.0))
  id<MTL4CommandQueue> mtl4CommandQueue() const;

  // Begins recording into the stream's reusable MTL4CommandBuffer with a
  // pooled MTL4CommandAllocator if not already recording. Caller must hold
  // mutex().
  API_AVAILABLE(macos(26.0))
  id<MTL4CommandBuffer> mtl4CommandBuffer();

  API_AVAILABLE(macos(26.0))
  id<MTL4ArgumentTable> mtl4ArgumentTable() const;

  // Returns the active unified MTL4ComputeCommandEncoder (supporting both
  // compute dispatches and buffer blits in one pass) with the stream's
  // MTL4ArgumentTable bound. Caller must hold mutex().
  API_AVAILABLE(macos(26.0))
  id<MTL4ComputeCommandEncoder> mtl4ComputeEncoder();

  // Commits an externally encoded & finalized MTL4CommandBuffer onto this
  // stream's MTL4CommandQueue (bridging any pending Metal 3 work on GPU),
  // signals the timeline fence, updates stream state, and returns the fence
  // value. Caller must hold mutex().
  API_AVAILABLE(macos(26.0))
  uint64_t commitExternalMTL4CommandBuffer(id<MTL4CommandBuffer> cb);
#endif

  // Blocks the calling thread until this stream's timeline fence reaches at
  // least `target`. Lock-free on the fast path whenever `target` was already
  // committed to a GPU queue; otherwise acquires mutex() to flush uncommitted
  // work before waiting.
  void waitForFenceValue(uint64_t target);

  // Same as waitForFenceValue(), for callers that already hold mutex().
  void waitForFenceValueLocked(uint64_t target);

  // Encodes a GPU-side signal/wait on an external id<MTLSharedEvent> (passed
  // as opaque void*) on the active queue (Metal 4 queue when active, otherwise
  // Metal 3 command buffer). Caller must hold mutex().
  void encodeSignalSharedEvent(void* shared_event, uint64_t value);
  void encodeWaitSharedEvent(void* shared_event, uint64_t value);

  //-----------------------------------------------------------------
  //  Command Graph Capture Hooks (MPSCommandGraph)
  //-----------------------------------------------------------------

  // Lock-free check whether this stream is currently capturing a command graph.
  bool isCapturing() const {
    return _captureImpl.load(std::memory_order_acquire) != nullptr;
  }

  void* captureImpl() const {
    return _captureImpl.load(std::memory_order_acquire);
  }

  // Attaches/detaches an active MPSCommandGraph capture session on this stream.
  // Caller must hold mutex().
  void beginGraphCapture(void* capture_impl, MTLObject_t capture_encoder);
  void endGraphCapture();

  // Encodes an MPSGraph directly onto the active Metal 3 command buffer without
  // committing. Caller must hold mutex().
  void encodeMPSGraphLocked(MPSGraph* mpsGraph,
                            NSDictionary* feeds,
                            NSDictionary* results);

  // Ends the active MTL4ComputeCommandEncoder if open. Caller must hold mutex().
  void endMTL4Encoding();

  // Finalizes and commits any active MTL4CommandBuffer to the MTL4CommandQueue,
  // signaling the timeline fence. If `wait` is true, blocks until GPU completion.
  // Caller must hold mutex().
  void commitMTL4(bool wait = false);

  // Encodes a buffer-to-buffer copy on the Metal 4 compute encoder when the
  // stream is already recording on the Metal 4 lane, staying on the Metal 3
  // command buffer otherwise so eager or post-sync copies never trigger a
  // cross-queue Metal 3 <-> Metal 4 bridge. Caller must hold mutex().
  void copyMTL4(MTLBuffer_t srcBuffer,
                MTLBuffer_t dstBuffer,
                size_t length,
                size_t srcOffset,
                size_t dstOffset);

  void copy(MTLBuffer_t srcBuffer,
            MTLBuffer_t dstBuffer,
            size_t length,
            size_t srcOffset,
            size_t dstOffset,
            SyncType syncType = SyncType::NONE);
  void executeMPSGraph(MPSGraph* mpsGraph,
                       NSDictionary* feeds,
                       NSDictionary* results,
                       SyncType syncType = SyncType::NONE);
  void addCompletedHandler(MTLCommandBufferHandler block);

  /// Get the MPS device index that this stream is associated with.
  int device_index() const {
    return _stream.device_index();
  }

  MTLCommandQueue_t stream() const {
    return _commandQueue;
  }

  MTLDevice_t device() const;

  /// Explicit conversion to Stream.
  Stream unwrap() const {
    return _stream;
  }

  // Retains a Metal object until the active unretained Metal 3 command buffer
  // completes. Deduplicates hot repeated bindings in O(1). Caller holds mutex().
  void keepAliveLocked(MTLObject_t obj);

 private:
  static constexpr size_t kMTL4AllocatorPoolSize = 16;

  Stream _stream;
  MTLCommandQueue_t _commandQueue = nil;
  MTLBuffer_t _errorBuffer = nil;
  int64_t* _errorBufferContents = nullptr;
  MPSCommandBuffer_t _commandBuffer = nil;
  MPSCommandBuffer_t _prevCommandBuffer = nil;
  MTLCommandBuffer_t _metalCommandBuffer = nil;
  MTLCommandBuffer_t _prevMetalCommandBuffer = nil;
  MTLCommandBuffer_t _standbyCommandBuffer = nil;
  MTLComputeCommandEncoder_t _commandEncoder = nil;
  MPSGraphExecutionDescriptor* _executionDescriptor = nil;
  MPSGraphCompilationDescriptor* _compilationDescriptor = nil;
  dispatch_queue_t _serialQueue = nullptr;
  std::mutex* _streamMutex = nullptr;
  MTLSharedEvent_t _timelineEvent = nil;
  MTLSharedEventListener_t _timelineListener = nil;
  std::atomic<uint64_t> _fenceCounter{0};
  std::atomic<uint64_t> _committedFence{0};
  std::atomic<uint64_t> _completedFence{0};
  uint64_t _pendingCommitFence = 0;

  // Metal 4 lane objects stored as opaque id / void* for identical C++/ObjC++ layout.
  MTLObject_t _mtl4CommandQueue = nil;
  MTLObject_t _mtl4CommandBuffer = nil;
  MTLObject_t _mtl4ArgumentTable = nil;
  MTLObject_t _mtl4ComputeEncoder = nil;
  MTLObject_t _mtl4Allocators[kMTL4AllocatorPoolSize] = {};
  uint64_t _mtl4AllocatorFences[kMTL4AllocatorPoolSize] = {};
  size_t _mtl4AllocatorCursor = 0;
  uint64_t _mtl4LastFence = 0;
  uint64_t _mtl4PendingForM3 = 0;
  bool _hasMetal4 = false;
  bool _mtl4Recording = false;

  // Active MPSCommandGraph capture session (non-null while capturing).
  std::atomic<void*> _captureImpl{nullptr};
  MTLObject_t _captureEncoder = nil;

  // Reusable per-stream hazard-tracked MTLDispatchTypeConcurrent encoder proxy.
  MTLObject_t _concurrentEncoder = nil;
  // Reusable intra-command-buffer MTLFence for cross-encoder synchronization
  // and GPU-only MTLEvent for strict cross-command-buffer ordering when
  // allocator buffers use MTLResourceHazardTrackingModeUntracked.
  MTLObject_t _cbFence = nil;
  MTLObject_t _cbOrderEvent = nil;
  uint64_t _cbOrderValue = 0;
  bool _cbOrderPending = false;
  bool _cbFencePending = false;
  bool _commandBufferHasMPSWork = false;
  bool _metalCBExternalUsed = false;
  bool _useConcurrentEncoder = true;
  bool _useUnretainedCB = true;
  bool _metalCBIsUnretained = false;

  // Userspace resource retention for commandBufferWithUnretainedReferences.
  std::vector<MTLObject_t> _cbKeepAlive;
  void* _recentRetained[32] = {};
  uint32_t _recentRetainedCount = 0;

  // CommitAndContinue is enabled by default.
  bool _enableCommitAndContinue = true;
  // Set when work is encoded and cleared once a wait has drained the stream;
  // shared storage is only safe to read from the host when clear.
  std::atomic<bool> _pendingWork{false};

  // Use synchronize() to access any of these commit functions outside MPSStream.
  MTLCommandBuffer_t newMetalCommandBufferLocked();
  MTLCommandBuffer_t activeMetalCommandBuffer();
  void endKernelCoalescingLocked(bool forCommit);
  void encodeCBOrderSignalLocked(MTLCommandBuffer_t cb);
  void encodeCBOrderWaitLocked(MTLCommandBuffer_t cb);
  void releaseKeepAliveLocked();
  void attachKeepAliveToCB(MTLCommandBuffer_t cb);
  uint64_t encodePendingCommitFenceLocked();
  void markFenceCommitted(uint64_t val);
  void markFenceCompleted(uint64_t val);
  void flushForFenceLocked(uint64_t target);
  void commit();
  void commitAndWait();
  void commitAndContinue();
  void flush();
  void waitTimelineEvent(uint64_t target);
  // Raises a failure reported by a kernel, after the work that wrote it has
  // completed. Clears the report so the next wait starts clean.
  void checkError();
};

/**
 * Get the current MPS stream for this thread. Returns the default stream if no
 * other stream has been set with `setCurrentMPSStream()`.
 */
P10_API MPSStream* getCurrentMPSStream();

/**
 * Set the current MPS stream for this thread. Kernels that call
 * `getCurrentMPSStream()` will enqueue their work onto this stream. Passing
 * nullptr sets to the default stream.
 */
P10_API void setCurrentMPSStream(MPSStream* stream);

/**
 * Get the default MPS stream.
 */
P10_API MPSStream* getDefaultMPSStream();

/**
 * Wait until the work queued on the current stream has run. MPS storage is
 * mapped into the host address space, so a CPU loop that reads or writes a
 * tensor's elements is only sound once no launch still holds that storage.
 */
P10_API void synchronizeHostAccess();

/**
 * Get a stream from the pool. There are 32 streams in the pool which live for
 * the lifetime of a process. The stream returned by this function is chosen
 * in round-robin order. Note: The default stream is not in the pool.
 */
P10_API MPSStream* getStreamFromPool();

/**
 * Resolve a backend-agnostic Stream value to the matching MPSStream. The
 * default stream (id 0) and pool streams (ids 1..32) are recognized; any
 * other id falls back to the default stream.
 */
P10_API MPSStream* getStreamFromStream(const Stream& stream);

/**
 * Lookup an already-created stream by id (0 = default, 1..32 = pool) without
 * lazily initializing the stream pool. Returns nullptr if not created or out
 * of range.
 */
P10_API MPSStream* getActiveMPSStreamById(uint32_t id);

/**
 * Register a process-wide MTLResidencySet (opaque void*): attaches it to all
 * existing streams and automatically attaches it to any lazily created pool
 * streams constructed later.
 */
P10_API void registerResidencySet(void* residency_set);

/**
 * Unregister a process-wide MTLResidencySet: detaches it from all existing
 * streams and removes it from future stream attachment.
 */
P10_API void unregisterResidencySet(void* residency_set);

/**
 * Synchronize the default stream and any pool streams created so far.
 */
P10_API void synchronizeAllMPSStreams(SyncType syncType);

/**
 * How many reusable streams the device's pool holds. Stream ids run from 1 to
 * this value; 0 always names the device's default stream.
 */
P10_API uint32_t streamPoolSize();

/**
 * Id of a stream taken from the pool in round-robin order.
 */
P10_API uint32_t getStreamFromPoolId();

/**
 * Id of the calling thread's current stream.
 */
P10_API uint32_t getCurrentStreamId();

/**
 * Makes `id` the calling thread's current stream. Returns false, without
 * changing anything, when no stream exists for that id.
 */
P10_API bool setCurrentStreamId(uint32_t id);

/**
 * Waits on the stream `id` names, leaving the calling thread's current stream
 * untouched. An idle stream is not waited on.
 */
P10_API void synchronizeStreamId(uint32_t id, SyncType syncType);

/**
 * Whether the stream `id` names still holds work that has not been waited on.
 */
P10_API bool streamHasPendingWork(uint32_t id);

/**
 * Compiler-verified per-slot buffer access bitmasks (bits 0..30) for a compute
 * pipeline state, shared between MPSGraphCapture and MPSStream concurrent
 * dispatch hazard tracking.
 */
struct MPSSlotAccessMask {
  uint32_t read_mask = 0;
  uint32_t write_mask = 0;
  bool known = false;
};

/**
 * Registers known read/write buffer slot masks for a compute pipeline state
 * (opaque void* pointing to id<MTLComputePipelineState>) to bypass reflection
 * probing on first concurrent dispatch.
 */
P10_API void mpsRegisterPsoAccessMask(void* pso,
                                      uint32_t read_mask,
                                      uint32_t write_mask);

/**
 * Looks up (and optionally resolves via MTLComputePipelineReflection when
 * `allow_probe` is true) the buffer slot access masks for a compute pipeline
 * state. Eager concurrent dispatch passes `allow_probe = false` so unregistered
 * pipelines never trigger synchronous shader compilation probes.
 */
P10_API MPSSlotAccessMask mpsLookupPsoAccessMask(void* device,
                                                 void* pso,
                                                 uint8_t dispatch_kind,
                                                 uint32_t tg_width,
                                                 uint32_t slot_count,
                                                 uint32_t bytes_mask,
                                                 bool allow_probe = false);

//-----------------------------------------------------------------
//  MPSStreamImpl
//-----------------------------------------------------------------

class P10_API MPSStreamImpl {
 public:
  /**
   * Gets single instance of the default MPSStream.
   */
  static MPSStream* getInstance();

 private:
  MPSStreamImpl();
};

} // namespace mps
} // namespace tensorplay
