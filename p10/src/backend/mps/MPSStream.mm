#include "backend/mps/MPSStream.h"
#include "backend/mps/MPSGraphBridge.h"
#include "backend/mps/MPSGraphCapture.h"
#include "backend/mps/MPSAllocator.h"
#include "Exception.h"

#include <objc/runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

//-----------------------------------------------------------------
//  TPMetalConcurrentComputeEncoder
//
// Zero-allocation reusable MTLComputeCommandEncoder proxy backed by
// MTLDispatchTypeConcurrent. Tracks per-slot buffer bindings and active wave
// read/write sets using compiler-verified MTLComputePipelineReflection masks
// (with strict serial barriers before and after any unknown pipeline,
// texture, indirect dispatch, or useResource: argument buffer).
//-----------------------------------------------------------------

@interface TPMetalConcurrentComputeEncoder : NSObject <MTLComputeCommandEncoder> {
 @public
  tensorplay::mps::MPSStream* _stream;
  bool _retainBindings;
  id<MTLComputeCommandEncoder> _raw;
  id<MTLDevice> _dev;
  void* _errBuf;

  Class _cachedClass;
  SEL _selSetPso;
  SEL _selSetBuf;
  SEL _selSetBufOff;
  SEL _selSetBytes;
  SEL _selSetTgMem;
  SEL _selDispTg;
  SEL _selDispThr;
  SEL _selBarrier;
  void (*_fnSetPso)(id, SEL, id<MTLComputePipelineState>);
  void (*_fnSetBuf)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger);
  void (*_fnSetBufOff)(id, SEL, NSUInteger, NSUInteger);
  void (*_fnSetBytes)(id, SEL, const void*, NSUInteger, NSUInteger);
  void (*_fnSetTgMem)(id, SEL, NSUInteger, NSUInteger);
  void (*_fnDispTg)(id, SEL, MTLSize, MTLSize);
  void (*_fnDispThr)(id, SEL, MTLSize, MTLSize);
  void (*_fnBarrier)(id, SEL, MTLBarrierScope);

  id<MTLComputePipelineState> _curPso;
  id<MTLComputePipelineState> _lastMaskPso;
  tensorplay::mps::MPSSlotAccessMask _lastMask;

  void* _slotBuf[31];
  uint32_t _bufMask;
  uint32_t _bytesMask;
  uint32_t _sincePsoBufMask;
  uint32_t _sincePsoBytesMask;

  void* _waveReads[128];
  void* _waveWrites[128];
  uint32_t _nWaveReads;
  uint32_t _nWaveWrites;
  bool _hasDispatched;
  bool _hasUntrackedResource;
  bool _hasTexture;
  bool _forceNextBarrier;
}
- (void)beginWithRawEncoder:(id<MTLComputeCommandEncoder>)raw
                     stream:(tensorplay::mps::MPSStream*)stream
             retainBindings:(BOOL)retainBindings
                     device:(id<MTLDevice>)device
                errorBuffer:(id<MTLBuffer>)errorBuffer;
- (void)endEncodingWithFence:(id<MTLFence>)fence;
@end

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
@implementation TPMetalConcurrentComputeEncoder

- (instancetype)init {
  self = [super init];
  if (self) {
    _stream = nullptr;
    _retainBindings = false;
    _raw = nil;
    _dev = nil;
    _errBuf = nullptr;
    _cachedClass = Nil;
    _selSetPso = @selector(setComputePipelineState:);
    _selSetBuf = @selector(setBuffer:offset:atIndex:);
    _selSetBufOff = @selector(setBufferOffset:atIndex:);
    _selSetBytes = @selector(setBytes:length:atIndex:);
    _selSetTgMem = @selector(setThreadgroupMemoryLength:atIndex:);
    _selDispTg = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
    _selDispThr = @selector(dispatchThreads:threadsPerThreadgroup:);
    _selBarrier = @selector(memoryBarrierWithScope:);
    _fnSetPso = nullptr;
    _fnSetBuf = nullptr;
    _fnSetBufOff = nullptr;
    _fnSetBytes = nullptr;
    _fnSetTgMem = nullptr;
    _fnDispTg = nullptr;
    _fnDispThr = nullptr;
    _fnBarrier = nullptr;
    _curPso = nil;
    _lastMaskPso = nil;
    _lastMask = {};
    std::memset(_slotBuf, 0, sizeof(_slotBuf));
    _bufMask = 0u;
    _bytesMask = 0u;
    _sincePsoBufMask = 0u;
    _sincePsoBytesMask = 0u;
    _nWaveReads = 0u;
    _nWaveWrites = 0u;
    _hasDispatched = false;
    _hasUntrackedResource = false;
    _hasTexture = false;
    _forceNextBarrier = false;
  }
  return self;
}

- (void)dealloc {
  if (_raw) {
    [_raw release];
    _raw = nil;
  }
  [super dealloc];
}

- (void)beginWithRawEncoder:(id<MTLComputeCommandEncoder>)raw
                     stream:(tensorplay::mps::MPSStream*)stream
             retainBindings:(BOOL)retainBindings
                     device:(id<MTLDevice>)device
                errorBuffer:(id<MTLBuffer>)errorBuffer {
  _stream = stream;
  _retainBindings = (retainBindings != NO) && (stream != nullptr);
  if (_raw != raw) {
    [_raw release];
    _raw = [raw retain];
  }
  _dev = device;
  _errBuf = (__bridge void*)errorBuffer;
  Class cls = object_getClass(_raw);
  if (cls != _cachedClass) {
    _cachedClass = cls;
    _fnSetPso = reinterpret_cast<void (*)(id, SEL, id<MTLComputePipelineState>)>(
        class_getMethodImplementation(cls, _selSetPso));
    _fnSetBuf = reinterpret_cast<void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger)>(
        class_getMethodImplementation(cls, _selSetBuf));
    _fnSetBufOff = reinterpret_cast<void (*)(id, SEL, NSUInteger, NSUInteger)>(
        class_getMethodImplementation(cls, _selSetBufOff));
    _fnSetBytes = reinterpret_cast<void (*)(id, SEL, const void*, NSUInteger, NSUInteger)>(
        class_getMethodImplementation(cls, _selSetBytes));
    _fnSetTgMem = reinterpret_cast<void (*)(id, SEL, NSUInteger, NSUInteger)>(
        class_getMethodImplementation(cls, _selSetTgMem));
    _fnDispTg = reinterpret_cast<void (*)(id, SEL, MTLSize, MTLSize)>(
        class_getMethodImplementation(cls, _selDispTg));
    _fnDispThr = reinterpret_cast<void (*)(id, SEL, MTLSize, MTLSize)>(
        class_getMethodImplementation(cls, _selDispThr));
    _fnBarrier = reinterpret_cast<void (*)(id, SEL, MTLBarrierScope)>(
        class_getMethodImplementation(cls, _selBarrier));
  }
  _curPso = nil;
  _lastMaskPso = nil;
  _lastMask = {};
  _bufMask = 0u;
  _bytesMask = 0u;
  _sincePsoBufMask = 0u;
  _sincePsoBytesMask = 0u;
  _nWaveReads = 0u;
  _nWaveWrites = 0u;
  _hasDispatched = false;
  _hasUntrackedResource = false;
  _hasTexture = false;
  _forceNextBarrier = false;
}

- (void)prepareDispatchKind:(uint8_t)kind
                     tgSize:(MTLSize)tg
                   indirect:(BOOL)isIndirect {
  const MTLBarrierScope barrier_scope =
      _hasTexture ? (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)
                  : MTLBarrierScopeBuffers;
  tensorplay::mps::MPSSlotAccessMask access{};
  if (!isIndirect && !_hasUntrackedResource && !_hasTexture && _curPso != nil) {
    if (_curPso == _lastMaskPso) {
      access = _lastMask;
    } else {
      const uint32_t active_mask =
          (_sincePsoBufMask | _sincePsoBytesMask) != 0u
              ? (_sincePsoBufMask | _sincePsoBytesMask)
              : (_bufMask | _bytesMask);
      const uint32_t b_mask =
          (_sincePsoBufMask | _sincePsoBytesMask) != 0u ? _sincePsoBytesMask
                                                        : _bytesMask;
      const uint32_t slot_count = static_cast<uint32_t>(__builtin_popcount(active_mask));
      const uint32_t tg_w =
          static_cast<uint32_t>(tg.width * tg.height * tg.depth);
      // Cache-only lookup: never trigger synchronous pipeline compilation on
      // unregistered kernels during eager dispatch.
      access = tensorplay::mps::mpsLookupPsoAccessMask(
          (__bridge void*)_dev, (__bridge void*)_curPso, kind, tg_w, slot_count,
          b_mask, /*allow_probe=*/false);
      _lastMaskPso = _curPso;
      _lastMask = access;
    }
  }

  if (!access.known || _hasUntrackedResource || _hasTexture || isIndirect) {
    if (_hasDispatched) {
      _fnBarrier(_raw, _selBarrier, barrier_scope);
    }
    _nWaveReads = 0u;
    _nWaveWrites = 0u;
    _forceNextBarrier = true;
    _hasDispatched = true;
    return;
  }

  void* cur_r[31];
  void* cur_w[31];
  uint32_t nR = 0u;
  uint32_t nW = 0u;
  uint32_t touched = _bufMask & (access.read_mask | access.write_mask);
  // Also include any bound buffers in slots not reported by reflection
  // conservatively as read+write when active on this PSO.
  const uint32_t extra = _sincePsoBufMask & ~(access.read_mask | access.write_mask);
  uint32_t mask = touched | extra;
  while (mask != 0u) {
    const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(mask));
    const uint32_t bit = 1u << idx;
    mask &= (mask - 1u);
    void* b = _slotBuf[idx];
    if (!b || b == _errBuf) {
      continue;
    }
    const bool is_extra = (extra & bit) != 0u;
    if (is_extra || (access.read_mask & bit) != 0u) {
      cur_r[nR++] = b;
    }
    if (is_extra || (access.write_mask & bit) != 0u) {
      cur_w[nW++] = b;
    }
  }

  bool need_barrier = _forceNextBarrier;
  if (!need_barrier && _hasDispatched) {
    // RAW: cur_r intersects _waveWrites
    for (uint32_t i = 0u; i < nR && !need_barrier; ++i) {
      void* b = cur_r[i];
      for (uint32_t j = 0u; j < _nWaveWrites; ++j) {
        if (_waveWrites[j] == b) {
          need_barrier = true;
          break;
        }
      }
    }
    // WAW & WAR: cur_w intersects _waveWrites or _waveReads
    for (uint32_t i = 0u; i < nW && !need_barrier; ++i) {
      void* b = cur_w[i];
      for (uint32_t j = 0u; j < _nWaveWrites; ++j) {
        if (_waveWrites[j] == b) {
          need_barrier = true;
          break;
        }
      }
      if (!need_barrier) {
        for (uint32_t j = 0u; j < _nWaveReads; ++j) {
          if (_waveReads[j] == b) {
            need_barrier = true;
            break;
          }
        }
      }
    }
    if (!need_barrier &&
        (_nWaveReads + nR > 128u || _nWaveWrites + nW > 128u)) {
      need_barrier = true;
    }
  }

  if (need_barrier) {
    if (_hasDispatched) {
      _fnBarrier(_raw, _selBarrier, barrier_scope);
    }
    _nWaveReads = 0u;
    _nWaveWrites = 0u;
    _forceNextBarrier = false;
  }

  for (uint32_t i = 0u; i < nR; ++i) {
    void* b = cur_r[i];
    bool dup = false;
    for (uint32_t j = 0u; j < _nWaveReads; ++j) {
      if (_waveReads[j] == b) {
        dup = true;
        break;
      }
    }
    if (!dup && _nWaveReads < 128u) {
      _waveReads[_nWaveReads++] = b;
    }
  }
  for (uint32_t i = 0u; i < nW; ++i) {
    void* b = cur_w[i];
    bool dup = false;
    for (uint32_t j = 0u; j < _nWaveWrites; ++j) {
      if (_waveWrites[j] == b) {
        dup = true;
        break;
      }
    }
    if (!dup && _nWaveWrites < 128u) {
      _waveWrites[_nWaveWrites++] = b;
    }
  }
  _hasDispatched = true;
}

- (id)forwardingTargetForSelector:(SEL)aSelector {
  (void)aSelector;
  return _raw;
}

- (id<MTLDevice>)device {
  return [_raw device];
}

- (NSString*)label {
  return [_raw label];
}

- (void)setLabel:(NSString*)label {
  [_raw setLabel:label];
}

- (MTLDispatchType)dispatchType {
  return MTLDispatchTypeConcurrent;
}

- (void)endEncodingWithFence:(id<MTLFence>)fence {
  if (_raw) {
    if (fence) {
      [_raw updateFence:fence];
    }
    [_raw endEncoding];
    [_raw release];
    _raw = nil;
  }
  _curPso = nil;
  _lastMaskPso = nil;
  _lastMask = {};
  _bufMask = 0u;
  _bytesMask = 0u;
  _sincePsoBufMask = 0u;
  _sincePsoBytesMask = 0u;
  _nWaveReads = 0u;
  _nWaveWrites = 0u;
  _hasDispatched = false;
  _hasUntrackedResource = false;
  _hasTexture = false;
  _forceNextBarrier = false;
}

- (void)endEncoding {
  [self endEncodingWithFence:nil];
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
  if (_curPso != state) {
    _curPso = state;
    _sincePsoBufMask = 0u;
    _sincePsoBytesMask = 0u;
    if (_retainBindings && state) {
      _stream->keepAliveLocked(state);
    }
    _fnSetPso(_raw, _selSetPso, state);
  }
}

- (void)setBuffer:(id<MTLBuffer>)buffer
           offset:(NSUInteger)offset
          atIndex:(NSUInteger)index {
  if (index < 31u) {
    const uint32_t bit = 1u << static_cast<uint32_t>(index);
    if (buffer) {
      _slotBuf[index] = (__bridge void*)buffer;
      _bufMask |= bit;
      _sincePsoBufMask |= bit;
      if (_retainBindings) {
        _stream->keepAliveLocked(buffer);
      }
    } else {
      _slotBuf[index] = nullptr;
      _bufMask &= ~bit;
      _sincePsoBufMask &= ~bit;
    }
    _bytesMask &= ~bit;
    _sincePsoBytesMask &= ~bit;
  } else if (_retainBindings && buffer) {
    _stream->keepAliveLocked(buffer);
  }
  _fnSetBuf(_raw, _selSetBuf, buffer, offset, index);
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
  _fnSetBufOff(_raw, _selSetBufOff, offset, index);
}

- (void)setBuffers:(const id<MTLBuffer>*)buffers
           offsets:(const NSUInteger*)offsets
         withRange:(NSRange)range {
  for (NSUInteger i = 0; i < range.length; ++i) {
    const NSUInteger idx = range.location + i;
    id<MTLBuffer> b = buffers[i];
    if (_retainBindings && b) {
      _stream->keepAliveLocked(b);
    }
    if (idx < 31u) {
      const uint32_t bit = 1u << static_cast<uint32_t>(idx);
      if (b) {
        _slotBuf[idx] = (__bridge void*)b;
        _bufMask |= bit;
        _sincePsoBufMask |= bit;
      } else {
        _slotBuf[idx] = nullptr;
        _bufMask &= ~bit;
        _sincePsoBufMask &= ~bit;
      }
      _bytesMask &= ~bit;
      _sincePsoBytesMask &= ~bit;
    }
  }
  [_raw setBuffers:buffers offsets:offsets withRange:range];
}

- (void)setBytes:(const void*)bytes
          length:(NSUInteger)length
         atIndex:(NSUInteger)index {
  if (index < 31u) {
    const uint32_t bit = 1u << static_cast<uint32_t>(index);
    _slotBuf[index] = nullptr;
    _bufMask &= ~bit;
    _sincePsoBufMask &= ~bit;
    _bytesMask |= bit;
    _sincePsoBytesMask |= bit;
  }
  _fnSetBytes(_raw, _selSetBytes, bytes, length, index);
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length
                           atIndex:(NSUInteger)index {
  _fnSetTgMem(_raw, _selSetTgMem, length, index);
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
  _hasTexture = true;
  if (_retainBindings && texture) {
    _stream->keepAliveLocked(texture);
  }
  [_raw setTexture:texture atIndex:index];
}

- (void)setTextures:(const id<MTLTexture>*)textures withRange:(NSRange)range {
  _hasTexture = true;
  if (_retainBindings) {
    for (NSUInteger i = 0; i < range.length; ++i) {
      if (textures[i]) {
        _stream->keepAliveLocked(textures[i]);
      }
    }
  }
  [_raw setTextures:textures withRange:range];
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
  _hasUntrackedResource = true;
  if (_retainBindings && resource) {
    _stream->keepAliveLocked(resource);
  }
  [_raw useResource:resource usage:usage];
}

- (void)useResources:(const id<MTLResource>*)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
  _hasUntrackedResource = true;
  if (_retainBindings) {
    for (NSUInteger i = 0; i < count; ++i) {
      if (resources[i]) {
        _stream->keepAliveLocked(resources[i]);
      }
    }
  }
  [_raw useResources:resources count:count usage:usage];
}

- (void)useHeap:(id<MTLHeap>)heap {
  _hasUntrackedResource = true;
  if (_retainBindings && heap) {
    _stream->keepAliveLocked(heap);
  }
  [_raw useHeap:heap];
}

- (void)useHeaps:(const id<MTLHeap>*)heaps count:(NSUInteger)count {
  _hasUntrackedResource = true;
  if (_retainBindings) {
    for (NSUInteger i = 0; i < count; ++i) {
      if (heaps[i]) {
        _stream->keepAliveLocked(heaps[i]);
      }
    }
  }
  [_raw useHeaps:heaps count:count];
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
  _fnBarrier(_raw, _selBarrier, scope);
  if ((scope & MTLBarrierScopeBuffers) != 0) {
    _nWaveReads = 0u;
    _nWaveWrites = 0u;
    _forceNextBarrier = false;
  }
}

- (void)memoryBarrierWithResources:(const id<MTLResource>*)resources
                             count:(NSUInteger)count {
  [_raw memoryBarrierWithResources:resources count:count];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
  [self prepareDispatchKind:1u tgSize:threadsPerThreadgroup indirect:NO];
  _fnDispTg(_raw, _selDispTg, threadgroupsPerGrid, threadsPerThreadgroup);
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
  [self prepareDispatchKind:0u tgSize:threadsPerThreadgroup indirect:NO];
  _fnDispThr(_raw, _selDispThr, threadsPerGrid, threadsPerThreadgroup);
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
  if (_retainBindings && indirectBuffer) {
    _stream->keepAliveLocked(indirectBuffer);
  }
  [self prepareDispatchKind:2u tgSize:threadsPerThreadgroup indirect:YES];
  [_raw dispatchThreadgroupsWithIndirectBuffer:indirectBuffer
                          indirectBufferOffset:indirectBufferOffset
                         threadsPerThreadgroup:threadsPerThreadgroup];
}

@end
#pragma clang diagnostic pop

namespace tensorplay {
namespace mps {

namespace {

// Process-wide registry of allocator/runtime MTLResidencySets so lazily
// constructed pool streams automatically inherit active residency sets.
std::mutex g_residency_mutex;
std::vector<void*> g_registered_residency_sets;

// Tracks whether the default stream singleton has been created yet, allowing
// non-initializing queries (e.g. getActiveMPSStreamById / registerResidencySet).
std::atomic<MPSStream*> g_default_stream{nullptr};

// Thread-local current stream. The default stream is used when no explicit
// stream has been set for the calling thread.
thread_local MPSStream* tls_current_stream = nullptr;

// Stream pool with 32 streams, chosen in round-robin order.
constexpr int kStreamsPerPool = 32;
std::array<MPSStream*, kStreamsPerPool> streamPool{};
std::atomic<uint32_t> streamPoolIndex{0};
std::once_flag streamPoolOnce;
std::atomic<bool> streamPoolInitialized{false};

void initStreamPool() {
  for (int i = 0; i < kStreamsPerPool; ++i) {
    streamPool[i] = new MPSStream(
        Stream(Stream::UNSAFE, Device(DeviceType::MPS, 0), i + 1));
  }
  streamPoolInitialized.store(true, std::memory_order_release);
}

} // namespace

//-----------------------------------------------------------------
//  MPSStream
//-----------------------------------------------------------------

MPSStream::MPSStream(Stream stream) : _stream(stream) {
  if (_stream.device_type() != DeviceType::MPS) {
    TP_THROW(RuntimeError, "MPSStream constructed with a non-MPS stream");
  }
  id<MTLDevice> dev = MPSDevice::getInstance()->device();
  if (!dev) {
    TP_THROW(RuntimeError, "MPS device is not available");
  }

  _commandQueue = [dev newCommandQueue];
  _serialQueue = dispatch_queue_create("tensorplay mps stream", nullptr);
  // All stream operations (including run_serialized in MetalUtils.h and
  // MPSEvent) serialize against this shared mutex directly on the calling
  // thread to avoid GCD thread-handoff latency.
  _streamMutex = new std::mutex();
  dispatch_set_context(_serialQueue, _streamMutex);

  _timelineEvent = [dev newSharedEvent];
  _timelineListener = [[MTLSharedEventListener alloc] init];
  _errorBuffer = [dev newBufferWithLength:4 * sizeof(int64_t)
                                  options:MTLResourceStorageModeShared];
  if (_errorBuffer) {
    _errorBufferContents = static_cast<int64_t*>([_errorBuffer contents]);
    std::memset(_errorBufferContents, 0, 4 * sizeof(int64_t));
  }
  // Paravirtualized Mac2 GPUs (no Apple7 family, e.g. macOS VM runners) pay
  // extra virtio-gpu translation overhead for concurrent compute encoders and
  // unretained command buffers; keep concurrent/unretained on native Apple
  // Silicon while letting env overrides control either mode explicitly.
  const bool is_native_apple_silicon =
      [dev supportsFamily:MTLGPUFamilyApple7];
  _useConcurrentEncoder = is_native_apple_silicon;
  _useUnretainedCB = is_native_apple_silicon;
  if (const char* env_conc = std::getenv("TP_MPS_CONCURRENT_ENCODER")) {
    _useConcurrentEncoder = (std::strcmp(env_conc, "0") != 0);
  }
  if (const char* env_unret = std::getenv("TP_MPS_UNRETAINED_CB")) {
    _useUnretainedCB = (std::strcmp(env_unret, "0") != 0);
  }
  // Unretained pure-Metal command buffers rely on TPMetalConcurrentComputeEncoder
  // to track and keep alive bound resources until GPU completion.
  if (!_useConcurrentEncoder) {
    _useUnretainedCB = false;
  }
  if (_useConcurrentEncoder) {
    _concurrentEncoder = [[TPMetalConcurrentComputeEncoder alloc] init];
  }
  _cbFence = [dev newFence];
  _cbOrderEvent = [dev newEvent];
  _cbKeepAlive.reserve(128);
  @autoreleasepool {
    _standbyCommandBuffer = [newMetalCommandBufferLocked() retain];
  }

  _executionDescriptor = [MPSGraphExecutionDescriptor new];
  _compilationDescriptor = [MPSGraphCompilationDescriptor new];
  _enableCommitAndContinue = true;
  _executionDescriptor.enableCommitAndContinue = _enableCommitAndContinue;
  _compilationDescriptor.optimizationLevel = MPSGraphOptimizationLevel0;
  _executionDescriptor.compilationDescriptor = _compilationDescriptor;

#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    if (MPSDevice::getInstance()->caps().hasMetal4) {
      @autoreleasepool {
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandBuffer> cb4 = q4 ? [dev newCommandBuffer] : nil;
        id<MTL4ArgumentTable> argTable = nil;
        if (cb4) {
          MTL4ArgumentTableDescriptor* argDesc =
              [[MTL4ArgumentTableDescriptor new] autorelease];
          argDesc.maxBufferBindCount = 31;
          NSError* err = nil;
          argTable = [dev newArgumentTableWithDescriptor:argDesc error:&err];
        }
        bool allocs_ok = (q4 != nil && cb4 != nil && argTable != nil);
        if (allocs_ok) {
          for (size_t i = 0; i < kMTL4AllocatorPoolSize; ++i) {
            _mtl4Allocators[i] = [dev newCommandAllocator];
            if (!_mtl4Allocators[i]) {
              allocs_ok = false;
              break;
            }
          }
        }
        if (allocs_ok) {
          _mtl4CommandQueue = q4;
          _mtl4CommandBuffer = cb4;
          _mtl4ArgumentTable = argTable;
          _hasMetal4 = true;
        } else {
          for (size_t i = 0; i < kMTL4AllocatorPoolSize; ++i) {
            if (_mtl4Allocators[i]) {
              [_mtl4Allocators[i] release];
              _mtl4Allocators[i] = nil;
            }
          }
          [argTable release];
          [cb4 release];
          [q4 release];
        }
      }
    }
  }
#endif

  // Attach any already-registered process-wide residency sets to this stream.
  std::vector<void*> initial_sets;
  {
    std::lock_guard<std::mutex> rlock(g_residency_mutex);
    initial_sets = g_registered_residency_sets;
  }
  for (void* rs : initial_sets) {
    attachResidencySet(rs);
  }
}

MPSStream::~MPSStream() {
  if (_mtl4ComputeEncoder) {
    [_mtl4ComputeEncoder release];
    _mtl4ComputeEncoder = nil;
  }
  for (size_t i = 0; i < kMTL4AllocatorPoolSize; ++i) {
    if (_mtl4Allocators[i]) {
      [_mtl4Allocators[i] release];
      _mtl4Allocators[i] = nil;
    }
  }
  if (_mtl4ArgumentTable) {
    [_mtl4ArgumentTable release];
    _mtl4ArgumentTable = nil;
  }
  if (_mtl4CommandBuffer) {
    [_mtl4CommandBuffer release];
    _mtl4CommandBuffer = nil;
  }
  if (_mtl4CommandQueue) {
    [_mtl4CommandQueue release];
    _mtl4CommandQueue = nil;
  }
  if (_timelineListener) {
    [_timelineListener release];
    _timelineListener = nil;
  }
  if (_timelineEvent) {
    [_timelineEvent release];
    _timelineEvent = nil;
  }
  [_commandQueue release];
  _commandQueue = nil;
  [_executionDescriptor release];
  _executionDescriptor = nil;
  [_compilationDescriptor release];
  _compilationDescriptor = nil;
  if (_errorBuffer) {
    [_errorBuffer release];
    _errorBuffer = nil;
  }
  if (_commandBuffer) {
    [_commandBuffer release];
    _commandBuffer = nil;
  }
  if (_prevCommandBuffer) {
    [_prevCommandBuffer release];
    _prevCommandBuffer = nil;
  }
  if (_metalCommandBuffer) {
    [_metalCommandBuffer release];
    _metalCommandBuffer = nil;
  }
  if (_prevMetalCommandBuffer) {
    [_prevMetalCommandBuffer release];
    _prevMetalCommandBuffer = nil;
  }
  if (_standbyCommandBuffer) {
    [_standbyCommandBuffer release];
    _standbyCommandBuffer = nil;
  }
  if (_commandEncoder) {
    [_commandEncoder release];
    _commandEncoder = nil;
  }
  if (_concurrentEncoder) {
    [_concurrentEncoder release];
    _concurrentEncoder = nil;
  }
  if (_cbFence) {
    [_cbFence release];
    _cbFence = nil;
  }
  if (_cbOrderEvent) {
    [_cbOrderEvent release];
    _cbOrderEvent = nil;
  }
  releaseKeepAliveLocked();
  if (_serialQueue) {
    dispatch_set_context(_serialQueue, nullptr);
    dispatch_release(_serialQueue);
    _serialQueue = nullptr;
  }
  delete _streamMutex;
  _streamMutex = nullptr;
}

void MPSStream::keepAliveLocked(MTLObject_t obj) {
  if (!obj || !_metalCBIsUnretained) {
    return;
  }
  void* ptr = (__bridge void*)obj;
  const uint32_t limit = std::min<uint32_t>(_recentRetainedCount, 32u);
  for (uint32_t i = 0u; i < limit; ++i) {
    if (_recentRetained[i] == ptr) {
      return;
    }
  }
  _recentRetained[_recentRetainedCount & 31u] = ptr;
  ++_recentRetainedCount;
  _cbKeepAlive.push_back([obj retain]);
}

void MPSStream::releaseKeepAliveLocked() {
  for (MTLObject_t obj : _cbKeepAlive) {
    [obj release];
  }
  _cbKeepAlive.clear();
  _recentRetainedCount = 0u;
}

void MPSStream::attachKeepAliveToCB(MTLCommandBuffer_t cb) {
  if (_cbKeepAlive.empty() || !cb) {
    _recentRetainedCount = 0u;
    return;
  }
  auto held = std::make_shared<std::vector<MTLObject_t>>(std::move(_cbKeepAlive));
  _cbKeepAlive.clear();
  _cbKeepAlive.reserve(128);
  _recentRetainedCount = 0u;
  [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
    @autoreleasepool {
      for (MTLObject_t obj : *held) {
        [obj release];
      }
    }
  }];
}

id<MTLCommandBuffer> MPSStream::newMetalCommandBufferLocked() {
  return _useUnretainedCB ? [_commandQueue commandBufferWithUnretainedReferences]
                          : [_commandQueue commandBuffer];
}

void MPSStream::encodeCBOrderSignalLocked(MTLCommandBuffer_t cb) {
  if (_cbOrderEvent && cb) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    ++_cbOrderValue;
    [cb encodeSignalEvent:(id<MTLEvent>)_cbOrderEvent value:_cbOrderValue];
    _cbOrderPending = true;
  }
}

void MPSStream::encodeCBOrderWaitLocked(MTLCommandBuffer_t cb) {
  if (_cbOrderPending && _cbOrderEvent && cb) {
    [cb encodeWaitForEvent:(id<MTLEvent>)_cbOrderEvent value:_cbOrderValue];
    _cbOrderPending = false;
  }
}

id<MTLCommandBuffer> MPSStream::activeMetalCommandBuffer() {
  if (_mtl4Recording) {
    @autoreleasepool {
      commitMTL4(/*wait=*/false);
    }
  }
  // If MPSGraph / MPSMatrixMultiplication encoded onto _commandBuffer, commit
  // it onto the FIFO queue before opening a pure-Metal compute/blit encoder so
  // untracked allocator buffers have a strict command-buffer boundary between
  // MPS framework encoders and our compute/blit encoders.
  if (_commandBuffer) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    const uint64_t signaled = encodePendingCommitFenceLocked();
    encodeCBOrderSignalLocked(_commandBuffer);
    [_commandBuffer commit];
    if (_prevCommandBuffer) {
      [_prevCommandBuffer release];
    }
    _prevCommandBuffer = _commandBuffer;
    _commandBuffer = nil;
    _commandBufferHasMPSWork = false;
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
  }
  // If an external raw-CB caller (e.g., ProfilerMps/MPSEvent) encoded onto
  // _metalCommandBuffer, commit it before returning to our tracked compute lane
  // so any external blit/event encoder is strictly ordered before our work.
  if (_metalCommandBuffer && _metalCBExternalUsed) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    const uint64_t signaled = encodePendingCommitFenceLocked();
    attachKeepAliveToCB(_metalCommandBuffer);
    encodeCBOrderSignalLocked(_metalCommandBuffer);
    [_metalCommandBuffer commit];
    if (_prevMetalCommandBuffer) {
      [_prevMetalCommandBuffer release];
    }
    _prevMetalCommandBuffer = _metalCommandBuffer;
    _metalCommandBuffer = nil;
    _metalCBIsUnretained = false;
    _metalCBExternalUsed = false;
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
  }
  uint64_t wait_m4_fence = _mtl4PendingForM3;
  if (!_metalCommandBuffer) {
    if (_standbyCommandBuffer) {
      _metalCommandBuffer = _standbyCommandBuffer;
      _standbyCommandBuffer = nil;
    } else {
      @autoreleasepool {
        _metalCommandBuffer = [newMetalCommandBufferLocked() retain];
      }
    }
    _metalCBIsUnretained = _useUnretainedCB;
    _metalCBExternalUsed = false;
    _cbFencePending = false;
    encodeCBOrderWaitLocked(_metalCommandBuffer);
    _pendingWork.store(true, std::memory_order_release);
  }
  id<MTLCommandBuffer> cb = _metalCommandBuffer;
  if (wait_m4_fence > 0) {
    if (_timelineEvent && completedFenceValue() < wait_m4_fence) {
      endKernelCoalescingLocked(/*forCommit=*/false);
      [cb encodeWaitForEvent:_timelineEvent value:wait_m4_fence];
    }
    _mtl4PendingForM3 = 0;
  }
  return cb;
}

MPSCommandBuffer* MPSStream::commandBuffer() {
  // If Metal 4 commands were recorded or externally submitted on this stream,
  // order the Metal 3 command buffer behind the Metal 4 timeline fence on GPU.
  if (_mtl4Recording) {
    commitMTL4(/*wait=*/false);
  }
  // If pure-Metal work was encoded into the lightweight MTLCommandBuffer,
  // submit it first on the same FIFO command queue before lazily creating an
  // MPSCommandBuffer for MPSGraph / MPSMatrixMultiplication callers.
  if (_metalCommandBuffer) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    const uint64_t signaled = encodePendingCommitFenceLocked();
    attachKeepAliveToCB(_metalCommandBuffer);
    encodeCBOrderSignalLocked(_metalCommandBuffer);
    [_metalCommandBuffer commit];
    if (_prevMetalCommandBuffer) {
      [_prevMetalCommandBuffer release];
    }
    _prevMetalCommandBuffer = _metalCommandBuffer;
    _metalCommandBuffer = nil;
    _metalCBIsUnretained = false;
    _metalCBExternalUsed = false;
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
  }
  // Separate consecutive MPS framework encodings (MPSMatrixMultiplication /
  // MPSGraph) with a FIFO command-buffer boundary so untracked allocator
  // buffers stay 100% hazard-free across back-to-back MPS calls.
  if (_commandBuffer && _commandBufferHasMPSWork) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    const uint64_t signaled = encodePendingCommitFenceLocked();
    encodeCBOrderSignalLocked(_commandBuffer);
    if (_enableCommitAndContinue) {
      [_commandBuffer commitAndContinue];
      encodeCBOrderWaitLocked(_commandBuffer);
    } else {
      [_commandBuffer commit];
      if (_prevCommandBuffer) {
        [_prevCommandBuffer release];
      }
      _prevCommandBuffer = _commandBuffer;
      _commandBuffer = nil;
    }
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
  }
  uint64_t wait_m4_fence = _mtl4PendingForM3;
  if (!_commandBuffer) {
    @autoreleasepool {
      _commandBuffer =
          [[MPSCommandBuffer commandBufferFromCommandQueue:_commandQueue] retain];
    }
    encodeCBOrderWaitLocked(_commandBuffer);
    _pendingWork.store(true, std::memory_order_release);
  }
  _commandBufferHasMPSWork = true;
  if (wait_m4_fence > 0) {
    if (_timelineEvent && completedFenceValue() < wait_m4_fence) {
      [_commandBuffer encodeWaitForEvent:_timelineEvent value:wait_m4_fence];
    }
    _mtl4PendingForM3 = 0;
  }
  return _commandBuffer;
}

id<MTLCommandBuffer> MPSStream::metalCommandBuffer() {
  // External raw-command-buffer callers (MPSEvent, ProfilerMps) encode
  // resources directly without going through TPMetalConcurrentComputeEncoder,
  // so commit any unretained or fence-pending Metal CB first and return a
  // retained command buffer.
  if (_mtl4Recording) {
    @autoreleasepool {
      commitMTL4(/*wait=*/false);
    }
  }
  if (_commandBuffer) {
    uint64_t wait_m4_fence = _mtl4PendingForM3;
    if (wait_m4_fence > 0) {
      if (_timelineEvent && completedFenceValue() < wait_m4_fence) {
        endKernelCoalescingLocked(/*forCommit=*/false);
        [_commandBuffer encodeWaitForEvent:_timelineEvent value:wait_m4_fence];
      }
      _mtl4PendingForM3 = 0;
    }
    return _commandBuffer;
  }
  if (_metalCommandBuffer &&
      (_metalCBIsUnretained || _cbFencePending || _commandEncoder != nil)) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    const uint64_t signaled = encodePendingCommitFenceLocked();
    attachKeepAliveToCB(_metalCommandBuffer);
    encodeCBOrderSignalLocked(_metalCommandBuffer);
    [_metalCommandBuffer commit];
    if (_prevMetalCommandBuffer) {
      [_prevMetalCommandBuffer release];
    }
    _prevMetalCommandBuffer = _metalCommandBuffer;
    _metalCommandBuffer = nil;
    _metalCBIsUnretained = false;
    _metalCBExternalUsed = false;
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
  }
  uint64_t wait_m4_fence = _mtl4PendingForM3;
  if (!_metalCommandBuffer) {
    @autoreleasepool {
      _metalCommandBuffer = [[_commandQueue commandBuffer] retain];
    }
    _metalCBIsUnretained = false;
    _cbFencePending = false;
    encodeCBOrderWaitLocked(_metalCommandBuffer);
    _pendingWork.store(true, std::memory_order_release);
  }
  _metalCBExternalUsed = true;
  if (wait_m4_fence > 0) {
    if (_timelineEvent && completedFenceValue() < wait_m4_fence) {
      endKernelCoalescingLocked(/*forCommit=*/false);
      [_metalCommandBuffer encodeWaitForEvent:_timelineEvent
                                        value:wait_m4_fence];
    }
    _mtl4PendingForM3 = 0;
  }
  return _metalCommandBuffer;
}

id<MTLDevice> MPSStream::device() const {
  return [_commandQueue device];
}

id<MTLComputeCommandEncoder> MPSStream::commandEncoder() {
  if (_captureEncoder) {
    return (id<MTLComputeCommandEncoder>)_captureEncoder;
  }
  if (!_commandEncoder) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = activeMetalCommandBuffer();
      if (_useConcurrentEncoder && _concurrentEncoder &&
          [cb respondsToSelector:@selector(computeCommandEncoderWithDispatchType:)]) {
        id<MTLComputeCommandEncoder> raw =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (raw) {
          if (_cbFencePending && _cbFence) {
            [raw waitForFence:(id<MTLFence>)_cbFence];
            _cbFencePending = false;
          }
          const BOOL retain_bindings = _metalCBIsUnretained ? YES : NO;
          [(TPMetalConcurrentComputeEncoder*)_concurrentEncoder
              beginWithRawEncoder:raw
                           stream:this
                   retainBindings:retain_bindings
                           device:[_commandQueue device]
                      errorBuffer:_errorBuffer];
          _commandEncoder =
              (id<MTLComputeCommandEncoder>)[_concurrentEncoder retain];
          return _commandEncoder;
        }
      }
      id<MTLComputeCommandEncoder> raw = [cb computeCommandEncoder];
      if (_cbFencePending && _cbFence && raw) {
        [raw waitForFence:(id<MTLFence>)_cbFence];
        _cbFencePending = false;
      }
      _commandEncoder = [raw retain];
    }
  }
  return _commandEncoder;
}

void MPSStream::beginGraphCapture(void* capture_impl,
                                  MTLObject_t capture_encoder) {
  _captureEncoder = capture_encoder;
  _captureImpl.store(capture_impl, std::memory_order_release);
}

void MPSStream::endGraphCapture() {
  _captureImpl.store(nullptr, std::memory_order_release);
  _captureEncoder = nil;
}

uint64_t MPSStream::signalFence() {
  std::lock_guard<std::mutex> lock(*_streamMutex);
  if (_captureImpl.load(std::memory_order_acquire) != nullptr) {
    return _fenceCounter.load(std::memory_order_acquire);
  }

#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    if (_mtl4Recording && _mtl4CommandQueue && _mtl4CommandBuffer) {
      @autoreleasepool {
        const uint64_t next_val =
            _fenceCounter.fetch_add(1, std::memory_order_acq_rel) + 1;
        endMTL4Encoding();
        id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)_mtl4CommandBuffer;
        [cb4 endCommandBuffer];
        id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)_mtl4CommandQueue;
        [q4 commit:&cb4 count:1];
        [q4 signalEvent:_timelineEvent value:next_val];
        markFenceCommitted(next_val);
        const size_t slot = _mtl4AllocatorCursor % kMTL4AllocatorPoolSize;
        _mtl4AllocatorFences[slot] = next_val;
        _mtl4AllocatorCursor++;
        _mtl4LastFence = next_val;
        _mtl4PendingForM3 = next_val;
        _mtl4Recording = false;
        _pendingWork.store(true, std::memory_order_release);
        return next_val;
      }
    }
  }
#endif

  // Defer encoding the MTLSharedEvent signal until the active Metal 3 command
  // buffer commits (coalescing all frees within one command buffer onto a
  // single fence value without tearing down active compute-encoder coalescing
  // or inserting per-free GPU event signals).
  if (_metalCommandBuffer || _commandBuffer) {
    if (_pendingCommitFence == 0) {
      _pendingCommitFence =
          _fenceCounter.fetch_add(1, std::memory_order_acq_rel) + 1;
    }
    return _pendingCommitFence;
  }

  if (_prevMetalCommandBuffer || _prevCommandBuffer) {
    @autoreleasepool {
      (void)activeMetalCommandBuffer();
      if (_pendingCommitFence == 0) {
        _pendingCommitFence =
            _fenceCounter.fetch_add(1, std::memory_order_acq_rel) + 1;
      }
      return _pendingCommitFence;
    }
  }

  if (_mtl4LastFence > 0 && _mtl4LastFence > completedFenceValue()) {
    return _mtl4LastFence;
  }

  return _fenceCounter.load(std::memory_order_acquire);
}

uint64_t MPSStream::completedFenceValue() const {
  const uint64_t cpu_done = _completedFence.load(std::memory_order_acquire);
  const uint64_t ev_done =
      _timelineEvent ? static_cast<uint64_t>([_timelineEvent signaledValue])
                     : 0;
  return std::max(cpu_done, ev_done);
}

void MPSStream::attachResidencySet(void* residency_set) {
  if (!residency_set) {
    return;
  }
  std::lock_guard<std::mutex> lock(*_streamMutex);
  @autoreleasepool {
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
      id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)residency_set;
      if (_commandQueue &&
          [_commandQueue respondsToSelector:@selector(addResidencySet:)]) {
        [_commandQueue addResidencySet:rs];
      }
#if defined(__MAC_26_0)
      if (@available(macOS 26.0, *)) {
        if (_mtl4CommandQueue &&
            [_mtl4CommandQueue respondsToSelector:@selector(addResidencySet:)]) {
          [(id<MTL4CommandQueue>)_mtl4CommandQueue addResidencySet:rs];
        }
      }
#endif
    }
#endif
  }
}

void MPSStream::detachResidencySet(void* residency_set) {
  if (!residency_set) {
    return;
  }
  std::lock_guard<std::mutex> lock(*_streamMutex);
  @autoreleasepool {
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
      id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)residency_set;
      if (_commandQueue &&
          [_commandQueue respondsToSelector:@selector(removeResidencySet:)]) {
        [_commandQueue removeResidencySet:rs];
      }
#if defined(__MAC_26_0)
      if (@available(macOS 26.0, *)) {
        if (_mtl4CommandQueue &&
            [_mtl4CommandQueue respondsToSelector:@selector(removeResidencySet:)]) {
          [(id<MTL4CommandQueue>)_mtl4CommandQueue removeResidencySet:rs];
        }
      }
#endif
    }
#endif
  }
}

#if defined(__MAC_26_0)
id<MTL4CommandQueue> MPSStream::mtl4CommandQueue() const {
  return (id<MTL4CommandQueue>)_mtl4CommandQueue;
}

id<MTL4ArgumentTable> MPSStream::mtl4ArgumentTable() const {
  return (id<MTL4ArgumentTable>)_mtl4ArgumentTable;
}

id<MTL4CommandBuffer> MPSStream::mtl4CommandBuffer() {
  if (!_hasMetal4) {
    return nil;
  }
  id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)_mtl4CommandBuffer;
  if (_mtl4Recording) {
    return cb4;
  }

  // Order Metal 4 commands after any uncommitted or in-flight Metal 3 work.
  if (_commandEncoder || _metalCommandBuffer || _commandBuffer) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    const uint64_t bridge_val =
        (_pendingCommitFence > 0)
            ? _pendingCommitFence
            : (_fenceCounter.fetch_add(1, std::memory_order_acq_rel) + 1);
    _pendingCommitFence = 0;
    id<MTLCommandBuffer> active_m3 =
        _commandBuffer ? (id<MTLCommandBuffer>)_commandBuffer
                       : _metalCommandBuffer;
    [active_m3 encodeSignalEvent:_timelineEvent value:bridge_val];
    commit();
    markFenceCommitted(bridge_val);
    [(id<MTL4CommandQueue>)_mtl4CommandQueue waitForEvent:_timelineEvent
                                                    value:bridge_val];
  } else if (_cbOrderPending && _cbOrderEvent) {
    [(id<MTL4CommandQueue>)_mtl4CommandQueue
        waitForEvent:(id<MTLEvent>)_cbOrderEvent
               value:_cbOrderValue];
    _cbOrderPending = false;
  }

  const size_t slot = _mtl4AllocatorCursor % kMTL4AllocatorPoolSize;
  if (_mtl4AllocatorFences[slot] > completedFenceValue()) {
    waitTimelineEvent(_mtl4AllocatorFences[slot]);
  }
  id<MTL4CommandAllocator> alloc =
      (id<MTL4CommandAllocator>)_mtl4Allocators[slot];
  [alloc reset];
  [cb4 beginCommandBufferWithAllocator:alloc];
  _mtl4Recording = true;
  _pendingWork.store(true, std::memory_order_release);
  return cb4;
}

id<MTL4ComputeCommandEncoder> MPSStream::mtl4ComputeEncoder() {
  if (!_hasMetal4) {
    return nil;
  }
  if (!_mtl4ComputeEncoder) {
    id<MTL4CommandBuffer> cb4 = mtl4CommandBuffer();
    id<MTL4ComputeCommandEncoder> enc = [[cb4 computeCommandEncoder] retain];
    if (enc && _mtl4ArgumentTable) {
      [enc setArgumentTable:(id<MTL4ArgumentTable>)_mtl4ArgumentTable];
    }
    _mtl4ComputeEncoder = enc;
  }
  return (id<MTL4ComputeCommandEncoder>)_mtl4ComputeEncoder;
}

uint64_t MPSStream::commitExternalMTL4CommandBuffer(id<MTL4CommandBuffer> cb) {
  if (!_hasMetal4 || !_mtl4CommandQueue || !cb) {
    return _fenceCounter.load(std::memory_order_acquire);
  }
  if (_mtl4Recording) {
    commitMTL4(/*wait=*/false);
  }
  id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)_mtl4CommandQueue;
  // Order the external Metal 4 submission after any pending Metal 3 work, or
  // after an in-flight Metal 4 submission on this stream (Metal 4 queues do
  // not implicitly serialize separate commits touching shared graph buffers).
  if (_commandEncoder || _metalCommandBuffer || _commandBuffer) {
    endKernelCoalescingLocked(/*forCommit=*/true);
    const uint64_t bridge_val =
        (_pendingCommitFence > 0)
            ? _pendingCommitFence
            : (_fenceCounter.fetch_add(1, std::memory_order_acq_rel) + 1);
    _pendingCommitFence = 0;
    id<MTLCommandBuffer> active_m3 =
        _commandBuffer ? (id<MTLCommandBuffer>)_commandBuffer
                       : _metalCommandBuffer;
    [active_m3 encodeSignalEvent:_timelineEvent value:bridge_val];
    commit();
    markFenceCommitted(bridge_val);
    [q4 waitForEvent:_timelineEvent value:bridge_val];
  } else {
    if (_cbOrderPending && _cbOrderEvent) {
      [q4 waitForEvent:(id<MTLEvent>)_cbOrderEvent value:_cbOrderValue];
      _cbOrderPending = false;
    }
    if (_mtl4LastFence > 0 && _mtl4LastFence > completedFenceValue()) {
      [q4 waitForEvent:_timelineEvent value:_mtl4LastFence];
    }
  }
  const uint64_t next_val =
      _fenceCounter.fetch_add(1, std::memory_order_acq_rel) + 1;
  [q4 commit:&cb count:1];
  [q4 signalEvent:_timelineEvent value:next_val];
  markFenceCommitted(next_val);
  _mtl4LastFence = next_val;
  _mtl4PendingForM3 = next_val;
  _pendingWork.store(true, std::memory_order_release);
  return next_val;
}
#endif

void MPSStream::markFenceCommitted(uint64_t val) {
  uint64_t prev = _committedFence.load(std::memory_order_relaxed);
  while (prev < val &&
         !_committedFence.compare_exchange_weak(
             prev, val, std::memory_order_release,
             std::memory_order_relaxed)) {
  }
}

void MPSStream::markFenceCompleted(uint64_t val) {
  uint64_t prev = _completedFence.load(std::memory_order_relaxed);
  while (prev < val &&
         !_completedFence.compare_exchange_weak(
             prev, val, std::memory_order_release,
             std::memory_order_relaxed)) {
  }
}

void MPSStream::flushForFenceLocked(uint64_t target) {
  if (target <= _completedFence.load(std::memory_order_acquire) ||
      [_timelineEvent signaledValue] >= target ||
      _committedFence.load(std::memory_order_acquire) >= target) {
    return;
  }
  if (_metalCommandBuffer || _commandBuffer) {
    @autoreleasepool {
      endKernelCoalescingLocked(/*forCommit=*/true);
      commit();
    }
  } else if (_mtl4Recording) {
    @autoreleasepool {
      commitMTL4(/*wait=*/false);
    }
  }
}

void MPSStream::waitForFenceValue(uint64_t target) {
  if (target <= _completedFence.load(std::memory_order_acquire) ||
      !_timelineEvent || [_timelineEvent signaledValue] >= target) {
    return;
  }
  // If `target` has already been committed to a Metal command queue (or
  // signaled on host), no stream flush is needed and we wait directly on the
  // shared event without taking `_streamMutex` (preventing re-entrant deadlock
  // when a caller holding `stream->mutex()`, such as MPSCommandGraph::replay(),
  // waits on a previously committed allocator-ring fence).
  if (_committedFence.load(std::memory_order_acquire) < target) {
    std::lock_guard<std::mutex> lock(*_streamMutex);
    flushForFenceLocked(target);
  }
  waitTimelineEvent(target);
}

void MPSStream::waitForFenceValueLocked(uint64_t target) {
  if (target <= _completedFence.load(std::memory_order_acquire) ||
      !_timelineEvent || [_timelineEvent signaledValue] >= target) {
    return;
  }
  if (_committedFence.load(std::memory_order_acquire) < target) {
    flushForFenceLocked(target);
  }
  waitTimelineEvent(target);
}

void MPSStream::encodeSignalSharedEvent(void* shared_event, uint64_t value) {
  if (!shared_event) {
    return;
  }
  @autoreleasepool {
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if (_hasMetal4 && _mtl4CommandQueue &&
          (_mtl4Recording ||
           (!_metalCommandBuffer && !_commandBuffer && !_commandEncoder))) {
        if (_mtl4Recording) {
          commitMTL4(/*wait=*/false);
        }
        [(id<MTL4CommandQueue>)_mtl4CommandQueue signalEvent:ev value:value];
        _pendingWork.store(true, std::memory_order_release);
        return;
      }
    }
#endif
    endKernelCoalescing();
    id<MTLCommandBuffer> cb = activeMetalCommandBuffer();
    keepAliveLocked(ev);
    [cb encodeSignalEvent:ev value:value];
  }
}

void MPSStream::encodeWaitSharedEvent(void* shared_event, uint64_t value) {
  if (!shared_event) {
    return;
  }
  @autoreleasepool {
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)shared_event;
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if (_hasMetal4 && _mtl4CommandQueue &&
          (_mtl4Recording ||
           (!_metalCommandBuffer && !_commandBuffer && !_commandEncoder))) {
        if (_mtl4Recording) {
          commitMTL4(/*wait=*/false);
        }
        [(id<MTL4CommandQueue>)_mtl4CommandQueue waitForEvent:ev value:value];
        return;
      }
    }
#endif
    endKernelCoalescing();
    id<MTLCommandBuffer> cb = activeMetalCommandBuffer();
    keepAliveLocked(ev);
    [cb encodeWaitForEvent:ev value:value];
  }
}

void MPSStream::endMTL4Encoding() {
#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    if (_mtl4ComputeEncoder) {
      [(id<MTL4ComputeCommandEncoder>)_mtl4ComputeEncoder endEncoding];
      [_mtl4ComputeEncoder release];
      _mtl4ComputeEncoder = nil;
    }
  }
#endif
}

void MPSStream::commitMTL4(bool wait) {
#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    if (!_hasMetal4) {
      return;
    }
    if (_mtl4Recording) {
      endMTL4Encoding();
      id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)_mtl4CommandBuffer;
      [cb4 endCommandBuffer];
      const uint64_t next_val =
          _fenceCounter.fetch_add(1, std::memory_order_acq_rel) + 1;
      id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)_mtl4CommandQueue;
      [q4 commit:&cb4 count:1];
      [q4 signalEvent:_timelineEvent value:next_val];
      markFenceCommitted(next_val);
      const size_t slot = _mtl4AllocatorCursor % kMTL4AllocatorPoolSize;
      _mtl4AllocatorFences[slot] = next_val;
      _mtl4AllocatorCursor++;
      _mtl4LastFence = next_val;
      _mtl4PendingForM3 = next_val;
      _mtl4Recording = false;
    }
    if (wait && _mtl4LastFence > completedFenceValue()) {
      waitTimelineEvent(_mtl4LastFence);
    }
  }
#else
  (void)wait;
#endif
}

void MPSStream::copyMTL4(MTLBuffer_t srcBuffer,
                         MTLBuffer_t dstBuffer,
                         size_t length,
                         size_t srcOffset,
                         size_t dstOffset) {
  if (void* cap = _captureImpl.load(std::memory_order_acquire)) {
    mpsCaptureResetEncoderState(cap);
    mpsCaptureRecordBlit(cap, (__bridge void*)srcBuffer, srcOffset,
                         (__bridge void*)dstBuffer, dstOffset, length);
    return;
  }
  constexpr size_t max_copy_size = 0x80000000;  // 2 GiB chunks
#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    // Only dispatch onto the Metal 4 compute encoder when already recording on
    // the Metal 4 lane; never force a cross-queue Metal 3 <-> Metal 4 bridge
    // for a buffer copy.
    if (_hasMetal4 && _mtl4Recording) {
      id<MTL4ComputeCommandEncoder> enc = mtl4ComputeEncoder();
      size_t bytes_copied = 0;
      size_t bytes_remains = length;
      while (bytes_remains > 0) {
        const NSUInteger chunk = std::min(max_copy_size, bytes_remains);
        [enc copyFromBuffer:srcBuffer
               sourceOffset:(NSUInteger)srcOffset + bytes_copied
                   toBuffer:dstBuffer
          destinationOffset:(NSUInteger)dstOffset + bytes_copied
                       size:chunk];
        bytes_copied += chunk;
        bytes_remains -= chunk;
      }
      return;
    }
  }
#endif
  @autoreleasepool {
    endKernelCoalescingLocked(/*forCommit=*/false);
    id<MTLCommandBuffer> cb = activeMetalCommandBuffer();
    keepAliveLocked(srcBuffer);
    keepAliveLocked(dstBuffer);
    id<MTLBlitCommandEncoder> blitEncoder = [cb blitCommandEncoder];
    if (_cbFencePending && _cbFence) {
      [blitEncoder waitForFence:(id<MTLFence>)_cbFence];
      _cbFencePending = false;
    }
    size_t bytes_copied = 0;
    size_t bytes_remains = length;
    while (bytes_remains > 0) {
      const NSUInteger chunk = std::min(max_copy_size, bytes_remains);
      [blitEncoder copyFromBuffer:srcBuffer
                     sourceOffset:(NSUInteger)srcOffset + bytes_copied
                         toBuffer:dstBuffer
                destinationOffset:(NSUInteger)dstOffset + bytes_copied
                             size:chunk];
      bytes_copied += chunk;
      bytes_remains -= chunk;
    }
    if (_cbFence) {
      [blitEncoder updateFence:(id<MTLFence>)_cbFence];
      _cbFencePending = true;
    }
    [blitEncoder endEncoding];
  }
}

void MPSStream::waitTimelineEvent(uint64_t target) {
  if (target <= _completedFence.load(std::memory_order_acquire) ||
      !_timelineEvent || [_timelineEvent signaledValue] >= target) {
    markFenceCompleted(target);
    return;
  }
#if defined(__MAC_15_0)
  if (@available(macOS 15.0, *)) {
    if ([_timelineEvent
            respondsToSelector:@selector(waitUntilSignaledValue:timeoutMS:)]) {
      [_timelineEvent waitUntilSignaledValue:target timeoutMS:UINT64_MAX];
      markFenceCompleted(target);
      return;
    }
  }
#endif
  if (!_timelineListener) {
    return;
  }
  struct WaitState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
  };
  auto state = std::make_shared<WaitState>();
  [_timelineEvent notifyListener:_timelineListener
                         atValue:target
                           block:^(id<MTLSharedEvent>, uint64_t) {
                             std::lock_guard<std::mutex> g(state->mu);
                             state->done = true;
                             state->cv.notify_one();
                           }];
  std::unique_lock<std::mutex> lk(state->mu);
  state->cv.wait(lk, [&] {
    return state->done || [_timelineEvent signaledValue] >= target;
  });
  markFenceCompleted(target);
}

void MPSStream::synchronize(SyncType syncType) {
  if (void* cap = _captureImpl.load(std::memory_order_acquire)) {
    endKernelCoalescingLocked(/*forCommit=*/false);
    if (syncType == SyncType::COMMIT_AND_WAIT) {
      mpsCaptureGuardHostSync(cap, "MPSStream::synchronize(COMMIT_AND_WAIT)");
    }
    return;
  }
  switch (syncType) {
    case SyncType::NONE:
      endKernelCoalescingLocked(/*forCommit=*/false);
      break;
    case SyncType::COMMIT:
      endKernelCoalescingLocked(/*forCommit=*/true);
      if (_mtl4Recording) {
        commitMTL4(/*wait=*/false);
      }
      commit();
      break;
    case SyncType::COMMIT_ADAPTIVE:
      if (getIMPSAllocator()->getLowWatermarkValue() <= 1) {
        endKernelCoalescingLocked(/*forCommit=*/true);
        if (_mtl4Recording) {
          commitMTL4(/*wait=*/false);
        }
        commit();
      } else {
        endKernelCoalescingLocked(/*forCommit=*/false);
      }
      break;
    case SyncType::COMMIT_AND_WAIT:
      endKernelCoalescingLocked(/*forCommit=*/true);
      commitAndWait();
      break;
    case SyncType::COMMIT_AND_CONTINUE:
      endKernelCoalescingLocked(/*forCommit=*/true);
      if (_mtl4Recording) {
        commitMTL4(/*wait=*/false);
      }
      commitAndContinue();
      break;
  }
}

uint64_t MPSStream::encodePendingCommitFenceLocked() {
  id<MTLCommandBuffer> active =
      _commandBuffer ? (id<MTLCommandBuffer>)_commandBuffer
                     : _metalCommandBuffer;
  if (_pendingCommitFence > 0 && active) {
    const uint64_t pf = _pendingCommitFence;
    _pendingCommitFence = 0;
    endKernelCoalescingLocked(/*forCommit=*/true);
    [active encodeSignalEvent:_timelineEvent value:pf];
    return pf;
  }
  return 0;
}

void MPSStream::commit() {
  if (_metalCommandBuffer) {
    const uint64_t signaled = encodePendingCommitFenceLocked();
    attachKeepAliveToCB(_metalCommandBuffer);
    encodeCBOrderSignalLocked(_metalCommandBuffer);
    [_metalCommandBuffer commit];
    if (_prevMetalCommandBuffer) {
      [_prevMetalCommandBuffer release];
    }
    _prevMetalCommandBuffer = _metalCommandBuffer;
    _metalCommandBuffer = nil;
    _metalCBIsUnretained = false;
    _metalCBExternalUsed = false;
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
    return;
  }
  if (!_commandBuffer) {
    return;
  }
  const uint64_t signaled = encodePendingCommitFenceLocked();
  if (_enableCommitAndContinue) {
    encodeCBOrderSignalLocked(_commandBuffer);
    [_commandBuffer commitAndContinue];
    encodeCBOrderWaitLocked(_commandBuffer);
  } else {
    flush();
  }
  _commandBufferHasMPSWork = false;
  _cbFencePending = false;
  if (signaled > 0) {
    markFenceCommitted(signaled);
  }
}

void MPSStream::commitAndWait() {
  if (_mtl4Recording) {
    commitMTL4(/*wait=*/false);
  }
  const uint64_t pending_fence = _pendingCommitFence;
  _pendingCommitFence = 0;

  bool waited_newer_m3 = false;
  if (_metalCommandBuffer) {
    id<MTLCommandBuffer> cb = _metalCommandBuffer;
    _metalCommandBuffer = nil;
    _metalCBIsUnretained = false;
    _metalCBExternalUsed = false;
    [cb commit];
    // Pre-allocate the next lightweight command buffer while the GPU executes
    // `cb`, hiding command buffer creation latency behind the GPU wait.
    if (!_standbyCommandBuffer) {
      @autoreleasepool {
        _standbyCommandBuffer = [newMetalCommandBufferLocked() retain];
      }
    }
    [cb waitUntilCompleted];
    [cb release];
    releaseKeepAliveLocked();
    waited_newer_m3 = true;
  }
  if (_commandBuffer) {
    [_commandBuffer commit];
    if (!_standbyCommandBuffer) {
      @autoreleasepool {
        _standbyCommandBuffer = [newMetalCommandBufferLocked() retain];
      }
    }
    [_commandBuffer waitUntilCompleted];
    [_commandBuffer release];
    _commandBuffer = nil;
    _commandBufferHasMPSWork = false;
    waited_newer_m3 = true;
  }
  if (_prevMetalCommandBuffer) {
    if (!waited_newer_m3) {
      [_prevMetalCommandBuffer waitUntilCompleted];
    }
    [_prevMetalCommandBuffer release];
    _prevMetalCommandBuffer = nil;
  }
  if (_prevCommandBuffer) {
    if (!waited_newer_m3) {
      [_prevCommandBuffer waitUntilCompleted];
    }
    [_prevCommandBuffer release];
    _prevCommandBuffer = nil;
  }
  if (_mtl4LastFence > 0) {
    if (_mtl4LastFence > completedFenceValue()) {
      waitTimelineEvent(_mtl4LastFence);
    }
    _mtl4LastFence = 0;
  }
  if (pending_fence > 0) {
    // All prior GPU commands have already completed above; record completion
    // BEFORE updating _committedFence so any lock-free waiter in
    // waitForFenceValue() observing _committedFence >= pending_fence is
    // guaranteed to see _completedFence >= pending_fence immediately.
    markFenceCompleted(pending_fence);
    markFenceCommitted(pending_fence);
  }
  const uint64_t committed_now =
      _committedFence.load(std::memory_order_acquire);
  if (committed_now > 0) {
    markFenceCompleted(committed_now);
  }
  if (!_cbKeepAlive.empty()) {
    releaseKeepAliveLocked();
  }
  _cbFencePending = false;
  _cbOrderPending = false;
  _mtl4PendingForM3 = 0;
  _pendingWork.store(false, std::memory_order_release);
  checkError();
}

void MPSStream::checkError() {
  if (!_errorBufferContents) {
    return;
  }
  if (_errorBufferContents[0] == 0) {
    return;
  }
  const int64_t value = _errorBufferContents[1];
  const int64_t dim_size = _errorBufferContents[2];
  _errorBufferContents[0] = 0;
  TP_THROW(IndexError, "index ", value, " is out of bounds for dimension ",
           dim_size);
}

void MPSStream::commitAndContinue() {
  if (_metalCommandBuffer) {
    commit();
    return;
  }
  if (!_commandBuffer) {
    return;
  }
  const uint64_t signaled = encodePendingCommitFenceLocked();
  encodeCBOrderSignalLocked(_commandBuffer);
  [_commandBuffer commitAndContinue];
  encodeCBOrderWaitLocked(_commandBuffer);
  _commandBufferHasMPSWork = false;
  _cbFencePending = false;
  if (signaled > 0) {
    markFenceCommitted(signaled);
  }
}

void MPSStream::endKernelCoalescingLocked(bool forCommit) {
  if (void* cap = _captureImpl.load(std::memory_order_acquire)) {
    mpsCaptureResetEncoderState(cap);
    return;
  }
  if (_commandEncoder) {
    if (!forCommit && _cbFence) {
      if (_commandEncoder == (id<MTLComputeCommandEncoder>)_concurrentEncoder) {
        [(TPMetalConcurrentComputeEncoder*)_concurrentEncoder
            endEncodingWithFence:(id<MTLFence>)_cbFence];
      } else {
        [_commandEncoder updateFence:(id<MTLFence>)_cbFence];
        [_commandEncoder endEncoding];
      }
      _cbFencePending = true;
    } else {
      [_commandEncoder endEncoding];
      _cbFencePending = false;
    }
    [_commandEncoder release];
    _commandEncoder = nil;
  }
}

void MPSStream::endKernelCoalescing() {
  endKernelCoalescingLocked(/*forCommit=*/false);
}

void MPSStream::flush() {
  if (_metalCommandBuffer) {
    const uint64_t signaled = encodePendingCommitFenceLocked();
    attachKeepAliveToCB(_metalCommandBuffer);
    encodeCBOrderSignalLocked(_metalCommandBuffer);
    [_metalCommandBuffer commit];
    if (_prevMetalCommandBuffer) {
      [_prevMetalCommandBuffer release];
    }
    _prevMetalCommandBuffer = _metalCommandBuffer;
    _metalCommandBuffer = nil;
    _metalCBIsUnretained = false;
    _metalCBExternalUsed = false;
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
  }
  if (_commandBuffer) {
    const uint64_t signaled = encodePendingCommitFenceLocked();
    encodeCBOrderSignalLocked(_commandBuffer);
    [_commandBuffer commit];
    if (!_enableCommitAndContinue) {
      if (_prevCommandBuffer) {
        [_prevCommandBuffer release];
      }
      _prevCommandBuffer = _commandBuffer;
    } else {
      [_commandBuffer release];
    }
    _commandBuffer = nil;
    _commandBufferHasMPSWork = false;
    _cbFencePending = false;
    if (signaled > 0) {
      markFenceCommitted(signaled);
    }
  }
}

void MPSStream::addCompletedHandler(MTLCommandBufferHandler block) {
  std::lock_guard<std::mutex> lock(*_streamMutex);
  @autoreleasepool {
    [activeMetalCommandBuffer() addCompletedHandler:block];
  }
}

void MPSStream::copy(MTLBuffer_t srcBuffer,
                     MTLBuffer_t dstBuffer,
                     size_t length,
                     size_t srcOffset,
                     size_t dstOffset,
                     SyncType syncType) {
  std::lock_guard<std::mutex> lock(*_streamMutex);
  if (void* cap = _captureImpl.load(std::memory_order_acquire)) {
    if (syncType == SyncType::COMMIT_AND_WAIT) {
      mpsCaptureGuardHostSync(cap, "MPSStream::copy(COMMIT_AND_WAIT)");
    }
    mpsCaptureResetEncoderState(cap);
    mpsCaptureRecordBlit(cap, (__bridge void*)srcBuffer, srcOffset,
                         (__bridge void*)dstBuffer, dstOffset, length);
    return;
  }
  @autoreleasepool {
    endKernelCoalescingLocked(/*forCommit=*/false);
    id<MTLCommandBuffer> cb = activeMetalCommandBuffer();
    keepAliveLocked(srcBuffer);
    keepAliveLocked(dstBuffer);
    id<MTLBlitCommandEncoder> blitEncoder = [cb blitCommandEncoder];
    if (_cbFencePending && _cbFence) {
      [blitEncoder waitForFence:(id<MTLFence>)_cbFence];
      _cbFencePending = false;
    }

    // Large blits are split into 2 GiB chunks so single copyFromBuffer calls
    // stay well below the 4 GiB Metal limit.
    constexpr size_t max_copy_size = 0x80000000;
    size_t bytes_copied = 0;
    size_t bytes_remains = length;
    while (bytes_remains > 0) {
      const NSUInteger bytes_to_copy = std::min(max_copy_size, bytes_remains);
      [blitEncoder copyFromBuffer:srcBuffer
                     sourceOffset:(NSUInteger)srcOffset + bytes_copied
                         toBuffer:dstBuffer
                destinationOffset:(NSUInteger)dstOffset + bytes_copied
                             size:bytes_to_copy];
      bytes_copied += bytes_to_copy;
      bytes_remains -= bytes_to_copy;
    }
    if (syncType != SyncType::COMMIT &&
        syncType != SyncType::COMMIT_AND_WAIT &&
        syncType != SyncType::COMMIT_AND_CONTINUE && _cbFence) {
      [blitEncoder updateFence:(id<MTLFence>)_cbFence];
      _cbFencePending = true;
    }
    [blitEncoder endEncoding];

    synchronize(syncType);
  }
}

void MPSStream::encodeMPSGraphLocked(MPSGraph* mpsGraph,
                                     NSDictionary* feeds,
                                     NSDictionary* results) {
  endKernelCoalescingLocked(/*forCommit=*/true);
  @try {
    [mpsGraph encodeToCommandBuffer:commandBuffer()
                              feeds:feeds
                   targetOperations:nil
                  resultsDictionary:results
                executionDescriptor:_executionDescriptor];
  } @catch (NSException* e) {
    std::string reason =
        [e reason] ? std::string([[e reason] UTF8String])
                   : std::string("unknown");
    throw tensorplay::RuntimeError(
        {__FILE__, __func__, __LINE__},
        tensorplay::detail::format_msg("MPSGraph encode failed: ", reason));
  }
}

void MPSStream::executeMPSGraph(MPSGraph* mpsGraph,
                                NSDictionary* feeds,
                                NSDictionary* results,
                                SyncType syncType) {
  std::lock_guard<std::mutex> lock(*_streamMutex);
  if (void* cap = _captureImpl.load(std::memory_order_acquire)) {
    if (syncType == SyncType::COMMIT_AND_WAIT) {
      mpsCaptureGuardHostSync(cap,
                              "MPSStream::executeMPSGraph(COMMIT_AND_WAIT)");
    }
    mpsCaptureResetEncoderState(cap);
    mpsCaptureRecordMPSGraph(cap, (__bridge void*)mpsGraph,
                             (__bridge void*)feeds, (__bridge void*)results);
    return;
  }
  @autoreleasepool {
    encodeMPSGraphLocked(mpsGraph, feeds, results);
    SyncType effective = syncType;
    if (!_enableCommitAndContinue && syncType != SyncType::COMMIT_AND_WAIT) {
      effective = SyncType::COMMIT;
    }
    synchronize(effective);
  }
}

//-----------------------------------------------------------------
//  MPSStreamImpl & Free Helpers
//-----------------------------------------------------------------

MPSStream* MPSStreamImpl::getInstance() {
  static MPSStream* _stream = []() {
    auto* s = new MPSStream(
        Stream(Stream::UNSAFE, Device(DeviceType::MPS, 0), 0));
    g_default_stream.store(s, std::memory_order_release);
    return s;
  }();
  return _stream;
}

MPSStream* getDefaultMPSStream() {
  return MPSStreamImpl::getInstance();
}

MPSStream* getCurrentMPSStream() {
  if (tls_current_stream == nullptr) {
    tls_current_stream = getDefaultMPSStream();
  }
  return tls_current_stream;
}

void setCurrentMPSStream(MPSStream* stream) {
  tls_current_stream = stream;
}

void synchronizeHostAccess() {
  MPSStream* stream = getCurrentMPSStream();
  if (void* cap = stream->captureImpl()) {
    mpsCaptureGuardHostSync(cap, "synchronizeHostAccess");
    return;
  }
  mpsCaptureCheckGlobalHostSync("synchronizeHostAccess");
  if (!stream->hasPendingWork()) {
    return;
  }
  std::lock_guard<std::mutex> lock(stream->mutex());
  if (!stream->hasPendingWork()) {
    return;
  }
  @autoreleasepool {
    stream->synchronize(SyncType::COMMIT_AND_WAIT);
  }
}

MPSStream* getStreamFromPool() {
  std::call_once(streamPoolOnce, initStreamPool);
  const uint32_t idx = streamPoolIndex.fetch_add(1, std::memory_order_relaxed);
  return streamPool[idx % kStreamsPerPool];
}

MPSStream* getStreamFromStream(const Stream& stream) {
  if (stream.device_type() != DeviceType::MPS) {
    return getDefaultMPSStream();
  }
  if (stream.id() == 0) {
    return getDefaultMPSStream();
  }
  std::call_once(streamPoolOnce, initStreamPool);
  const uint64_t idx = stream.id() - 1;
  if (idx < kStreamsPerPool) {
    return streamPool[idx];
  }
  return getDefaultMPSStream();
}

MPSStream* getActiveMPSStreamById(uint32_t id) {
  if (id == 0) {
    return g_default_stream.load(std::memory_order_acquire);
  }
  if (id <= static_cast<uint32_t>(kStreamsPerPool) &&
      streamPoolInitialized.load(std::memory_order_acquire)) {
    return streamPool[id - 1];
  }
  return nullptr;
}

void registerResidencySet(void* residency_set) {
  if (!residency_set) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(g_residency_mutex);
    if (std::find(g_registered_residency_sets.begin(),
                  g_registered_residency_sets.end(),
                  residency_set) == g_registered_residency_sets.end()) {
      g_registered_residency_sets.push_back(residency_set);
    }
  }
  if (MPSStream* def = g_default_stream.load(std::memory_order_acquire)) {
    def->attachResidencySet(residency_set);
  }
  if (streamPoolInitialized.load(std::memory_order_acquire)) {
    for (int i = 0; i < kStreamsPerPool; ++i) {
      if (streamPool[i]) {
        streamPool[i]->attachResidencySet(residency_set);
      }
    }
  }
}

void unregisterResidencySet(void* residency_set) {
  if (!residency_set) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(g_residency_mutex);
    g_registered_residency_sets.erase(
        std::remove(g_registered_residency_sets.begin(),
                    g_registered_residency_sets.end(),
                    residency_set),
        g_registered_residency_sets.end());
  }
  if (MPSStream* def = g_default_stream.load(std::memory_order_acquire)) {
    def->detachResidencySet(residency_set);
  }
  if (streamPoolInitialized.load(std::memory_order_acquire)) {
    for (int i = 0; i < kStreamsPerPool; ++i) {
      if (streamPool[i]) {
        streamPool[i]->detachResidencySet(residency_set);
      }
    }
  }
}

void synchronizeAllMPSStreams(SyncType syncType) {
  // Always synchronize the default stream under its serialization mutex so a
  // background thread encoding onto stream 0 cannot race with the drain.
  if (MPSStream* def = g_default_stream.load(std::memory_order_acquire)) {
    if (def->hasPendingWork() || syncType == SyncType::COMMIT_AND_WAIT) {
      std::lock_guard<std::mutex> lock(def->mutex());
      @autoreleasepool {
        def->synchronize(syncType);
      }
    }
  }
  if (streamPoolInitialized.load(std::memory_order_acquire)) {
    for (int i = 0; i < kStreamsPerPool; ++i) {
      MPSStream* stream = streamPool[i];
      if (!stream || !stream->hasPendingWork()) {
        continue;
      }
      std::lock_guard<std::mutex> lock(stream->mutex());
      @autoreleasepool {
        stream->synchronize(syncType);
      }
    }
  }
}

uint32_t streamPoolSize() {
  return static_cast<uint32_t>(kStreamsPerPool);
}

uint32_t getStreamFromPoolId() {
  return static_cast<uint32_t>(getStreamFromPool()->unwrap().id());
}

uint32_t getCurrentStreamId() {
  return static_cast<uint32_t>(getCurrentMPSStream()->unwrap().id());
}

bool setCurrentStreamId(uint32_t id) {
  if (id > streamPoolSize()) {
    return false;
  }
  setCurrentMPSStream(getStreamFromStream(
      Stream(Stream::UNSAFE, Device(DeviceType::MPS, 0), id)));
  return true;
}

void synchronizeStreamId(uint32_t id, SyncType syncType) {
  MPSStream* stream = getActiveMPSStreamById(id);
  if (!stream || !stream->hasPendingWork()) {
    return;
  }
  std::lock_guard<std::mutex> lock(stream->mutex());
  @autoreleasepool {
    stream->synchronize(syncType);
  }
}

bool streamHasPendingWork(uint32_t id) {
  MPSStream* stream = getActiveMPSStreamById(id);
  return stream ? stream->hasPendingWork() : false;
}

} // namespace mps
} // namespace tensorplay
