// MPS GPU-timeline support for the native profiler (USE_MPS builds only;
// CPU-only builds resolve through ProfilerGpu.cpp).
//
// Timing tiers (selected automatically at runtime):
//   0. Metal 4 hardware MTL4CounterHeap (macOS 26.0+): direct command-buffer
//      / compute-encoder timestamp writes with cross-queue MTLSharedEvent
//      ordering so eager Metal 3 dispatches, inline Metal 4 dispatches, and
//      Metal 4 CommandGraph replays all record exact GPU durations.
//   1. Metal 3 hardware MTLCounterSampleBuffer (stage-boundary GPU timestamps
//      via MTLCommonCounterSetTimestamp + CPU/GPU clock baseline calibration)
//      when Metal 4 counter heaps are unavailable. Preserves command-buffer
//      coalescing while measuring true GPU execution time per op.
//   2. Command-buffer GPUStartTime / GPUEndTime (via addCompletedHandler +
//      per-op commit) when hardware counter sampling is unavailable.
//   3. Host steady_clock fallback if neither hardware counter nor command
//      buffer GPU timestamps produce a valid sample (e.g. buffer overflow,
//      active graph capture, or virtualized GPU with zeroed timestamps).
//
// Outside a profiling session the dispatch hot path pays only the single
// acquire-load of g_gpu_timing.

#include "Profiler.h"

#ifdef USE_MPS

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <Metal/Metal.h>
#pragma clang diagnostic pop

#include <mach/mach_time.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace tensorplay {
namespace prof {

namespace {

constexpr NSUInteger kMaxCounterSamples = 16384;
constexpr NSUInteger kInvalidSample = static_cast<NSUInteger>(-1);

enum class MpsTimingMode {
  kUnprobed,
  kMetal4CounterHeap,
  kCounterSample,
  kCommandBuffer,
  kHostFallback,
};

struct CmdBufTiming {
  std::atomic<double> gpu_ms{-1.0};
};

struct PendingPair {
  size_t slot;
  int device;
  float host_ms;
  uint64_t epoch;
  NSUInteger start_sample;
  NSUInteger end_sample;
  std::shared_ptr<CmdBufTiming> cb_timing;
};

std::mutex g_mps_mutex;
std::vector<PendingPair>* g_pending = nullptr;
std::atomic<uint64_t> g_epoch{0};

// Tracks active MPS GpuTimerPair nesting depth on the calling thread. Nested
// ops (e.g. storage_offset() dispatched inside run_serialized() while holding
// MPSStream::mutex() and an open compute encoder) skip Metal stream locking
// and encoder boundaries to prevent self-deadlock and mid-dispatch flushes.
thread_local uint32_t t_mps_timer_depth = 0;

// Acquires stream->mutex() without risking self-deadlock if an unprofiled
// caller invokes a profiled op while already holding the stream lock.
std::unique_lock<std::mutex> try_lock_stream(mps::MPSStream* stream) {
  std::unique_lock<std::mutex> lock(stream->mutex(), std::try_to_lock);
  if (lock.owns_lock()) {
    return lock;
  }
  for (int i = 0; i < 64; ++i) {
    std::this_thread::yield();
    if (lock.try_lock()) {
      return lock;
    }
  }
  return lock;
}

MpsTimingMode g_timing_mode = MpsTimingMode::kUnprobed;
// Retained id<MTL4CounterHeap> stored as opaque id so macOS < 26 SDKs compile
// without availability diagnostics at global scope.
id g_mtl4_counter_heap = nil;
id<MTLCounterSampleBuffer> g_sample_buffer = nil;
id<MTLBuffer> g_scratch_buffer = nil;
// Per-stream intra-device GPU barrier shared events (indexed by streamId
// 0..32) so both Metal 3 stage-boundary timestamp blits and Metal 4
// MTL4CounterHeap writes strictly bracket compute/blit/Graph replay work
// without serializing unrelated streams.
constexpr size_t kMaxTrackedStreams = 33;
id<MTLSharedEvent> g_stream_barrier_events[kMaxTrackedStreams] = {};
uint64_t g_stream_barrier_values[kMaxTrackedStreams] = {};
NSUInteger g_max_samples = kMaxCounterSamples;
NSUInteger g_next_sample = 0;

bool g_has_baseline = false;
MTLTimestamp g_cpu_ts_start = 0;
MTLTimestamp g_gpu_ts_start = 0;
uint64_t g_wall_ns_start = 0;

void ensure_pending_locked() {
  if (!g_pending) {
    g_pending = new std::vector<PendingPair>();
  }
}

uint64_t steady_now_ns() {
  return static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
}

void probe_timing_mode_locked() {
  if (g_timing_mode != MpsTimingMode::kUnprobed) {
    return;
  }
  if (!mps::is_available()) {
    g_timing_mode = MpsTimingMode::kHostFallback;
    return;
  }
  id<MTLDevice> dev = mps::MPSDevice::getInstance()->device();
  const auto& caps = mps::MPSDevice::getInstance()->caps();

  @autoreleasepool {
    // Tier 0: Metal 4 MTL4CounterHeap (macOS 26.0+) — supports both Metal 3
    // and Metal 4 command queues as well as Metal 4 Graph replays.
    // Clamp requested entry count to AGX-supported page-sized capacities
    // (2048 entries = 16 KiB Apple Silicon page, fallback 1024) so AGX never
    // rejects oversized heaps.
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if (caps.hasMetal4 &&
          [dev respondsToSelector:@selector(newCounterHeapWithDescriptor:error:)]) {
        constexpr NSUInteger kMtl4Candidates[] = {2048, 1024, 512};
        for (NSUInteger candidate_count : kMtl4Candidates) {
          MTL4CounterHeapDescriptor* desc =
              [[MTL4CounterHeapDescriptor new] autorelease];
          desc.type = MTL4CounterHeapTypeTimestamp;
          desc.count = candidate_count;
          NSError* err = nil;
          id<MTL4CounterHeap> heap =
              [dev newCounterHeapWithDescriptor:desc error:&err];
          if (heap &&
              [heap respondsToSelector:@selector(resolveCounterRange:)]) {
            g_mtl4_counter_heap = heap;
            g_max_samples = candidate_count;
            g_timing_mode = MpsTimingMode::kMetal4CounterHeap;
            return;
          }
          [heap release];
        }
      }
    }
#endif

    // Tier 1: Metal 3.2 MTLCounterSampleBuffer at stage boundaries.
    if (caps.hasCounterSampling &&
        [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
      id<MTLCounterSet> ts_set = nil;
      for (id<MTLCounterSet> cs in [dev counterSets]) {
        if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) {
          ts_set = cs;
          break;
        }
      }
      if (ts_set) {
        MTLCounterSampleBufferDescriptor* desc =
            [[MTLCounterSampleBufferDescriptor new] autorelease];
        desc.counterSet = ts_set;
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = kMaxCounterSamples;
        desc.label = @"TensorPlayProfilerTimestamps";
        NSError* err = nil;
        id<MTLCounterSampleBuffer> buf =
            [dev newCounterSampleBufferWithDescriptor:desc error:&err];
        id<MTLBuffer> scratch =
            buf ? [dev newBufferWithLength:16
                                   options:MTLResourceStorageModePrivate]
                : nil;
        if (buf && scratch) {
          g_sample_buffer = buf;
          g_scratch_buffer = scratch;
          g_max_samples = kMaxCounterSamples;
          g_timing_mode = MpsTimingMode::kCounterSample;
          return;
        }
        [scratch release];
        [buf release];
      }
    }
  }

  g_timing_mode = MpsTimingMode::kCommandBuffer;
}

// Encodes a Metal 4 MTL4CounterHeap timestamp write at `sample_idx`.
// - `is_start == true`: closes any open Metal 4 compute encoder and records a
//   timestamp on the stream's MTL4CommandBuffer. Subsequent Metal 3 ops or
//   external Metal 4 Graph replays automatically bridge behind this command
//   buffer via MPSStream's timeline event; inline Metal 4 ops append directly
//   onto the same command buffer.
// - `is_start == false`: emits a stream-local MTLSharedEvent signal+wait
//   barrier so any prior Metal 3 command buffer, inline Metal 4 encoder, or
//   external Metal 4 Graph replay finishes on the GPU before the end timestamp
//   is written.
bool encode_mtl4_timestamp_sample(mps::MPSStream* stream,
                                  id counter_heap_obj,
                                  id<MTLSharedEvent> barrier_event,
                                  uint64_t barrier_val,
                                  NSUInteger sample_idx,
                                  bool is_start) {
#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    if (!stream || !counter_heap_obj || !stream->hasMetal4() ||
        stream->isCapturing()) {
      return false;
    }
    auto lock = try_lock_stream(stream);
    if (!lock.owns_lock()) {
      return false;
    }
    if (stream->isCapturing()) {
      return false;
    }
    @autoreleasepool {
      id<MTL4CounterHeap> heap = (id<MTL4CounterHeap>)counter_heap_obj;
      stream->endMTL4Encoding();
      if (!is_start && barrier_event) {
        stream->encodeSignalSharedEvent((void*)barrier_event, barrier_val);
        stream->encodeWaitSharedEvent((void*)barrier_event, barrier_val);
      }
      id<MTL4CommandBuffer> cb4 = stream->mtl4CommandBuffer();
      if (!cb4) {
        return false;
      }
      if ([cb4 respondsToSelector:@selector(writeTimestampIntoHeap:atIndex:)]) {
        [cb4 writeTimestampIntoHeap:heap atIndex:sample_idx];
        return true;
      }
      id<MTL4ComputeCommandEncoder> enc = stream->mtl4ComputeEncoder();
      if (enc &&
          [enc respondsToSelector:@selector
               (writeTimestampWithGranularity:intoHeap:atIndex:)]) {
        [enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed
                                  intoHeap:heap
                                   atIndex:sample_idx];
        stream->endMTL4Encoding();
        return true;
      }
      return false;
    }
  }
#else
  (void)stream;
  (void)counter_heap_obj;
  (void)barrier_event;
  (void)barrier_val;
  (void)sample_idx;
  (void)is_start;
#endif
  return false;
}

// Encodes a minimal stage-boundary blit pass carrying a hardware timestamp
// sample at `sample_idx`, paired with an intra-device MTLSharedEvent GPU
// barrier so Apple Silicon's out-of-order blit/compute scheduler cannot
// reorder the timestamp pass past the op being timed.
// - `is_start == true`: samples at end-of-blit then signals+waits barrier
//   before the op starts.
// - `is_start == false`: signals+waits barrier after the op finishes then
//   samples at start-of-blit.
bool encode_timestamp_sample(mps::MPSStream* stream,
                             id<MTLCounterSampleBuffer> sample_buffer,
                             id<MTLBuffer> scratch_buffer,
                             id<MTLSharedEvent> barrier_event,
                             uint64_t barrier_val,
                             NSUInteger sample_idx,
                             bool is_start) {
  if (!stream || stream->isCapturing()) {
    return false;
  }
  auto lock = try_lock_stream(stream);
  if (!lock.owns_lock()) {
    return false;
  }
  if (stream->isCapturing()) {
    return false;
  }
  @autoreleasepool {
    stream->endKernelCoalescing();
    id<MTLCommandBuffer> cb = stream->metalCommandBuffer();
    if (!is_start && barrier_event) {
      [cb encodeSignalEvent:barrier_event value:barrier_val];
      [cb encodeWaitForEvent:barrier_event value:barrier_val];
    }
    MTLBlitPassDescriptor* pass = [MTLBlitPassDescriptor blitPassDescriptor];
    pass.sampleBufferAttachments[0].sampleBuffer = sample_buffer;
    if (is_start) {
      pass.sampleBufferAttachments[0].startOfEncoderSampleIndex =
          MTLCounterDontSample;
      pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = sample_idx;
    } else {
      pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = sample_idx;
      pass.sampleBufferAttachments[0].endOfEncoderSampleIndex =
          MTLCounterDontSample;
    }
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoderWithDescriptor:pass];
    if (blit) {
      [blit fillBuffer:scratch_buffer range:NSMakeRange(0, 4) value:0];
      [blit endEncoding];
    }
    if (is_start && barrier_event) {
      [cb encodeSignalEvent:barrier_event value:barrier_val];
      [cb encodeWaitForEvent:barrier_event value:barrier_val];
    }
  }
  return true;
}

id<MTLSharedEvent> get_stream_barrier_locked(mps::MPSStream* stream,
                                             uint64_t* out_val) {
  const uint32_t sid = stream->streamId();
  if (sid >= kMaxTrackedStreams) {
    *out_val = 0;
    return nil;
  }
  if (!g_stream_barrier_events[sid]) {
    g_stream_barrier_events[sid] = [stream->device() newSharedEvent];
  }
  *out_val = ++g_stream_barrier_values[sid];
  return g_stream_barrier_events[sid];
}

double compute_ns_per_gpu_tick(MTLTimestamp cpu0,
                               MTLTimestamp gpu0,
                               uint64_t wall0,
                               MTLTimestamp cpu1,
                               MTLTimestamp gpu1,
                               uint64_t wall1) {
  if (gpu1 <= gpu0 || cpu1 <= cpu0) {
    return 0.0;
  }
  const double gpu_delta = static_cast<double>(gpu1 - gpu0);
  const double cpu_delta = static_cast<double>(cpu1 - cpu0);
  const double wall_delta =
      wall1 > wall0 ? static_cast<double>(wall1 - wall0) : 0.0;

  mach_timebase_info_data_t tb{};
  mach_timebase_info(&tb);
  const double mach_ns =
      (tb.denom > 0)
          ? cpu_delta * (static_cast<double>(tb.numer) /
                         static_cast<double>(tb.denom))
          : cpu_delta;

  // Match against steady_clock wall time to handle both nanosecond-native
  // MTLTimestamp and raw Mach-tick MTLTimestamp identically across macOS
  // versions without relying on clock-domain assumptions.
  double cpu_ns = cpu_delta;
  if (wall_delta > 0.0) {
    const double err_direct = std::abs(cpu_delta - wall_delta);
    const double err_mach = std::abs(mach_ns - wall_delta);
    if (err_mach < err_direct) {
      cpu_ns = mach_ns;
    }
  }
  return cpu_ns / gpu_delta;
}

} // namespace

// Global (not TLS): MPS dispatches can originate from any worker thread.
TENSORPLAY_API std::atomic<bool> g_gpu_timing{false};
// Kept so generated code and Profiler.h stay backend-agnostic.
TENSORPLAY_API std::atomic<uint32_t> g_ext_warmup{0};

void GpuTimerPair::arm_live(const Device& device) {
  if (arm_device(device)) return;
  if (!device.is_mps()) return;
  if (!g_gpu_timing.load(std::memory_order_acquire)) return;

  gpu_device_ = static_cast<int>(device.index());
  arm_ns_ = steady_now_ns();
  gpu_start_ = nullptr;
  gpu_stream_ = nullptr;
  armed_ = true;

  const uint32_t prev_depth = t_mps_timer_depth++;
  if (prev_depth > 0 || !mps::is_available()) {
    return;
  }

  mps::MPSStream* stream = mps::getCurrentMPSStream();
  if (!stream || stream->isCapturing()) {
    return;
  }
  gpu_stream_ = stream;

  MpsTimingMode mode = MpsTimingMode::kHostFallback;
  NSUInteger start_idx = kInvalidSample;
  id mtl4_heap = nil;
  id<MTLCounterSampleBuffer> sample_buf = nil;
  id<MTLBuffer> scratch_buf = nil;
  id<MTLSharedEvent> barrier_ev = nil;
  uint64_t barrier_val = 0;
  bool need_baseline = false;

  {
    std::lock_guard<std::mutex> lock(g_mps_mutex);
    probe_timing_mode_locked();
    mode = g_timing_mode;
    if (mode == MpsTimingMode::kMetal4CounterHeap ||
        mode == MpsTimingMode::kCounterSample) {
      if (!g_has_baseline) {
        g_has_baseline = true;
        need_baseline = true;
      }
      if (g_next_sample + 2 <= g_max_samples) {
        start_idx = g_next_sample++;
        mtl4_heap = g_mtl4_counter_heap;
        sample_buf = g_sample_buffer;
        scratch_buf = g_scratch_buffer;
        barrier_ev = get_stream_barrier_locked(stream, &barrier_val);
      }
    }
  }

  if (need_baseline) {
    id<MTLDevice> dev = mps::MPSDevice::getInstance()->device();
    MTLTimestamp cpu0 = 0;
    MTLTimestamp gpu0 = 0;
    const uint64_t wall0 = steady_now_ns();
    [dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
    std::lock_guard<std::mutex> lock(g_mps_mutex);
    g_cpu_ts_start = cpu0;
    g_gpu_ts_start = gpu0;
    g_wall_ns_start = wall0;
  }

  if (mode == MpsTimingMode::kMetal4CounterHeap &&
      start_idx != kInvalidSample) {
    if (encode_mtl4_timestamp_sample(stream, mtl4_heap, barrier_ev, barrier_val,
                                     start_idx, /*is_start=*/true)) {
      gpu_start_ =
          reinterpret_cast<void*>(static_cast<uintptr_t>(start_idx + 1));
    }
  } else if (mode == MpsTimingMode::kCounterSample &&
             start_idx != kInvalidSample) {
    if (encode_timestamp_sample(stream, sample_buf, scratch_buf, barrier_ev,
                                barrier_val, start_idx, /*is_start=*/true)) {
      gpu_start_ =
          reinterpret_cast<void*>(static_cast<uintptr_t>(start_idx + 1));
    }
  } else if (mode == MpsTimingMode::kCommandBuffer) {
    // Close any prior pending work so this op runs in its own command buffer
    // slice for GPUStartTime / GPUEndTime isolation.
    auto lock = try_lock_stream(stream);
    if (lock.owns_lock() && !stream->isCapturing()) {
      @autoreleasepool {
        if (stream->hasPendingWork()) {
          stream->synchronize(mps::SyncType::COMMIT);
        }
      }
    }
  }
}

void GpuTimerPair::close_live() {
  if (device_start_ || device_pushed_) {
    close_device();
    return;
  }
  if (!armed_) return;
  armed_ = false;
  if (t_mps_timer_depth > 0) {
    --t_mps_timer_depth;
  }

  const int device = gpu_device_;
  auto* stream = static_cast<mps::MPSStream*>(gpu_stream_);
  const uintptr_t encoded_start = reinterpret_cast<uintptr_t>(gpu_start_);
  gpu_device_ = -1;
  gpu_stream_ = nullptr;
  gpu_start_ = nullptr;

  if (!rec_.live_) return;  // exception path: no slot to attribute to

  const uint64_t end_ns = steady_now_ns();
  const float host_ms =
      static_cast<float>(static_cast<double>(end_ns - arm_ns_) / 1e6);
  const size_t slot = rec_.slot_;
  const uint64_t epoch = g_epoch.load(std::memory_order_relaxed);

  NSUInteger start_idx =
      encoded_start > 0 ? static_cast<NSUInteger>(encoded_start - 1)
                        : kInvalidSample;
  NSUInteger end_idx = kInvalidSample;
  MpsTimingMode mode = MpsTimingMode::kHostFallback;
  id mtl4_heap = nil;
  id<MTLCounterSampleBuffer> sample_buf = nil;
  id<MTLBuffer> scratch_buf = nil;
  id<MTLSharedEvent> barrier_ev = nil;
  uint64_t barrier_val = 0;

  if (stream && !stream->isCapturing()) {
    std::lock_guard<std::mutex> lock(g_mps_mutex);
    mode = g_timing_mode;
    if ((mode == MpsTimingMode::kMetal4CounterHeap ||
         mode == MpsTimingMode::kCounterSample) &&
        start_idx != kInvalidSample && g_next_sample < g_max_samples) {
      end_idx = g_next_sample++;
      mtl4_heap = g_mtl4_counter_heap;
      sample_buf = g_sample_buffer;
      scratch_buf = g_scratch_buffer;
      barrier_ev = get_stream_barrier_locked(stream, &barrier_val);
    }
  } else {
    start_idx = kInvalidSample;
  }

  std::shared_ptr<CmdBufTiming> cb_timing;
  if (mode == MpsTimingMode::kMetal4CounterHeap &&
      start_idx != kInvalidSample && end_idx != kInvalidSample && stream) {
    if (!encode_mtl4_timestamp_sample(stream, mtl4_heap, barrier_ev,
                                      barrier_val, end_idx,
                                      /*is_start=*/false)) {
      start_idx = kInvalidSample;
      end_idx = kInvalidSample;
    }
  } else if (mode == MpsTimingMode::kCounterSample &&
             start_idx != kInvalidSample && end_idx != kInvalidSample &&
             stream) {
    if (!encode_timestamp_sample(stream, sample_buf, scratch_buf, barrier_ev,
                                 barrier_val, end_idx, /*is_start=*/false)) {
      start_idx = kInvalidSample;
      end_idx = kInvalidSample;
    }
  } else if (mode == MpsTimingMode::kCommandBuffer && stream &&
             !stream->isCapturing()) {
    auto lock = try_lock_stream(stream);
    if (lock.owns_lock() && !stream->isCapturing()) {
      @autoreleasepool {
        if (stream->hasPendingWork()) {
          cb_timing = std::make_shared<CmdBufTiming>();
          auto timing_ref = cb_timing;
          [stream->metalCommandBuffer()
              addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                const CFTimeInterval s = [cb GPUStartTime];
                const CFTimeInterval e = [cb GPUEndTime];
                if (s > 0.0 && e >= s) {
                  timing_ref->gpu_ms.store((e - s) * 1000.0,
                                           std::memory_order_release);
                }
              }];
          stream->synchronize(mps::SyncType::COMMIT);
        }
      }
    }
  }

  std::lock_guard<std::mutex> lock(g_mps_mutex);
  ensure_pending_locked();
  g_pending->push_back(
      {slot, device, host_ms, epoch, start_idx, end_idx, std::move(cb_timing)});
}

// Binding-layer resolution API.
TENSORPLAY_API void gpu_resolve_all(
    std::vector<Event>& events,
    const std::function<void(Event&, float ms)>& emit) {
  resolve_device_pairs(events, emit);

  std::vector<PendingPair> pending;
  uint64_t epoch = 0;
  NSUInteger sample_count = 0;
  MTLTimestamp cpu0 = 0;
  MTLTimestamp gpu0 = 0;
  uint64_t wall0 = 0;
  bool had_baseline = false;
  MpsTimingMode resolved_mode = MpsTimingMode::kHostFallback;

  {
    std::lock_guard<std::mutex> lock(g_mps_mutex);
    epoch = g_epoch.load(std::memory_order_relaxed);
    if (!g_pending || g_pending->empty()) {
      g_next_sample = 0;
      g_has_baseline = false;
      g_epoch.fetch_add(1, std::memory_order_acq_rel);
      return;
    }
    pending.swap(*g_pending);
    sample_count = g_next_sample;
    cpu0 = g_cpu_ts_start;
    gpu0 = g_gpu_ts_start;
    wall0 = g_wall_ns_start;
    had_baseline = g_has_baseline;
    resolved_mode = g_timing_mode;
  }

  // Drain all MPS streams (both Metal 3 and Metal 4 queues) so GPU counter
  // samples and command-buffer completion handlers finish before reading.
  if (mps::is_available()) {
    mps::synchronizeAllMPSStreams(mps::SyncType::COMMIT_AND_WAIT);
  }

  std::vector<uint64_t> resolved_timestamps;
  double ns_per_gpu_tick = 0.0;

  if (sample_count > 0 && mps::is_available()) {
    id<MTLDevice> dev = mps::MPSDevice::getInstance()->device();
    MTLTimestamp cpu1 = 0;
    MTLTimestamp gpu1 = 0;
    const uint64_t wall1 = steady_now_ns();
    [dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];

    if (had_baseline) {
      ns_per_gpu_tick =
          compute_ns_per_gpu_tick(cpu0, gpu0, wall0, cpu1, gpu1, wall1);
    }

    std::lock_guard<std::mutex> lock(g_mps_mutex);
    @autoreleasepool {
      if (resolved_mode == MpsTimingMode::kMetal4CounterHeap) {
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
          if (g_mtl4_counter_heap) {
            id<MTL4CounterHeap> heap =
                (id<MTL4CounterHeap>)g_mtl4_counter_heap;
            NSData* data =
                [heap resolveCounterRange:NSMakeRange(0, sample_count)];
            if (data && [data length] >=
                            sample_count * sizeof(MTL4TimestampHeapEntry)) {
              const auto* ts =
                  static_cast<const MTL4TimestampHeapEntry*>([data bytes]);
              resolved_timestamps.resize(sample_count);
              for (NSUInteger i = 0; i < sample_count; ++i) {
                resolved_timestamps[i] = ts[i].timestamp;
              }
            }
          }
        }
#endif
      } else if (resolved_mode == MpsTimingMode::kCounterSample &&
                 g_sample_buffer) {
        NSData* data =
            [g_sample_buffer resolveCounterRange:NSMakeRange(0, sample_count)];
        if (data && [data length] >=
                        sample_count * sizeof(MTLCounterResultTimestamp)) {
          const auto* ts =
              static_cast<const MTLCounterResultTimestamp*>([data bytes]);
          resolved_timestamps.resize(sample_count);
          for (NSUInteger i = 0; i < sample_count; ++i) {
            resolved_timestamps[i] = ts[i].timestamp;
          }
        }
      }
      g_next_sample = 0;
      g_has_baseline = false;
      g_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
  } else {
    std::lock_guard<std::mutex> lock(g_mps_mutex);
    g_next_sample = 0;
    g_has_baseline = false;
    g_epoch.fetch_add(1, std::memory_order_acq_rel);
  }

  for (const auto& p : pending) {
    if (p.epoch != epoch) continue;
    if (p.slot >= events.size()) continue;

    float resolved_ms = p.host_ms;
    if (p.start_sample != kInvalidSample && p.end_sample != kInvalidSample &&
        p.start_sample < resolved_timestamps.size() &&
        p.end_sample < resolved_timestamps.size() && ns_per_gpu_tick > 0.0) {
      const uint64_t t0 = resolved_timestamps[p.start_sample];
      const uint64_t t1 = resolved_timestamps[p.end_sample];
      if (t0 != 0 && t1 != 0 && t0 != MTLCounterErrorValue &&
          t1 != MTLCounterErrorValue && t1 >= t0) {
        resolved_ms = static_cast<float>(
            static_cast<double>(t1 - t0) * ns_per_gpu_tick * 1e-6);
      }
    } else if (p.cb_timing) {
      const double cb_ms = p.cb_timing->gpu_ms.load(std::memory_order_acquire);
      if (cb_ms >= 0.0) {
        resolved_ms = static_cast<float>(cb_ms);
      }
    }

    events[p.slot].gpu_ms = resolved_ms;
    events[p.slot].gpu_start = nullptr;
    events[p.slot].gpu_end = nullptr;
    emit(events[p.slot], resolved_ms);
  }
}

TENSORPLAY_API void gpu_drain_pool() {
  drain_device_pairs();
  std::lock_guard<std::mutex> lock(g_mps_mutex);
  if (g_pending) {
    g_pending->clear();
  }
  g_next_sample = 0;
  g_has_baseline = false;
}

} // namespace prof
} // namespace tensorplay

#endif // USE_MPS
