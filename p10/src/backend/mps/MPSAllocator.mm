#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"

#include "Exception.h"
#include "Profiler.h"

#include <mach/vm_page_size.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorplay {
namespace mps {
namespace {

enum class PoolKind : uint8_t {
  SMALL = 0,    // <= 1 MiB, placement MTLHeap slabs (16 MiB default)
  MEDIUM = 1,   // (1 MiB, 32 MiB], placement MTLHeap slabs (128 MiB default)
  LARGE = 2,    // > 32 MiB, standalone pooled MTLBuffers with bounded reuse
  EXTERNAL = 3, // zero-copy host-wrapped buffers (never pooled)
};

// Use MTLResourceHazardTrackingModeUntracked whenever the stream's explicit
// concurrent-encoder hazard tracker + inter-encoder MTLFence synchronization
// is enabled, eliminating Metal's heap-granularity serialization and per-CB
// hazard-table validation overhead.
bool shouldUseUntrackedResources() {
  if (const char* env_conc = std::getenv("TP_MPS_CONCURRENT_ENCODER")) {
    if (std::strcmp(env_conc, "0") == 0) {
      return false;
    }
  }
  if (const char* env_untracked = std::getenv("TP_MPS_UNTRACKED_ALLOC")) {
    if (std::strcmp(env_untracked, "0") == 0) {
      return false;
    }
  }
  return true;
}

constexpr size_t kPtrCacheSize = 256;
constexpr size_t kPtrCacheMask = kPtrCacheSize - 1;

struct TlsPtrCacheSlot {
  const void* ptr = nullptr;
  void* mtl_buf = nullptr;
};

struct TlsPtrCache {
  uint64_t epoch = 0;
  TlsPtrCacheSlot slots[kPtrCacheSize];
};

inline size_t ptrCacheHash(const void* ptr) noexcept {
  const uintptr_t v = reinterpret_cast<uintptr_t>(ptr);
  return static_cast<size_t>(((v >> 8) ^ (v >> 18)) & kPtrCacheMask);
}

inline TlsPtrCache& tlsPtrCache() noexcept {
  static thread_local TlsPtrCache cache{};
  return cache;
}

std::atomic<uint64_t> g_next_alloc_tid{1};

inline uint64_t currentAllocTid() noexcept {
  static thread_local uint64_t tid =
      g_next_alloc_tid.fetch_add(1, std::memory_order_relaxed);
  return tid;
}

// 143 exact size-class buckets covering 100% of SMALL (<= 1 MiB) and
// MEDIUM ((1 MiB, 32 MiB]) aligned sizes in O(1) with zero tree/heap nodes.
constexpr size_t kNumFastBuckets = 144;

inline int16_t fastBucketFor(PoolKind kind, size_t size) noexcept {
  if (kind == PoolKind::SMALL) {
    if (size >= 512 && size <= 4096 && (size & 511u) == 0u) {
      return static_cast<int16_t>((size >> 9) - 1); // [0..7]
    }
    if (size > 4096 && size <= 65536 && (size & 4095u) == 0u) {
      return static_cast<int16_t>(8 + ((size - 4096) >> 12) - 1); // [8..22]
    }
    if (size > 65536 && size <= MB(1) && (size & 16383u) == 0u) {
      return static_cast<int16_t>(23 + ((size - 65536) >> 14) - 1); // [23..82]
    }
    return -1;
  }
  if (kind == PoolKind::MEDIUM) {
    constexpr size_t k256K = 256UL * 1024UL;
    constexpr size_t k512K = 512UL * 1024UL;
    constexpr size_t k1M = MB(1);
    if (size > MB(1) && size <= MB(2) && (size & (k256K - 1)) == 0u) {
      return static_cast<int16_t>(83 + ((size - MB(1)) / k256K) - 1); // [83..86]
    }
    if (size > MB(2) && size <= MB(4) && (size & (k256K - 1)) == 0u) {
      return static_cast<int16_t>(87 + ((size - MB(2)) / k256K) - 1); // [87..94]
    }
    if (size > MB(4) && size <= MB(8) && (size & (k256K - 1)) == 0u) {
      return static_cast<int16_t>(95 + ((size - MB(4)) / k256K) - 1); // [95..110]
    }
    if (size > MB(8) && size <= MB(16) && (size & (k512K - 1)) == 0u) {
      return static_cast<int16_t>(111 + ((size - MB(8)) / k512K) - 1); // [111..126]
    }
    if (size > MB(16) && size <= MB(32) && (size & (k1M - 1)) == 0u) {
      return static_cast<int16_t>(127 + ((size - MB(16)) / k1M) - 1); // [127..142]
    }
  }
  return -1;
}

struct HeapSlab;

// Tracks a single allocation or free byte range. Inside SMALL and MEDIUM pools,
// blocks form a doubly-linked partition of their owning HeapSlab in ascending
// offset order, allowing O(1) neighbor links, splitting, and coalescing. Each
// placed block owns its own id<MTLBuffer> at offset 0 relative to itself, so
// kernels bind [encoder setBuffer:buf offset:0 atIndex:i] with zero offset
// plumbing.
struct BufferBlock {
  id<MTLBuffer> buffer = nil;
  void* cpu_ptr = nullptr;
  size_t size = 0;
  size_t requested_size = 0;
  size_t offset = 0;
  HeapSlab* heap = nullptr;
  BufferBlock* prev = nullptr;
  BufferBlock* next = nullptr;
  // Intrusive doubly-linked exact-size fast free-list links.
  BufferBlock* fast_prev = nullptr;
  BufferBlock* fast_next = nullptr;
  int16_t fast_bucket = -1;
  PoolKind pool_kind = PoolKind::SMALL;
  bool in_use = false;
  bool pending_reclaim = false;
  bool is_available = false;
  bool is_external_nocopy = false;
  bool in_ptr_map = false;
  // Immutable unique identifier assigned at construction so std::set ordering
  // never mutates while a block is stored in an available set.
  uint64_t buf_id = 0;

  // Multi-stream timeline fence metadata:
  // `alloc_stream_id` records the stream active at allocation time so a free
  // occurring on a different stream still fences both streams against UAF.
  uint64_t alloc_tid = 0;
  uint32_t alloc_stream_id = 0;
  uint32_t secondary_stream_id = 0;
  uint64_t secondary_fence = 0;
  bool has_secondary_wait = false;

  static std::atomic<uint64_t> s_buffer_counter;

  BufferBlock(size_t Size,
              size_t RequestedSize,
              size_t Offset,
              HeapSlab* Heap,
              PoolKind Kind)
      : size(Size),
        requested_size(RequestedSize),
        offset(Offset),
        heap(Heap),
        pool_kind(Kind),
        buf_id(s_buffer_counter.fetch_add(1, std::memory_order_relaxed) + 1) {}

  // Lightweight search-key constructor (does not increment global counter).
  explicit BufferBlock(size_t SearchSize)
      : size(SearchSize), buf_id(0) {}

  static bool Comparator(const BufferBlock* a, const BufferBlock* b) {
    if (a->size != b->size) {
      return a->size < b->size;
    }
    if (a->heap != b->heap) {
      return reinterpret_cast<uintptr_t>(a->heap) <
             reinterpret_cast<uintptr_t>(b->heap);
    }
    if (a->offset != b->offset) {
      return a->offset < b->offset;
    }
    return a->buf_id < b->buf_id;
  }
};

std::atomic<uint64_t> BufferBlock::s_buffer_counter{0};

using BlockSet = std::set<BufferBlock*, decltype(&BufferBlock::Comparator)>;

struct HeapSlab {
  id<MTLHeap> heap = nil;
  PoolKind pool_kind = PoolKind::SMALL;
  size_t total_size = 0;
  size_t free_bytes = 0;
  size_t max_free_run = 0;
  size_t live_blocks = 0;
  size_t pending_blocks = 0;
  BufferBlock* first_block = nullptr;
  uint64_t heap_id = 0;

  static std::atomic<uint64_t> s_heap_counter;

  HeapSlab(id<MTLHeap> Heap, PoolKind Kind, size_t TotalSize)
      : heap(Heap),
        pool_kind(Kind),
        total_size(TotalSize),
        free_bytes(TotalSize),
        max_free_run(TotalSize),
        heap_id(s_heap_counter.fetch_add(1, std::memory_order_relaxed) + 1) {}

  static bool Comparator(const HeapSlab* a, const HeapSlab* b) {
    return a->heap_id < b->heap_id;
  }
};

std::atomic<uint64_t> HeapSlab::s_heap_counter{0};

using HeapSet = std::set<HeapSlab*, decltype(&HeapSlab::Comparator)>;

struct HeapPool {
  PoolKind kind;
  size_t default_slab_size;
  size_t min_split;
  size_t available_bytes = 0;
  HeapSet heaps{&HeapSlab::Comparator};
  BlockSet available_blocks{&BufferBlock::Comparator};

  HeapPool(PoolKind Kind, size_t DefaultSlabSize, size_t MinSplit)
      : kind(Kind),
        default_slab_size(DefaultSlabSize),
        min_split(MinSplit) {}
};

struct LargePool {
  size_t available_bytes = 0;
  BlockSet available_blocks{&BufferBlock::Comparator};
};

struct PendingEntry {
  BufferBlock* block = nullptr;
  uint64_t fence_value = 0;
};

struct StreamPendingQueue {
  std::deque<PendingEntry> entries;
  size_t pending_bytes = 0;
  size_t since_last_commit_count = 0;
  size_t since_last_commit_bytes = 0;
};

void releaseMPSBlock(void* ctx) noexcept;

void freePinnedHostMemory(void* ptr) {
  std::free(ptr);
}

// Inline zero-overhead profiler memory hooks: pay only a single acquire-load
// when memory profiling is inactive, and invoke outside m_mutex to keep lock
// ordering strictly disjoint from the profiler's session mutex.
inline void recordMpsMemAlloc(void* ptr, size_t nbytes, uint32_t stream_id) {
  if (__builtin_expect(
          prof::g_mem_capture.load(std::memory_order_acquire), 0)) {
    prof::mem_record_alloc(ptr, static_cast<int64_t>(nbytes),
                           /*cuda=*/true, /*device=*/0,
                           static_cast<int64_t>(stream_id));
  }
}

inline void recordMpsMemFree(void* ptr, size_t nbytes, uint32_t stream_id) {
  if (__builtin_expect(
          prof::g_mem_capture.load(std::memory_order_acquire), 0)) {
    prof::mem_record_free(ptr, static_cast<int64_t>(nbytes),
                          /*cuda=*/true, /*device=*/0,
                          static_cast<int64_t>(stream_id));
  }
}

inline size_t alignUp(size_t value, size_t alignment) {
  if (alignment <= 1) {
    return value;
  }
  return ((value + alignment - 1) / alignment) * alignment;
}

inline size_t alignDown(size_t value, size_t alignment) {
  if (alignment <= 1) {
    return value;
  }
  return (value / alignment) * alignment;
}

class MPSAllocatorImpl final : public IMPSAllocator {
 public:
  static MPSAllocatorImpl* instance() {
    static auto* inst = new MPSAllocatorImpl();
    return inst;
  }

  MPSAllocatorImpl()
      : m_device(MPSDevice::getInstance()->device()),
        m_use_untracked(shouldUseUntrackedResources()),
        m_resource_options(
            MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache |
            (m_use_untracked ? MTLResourceHazardTrackingModeUntracked
                             : MTLResourceHazardTrackingModeTracked)),
        m_alignment(computeAlignment(m_device, m_resource_options)),
        m_linear_heap_align_fast(
            probeLinearHeapAlignFast(m_device, m_alignment, m_resource_options)),
        m_max_buffer_size(computeMaxBufferSize(m_device)),
        m_recommended_max_memory(computeRecommendedMaxMemory(m_device)),
        m_small_pool(PoolKind::SMALL,
                     kSmallHeapSize,
                     std::max<size_t>(m_alignment, kSmallMinSplit)),
        m_medium_pool(PoolKind::MEDIUM,
                      kMediumHeapSize,
                      std::max<size_t>(m_alignment, kMediumMinSplit)) {
    m_low_watermark_limit.store(
        defaultLowWatermarkLimit(), std::memory_order_relaxed);
    initResidencySet();
  }

  ~MPSAllocatorImpl() override {
    emptyCache();
    destroyResidencySet();
  }

  DataPtr allocate(size_t nbytes) const override {
    return allocate(nbytes, Device(DeviceType::MPS, 0));
  }

  DataPtr allocate(size_t nbytes, const Device& requested_device) const override {
    if (!requested_device.is_mps()) {
      TP_THROW(ValueError, "MPSAllocator received a non-MPS device");
    }
    if (nbytes == 0) {
      return DataPtr(nullptr, nullptr, Device(DeviceType::MPS, 0));
    }
    BufferBlock* block = instance()->malloc(nbytes);
    return DataPtr(block->cpu_ptr, block, &releaseMPSBlock,
                   Device(DeviceType::MPS, 0));
  }

  BufferBlock* malloc(size_t requested_size) {
    if (requested_size == 0) {
      return nullptr;
    }
    if (!m_device) {
      TP_THROW(RuntimeError, "MPSAllocator: no Metal device is available");
    }
    if (requested_size > m_max_buffer_size) {
      TP_THROW(RuntimeError,
               "MPSAllocator: requested allocation of ", requested_size,
               " bytes exceeds device maxBufferLength (", m_max_buffer_size,
               " bytes)");
    }

    // Read stream id & thread id outside allocator lock.
    MPSStream* current_stream = getCurrentMPSStream();
    const uint32_t current_sid = current_stream
        ? current_stream->streamId()
        : 0u;
    const uint64_t tid = currentAllocTid();

    PoolKind kind = PoolKind::SMALL;
    size_t req_align = m_alignment;
    const size_t aligned = alignSize(requested_size, kind, req_align);
    if (aligned > m_max_buffer_size) {
      TP_THROW(RuntimeError,
               "MPSAllocator: aligned allocation of ", aligned,
               " bytes exceeds device maxBufferLength (", m_max_buffer_size,
               " bytes)");
    }

    const int16_t fast_bkt = fastBucketFor(kind, aligned);

    std::unique_lock<std::mutex> lock(m_mutex);

    // 1. O(1) exact-size fast-bin pop (zero RB-tree, zero Metal calls).
    BufferBlock* block = nullptr;
    if (fast_bkt >= 0) {
      block = popFastBinLocked(
          heapPoolFor(kind), fast_bkt, aligned, requested_size, req_align);
    }

    // 2. Reclaim ready GPU-fenced pending blocks BEFORE splitting a fresh heap
    // tail so small/medium repeated allocations reuse already-placed fence-
    // complete buffers instead of calling [MTLHeap newBufferWithLength:offset:].
    if (!block && m_total_pending_bytes > 0) {
      reclaimReadyPendingLocked();
      if (fast_bkt >= 0) {
        block = popFastBinLocked(
            heapPoolFor(kind), fast_bkt, aligned, requested_size, req_align);
      }
    }

    // 3. General best-fit / coalescing fallback.
    if (!block) {
      block =
          findOrCoalesceBlockLocked(kind, aligned, requested_size, req_align);
    }

    // 5. Grow pool (create new placement heap slab or standalone large buffer).
    if (!block) {
      block = tryGrowPoolLocked(kind, aligned, requested_size, req_align);
    }

    // 6. Recovery: drop cached large buffers & empty heaps, then retry.
    if (!block) {
      if (releaseUnusedMemoryLocked() > 0) {
        block =
            findOrCoalesceBlockLocked(kind, aligned, requested_size, req_align);
        if (!block) {
          block = tryGrowPoolLocked(kind, aligned, requested_size, req_align);
        }
      }
    }

    // 7. Last resort: wait for streams with pending frees so in-flight buffers
    // become reusable or releasable, then retry.
    if (!block && hasPendingBlocksLocked()) {
      std::vector<uint32_t> pending_streams = collectPendingStreamIdsLocked();
      lock.unlock();
      for (uint32_t sid : pending_streams) {
        synchronizeStreamId(sid, SyncType::COMMIT_AND_WAIT);
      }
      lock.lock();

      reclaimReadyPendingLocked();
      if (fast_bkt >= 0) {
        block = popFastBinLocked(
            heapPoolFor(kind), fast_bkt, aligned, requested_size, req_align);
      }
      if (!block) {
        block =
            findOrCoalesceBlockLocked(kind, aligned, requested_size, req_align);
      }
      if (!block) {
        block = tryGrowPoolLocked(kind, aligned, requested_size, req_align);
      }
      if (!block && releaseUnusedMemoryLocked() > 0) {
        block =
            findOrCoalesceBlockLocked(kind, aligned, requested_size, req_align);
        if (!block) {
          block = tryGrowPoolLocked(kind, aligned, requested_size, req_align);
        }
      }
    }

    if (!block) {
      const size_t total_reserved =
          m_total_allocated_memory.load(std::memory_order_relaxed);
      if (m_memory_fraction > 0.0 &&
          total_reserved + aligned > m_max_total_allowed_size) {
        TP_THROW(RuntimeError,
                 "MPS backend out of memory: allocating ", aligned,
                 " bytes would exceed the per-process limit of ",
                 m_max_total_allowed_size,
                 " bytes set by set_per_process_memory_fraction() (reserved: ",
                 total_reserved, " bytes, live: ",
                 m_current_allocated_memory.load(std::memory_order_relaxed),
                 " bytes)");
      }
      TP_THROW(RuntimeError,
               "MPSAllocator failed to allocate ", aligned,
               " bytes (reserved: ", total_reserved, " bytes, driver: ",
               getDriverAllocatedMemory(), " bytes)");
    }

    block->requested_size = requested_size;
    block->in_use = true;
    block->alloc_stream_id = current_sid;
    block->alloc_tid = tid;
    if (block->heap) {
      block->heap->live_blocks += 1;
    }

    const size_t new_cur =
        m_current_allocated_memory.fetch_add(block->size, std::memory_order_relaxed) +
        block->size;
    const size_t cur_total =
        m_total_allocated_memory.load(std::memory_order_relaxed);
    if (new_cur > m_peak_allocated_memory) {
      m_peak_allocated_memory = new_cur;
    }
    if (cur_total > m_peak_total_allocated_memory) {
      m_peak_total_allocated_memory = cur_total;
    }
    void* cpu_ptr = block->cpu_ptr;
    void* mtl_buf = (__bridge void*)block->buffer;
    const size_t block_size = block->size;
    if (!block->in_ptr_map) {
      m_ptr_to_block[cpu_ptr] = block;
      block->in_ptr_map = true;
    }
    lock.unlock();
    insertTlsPtrCache(cpu_ptr, mtl_buf);
    recordMpsMemAlloc(cpu_ptr, block_size, current_sid);
    return block;
  }

  void freeBlockDirect(BufferBlock* block) {
    if (!block) {
      return;
    }
    // `block` is uniquely owned by the DataPtr invoking releaseMPSBlock, so
    // reading immutable/owner metadata and signaling stream timeline fences
    // BEFORE acquiring m_mutex maintains strict stream -> allocator ordering
    // while cutting m_mutex acquisitions from 2 to 1 per free.
    void* const ptr = block->cpu_ptr;
    const uint32_t alloc_stream_id = block->alloc_stream_id;
    const size_t freed_size = block->size;
    const uint64_t alloc_tid = block->alloc_tid;

    invalidateTlsPtrOnFree(ptr, alloc_tid);

    MPSStream* current_stream = getCurrentMPSStream();
    MPSStream* owner_stream =
        (current_stream && current_stream->streamId() == alloc_stream_id)
            ? current_stream
            : getActiveMPSStreamById(alloc_stream_id);

    uint32_t primary_sid = 0;
    uint64_t primary_fence = 0;
    bool has_primary = false;

    uint32_t secondary_sid = 0;
    uint64_t secondary_fence = 0;
    bool has_secondary = false;

    if (current_stream && current_stream->hasPendingWork()) {
      primary_fence = current_stream->signalFence();
      primary_sid = current_stream->streamId();
      has_primary = true;
    }
    if (owner_stream && owner_stream != current_stream &&
        owner_stream->hasPendingWork()) {
      const uint64_t owner_fence = owner_stream->signalFence();
      if (!has_primary) {
        primary_fence = owner_fence;
        primary_sid = owner_stream->streamId();
        has_primary = true;
      } else {
        secondary_fence = owner_fence;
        secondary_sid = owner_stream->streamId();
        has_secondary = true;
      }
    }

    uint32_t stream_to_commit = kNoStreamId;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      if (!block->in_use) {
        return;
      }
      block->in_use = false;
      if (!block->is_external_nocopy) {
        m_current_allocated_memory.fetch_sub(
            block->size, std::memory_order_relaxed);
      }
      if (block->heap) {
        block->heap->live_blocks -= 1;
      }
      if (!has_primary) {
        block->pending_reclaim = false;
        returnBlockToPoolLocked(block);
      } else {
        if (block->heap) {
          block->heap->pending_blocks += 1;
        }
        block->pending_reclaim = true;
        block->has_secondary_wait = has_secondary;
        block->secondary_stream_id = secondary_sid;
        block->secondary_fence = secondary_fence;
        stream_to_commit = enqueuePendingLocked(primary_sid, block, primary_fence);
      }
    }

    recordMpsMemFree(ptr, freed_size, alloc_stream_id);

    if (stream_to_commit != kNoStreamId) {
      synchronizeStreamId(stream_to_commit, SyncType::COMMIT);
    }
  }

  void freeBuffer(void* ptr) override {
    if (!ptr) {
      return;
    }

    BufferBlock* block = nullptr;
    uint32_t alloc_stream_id = 0;
    size_t freed_size = 0;
    uint64_t alloc_tid = 0;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      auto it = m_ptr_to_block.find(ptr);
      if (it == m_ptr_to_block.end() || !it->second->in_use) {
        return;
      }
      block = it->second;
      block->in_use = false;
      freed_size = block->size;
      alloc_tid = block->alloc_tid;
      if (!block->is_external_nocopy) {
        m_current_allocated_memory.fetch_sub(
            block->size, std::memory_order_relaxed);
      }
      if (block->heap) {
        block->heap->live_blocks -= 1;
        // Keep slab pinned while we check fences outside m_mutex.
        block->heap->pending_blocks += 1;
      }
      block->pending_reclaim = true;
      alloc_stream_id = block->alloc_stream_id;
    }

    invalidateTlsPtrOnFree(ptr, alloc_tid);
    recordMpsMemFree(ptr, freed_size, alloc_stream_id);

    MPSStream* current_stream = getCurrentMPSStream();
    MPSStream* owner_stream =
        (current_stream && current_stream->streamId() == alloc_stream_id)
            ? current_stream
            : getActiveMPSStreamById(alloc_stream_id);

    uint32_t primary_sid = 0;
    uint64_t primary_fence = 0;
    bool has_primary = false;

    uint32_t secondary_sid = 0;
    uint64_t secondary_fence = 0;
    bool has_secondary = false;

    if (current_stream && current_stream->hasPendingWork()) {
      primary_fence = current_stream->signalFence();
      primary_sid = current_stream->streamId();
      has_primary = true;
    }
    if (owner_stream && owner_stream != current_stream &&
        owner_stream->hasPendingWork()) {
      const uint64_t owner_fence = owner_stream->signalFence();
      if (!has_primary) {
        primary_fence = owner_fence;
        primary_sid = owner_stream->streamId();
        has_primary = true;
      } else {
        secondary_fence = owner_fence;
        secondary_sid = owner_stream->streamId();
        has_secondary = true;
      }
    }

    uint32_t stream_to_commit = kNoStreamId;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      if (!has_primary) {
        block->pending_reclaim = false;
        if (block->heap) {
          block->heap->pending_blocks -= 1;
        }
        returnBlockToPoolLocked(block);
      } else {
        block->has_secondary_wait = has_secondary;
        block->secondary_stream_id = secondary_sid;
        block->secondary_fence = secondary_fence;
        stream_to_commit = enqueuePendingLocked(primary_sid, block, primary_fence);
      }
    }

    if (stream_to_commit != kNoStreamId) {
      synchronizeStreamId(stream_to_commit, SyncType::COMMIT);
    }
  }

  void emptyCache() override {
    std::unique_lock<std::mutex> lock(m_mutex);
    reclaimReadyPendingLocked();

    if (hasPendingBlocksLocked()) {
      std::vector<uint32_t> pending_streams = collectPendingStreamIdsLocked();
      lock.unlock();
      for (uint32_t sid : pending_streams) {
        synchronizeStreamId(sid, SyncType::COMMIT_AND_WAIT);
      }
      lock.lock();
      reclaimReadyPendingLocked();
    }

    releaseUnusedMemoryLocked();
  }

  void freeInactiveBuffers() const override {
    const_cast<MPSAllocatorImpl*>(this)->freeInactiveBuffersImpl();
  }

  ssize_t getUnalignedBufferSize(const void* ptr) const override {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_ptr_to_block.find(ptr);
    return (it == m_ptr_to_block.end() || !it->second->in_use)
        ? -1
        : static_cast<ssize_t>(it->second->requested_size);
  }

  uint64_t getBufferId(const void* ptr) const override {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_ptr_to_block.find(ptr);
    return (it == m_ptr_to_block.end() || !it->second->in_use)
        ? 0
        : it->second->buf_id;
  }

  bool isSharedBuffer(const void* ptr) const override {
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_ptr_to_block.find(ptr);
    if (it == m_ptr_to_block.end() || !it->second->in_use ||
        !it->second->buffer) {
      return false;
    }
    return [it->second->buffer storageMode] == MTLStorageModeShared;
  }

  size_t getTotalAllocatedMemory() const override {
    return m_total_allocated_memory.load(std::memory_order_relaxed);
  }

  size_t getCurrentAllocatedMemory() const override {
    return m_current_allocated_memory.load(std::memory_order_relaxed);
  }

  size_t getDriverAllocatedMemory() const override {
    return m_device ? static_cast<size_t>([m_device currentAllocatedSize]) : 0;
  }

  size_t getRecommendedMaxMemory() const override {
    return m_recommended_max_memory;
  }

  size_t getPeakAllocatedMemory() const override {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_peak_allocated_memory;
  }

  size_t getPeakTotalAllocatedMemory() const override {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_peak_total_allocated_memory;
  }

  void resetPeakMemoryStats() override {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_peak_allocated_memory =
        m_current_allocated_memory.load(std::memory_order_relaxed);
    m_peak_total_allocated_memory =
        m_total_allocated_memory.load(std::memory_order_relaxed);
  }

  double getMemoryFraction() const override {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_memory_fraction;
  }

  void setMemoryFraction(double fraction) override {
    if (!(fraction >= 0.0 && fraction <= 2.0)) {
      TP_THROW(ValueError,
               "MPS memory fraction must be in the [0, 2] range, got ",
               fraction);
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_memory_fraction = fraction;
    if (fraction == 0.0) {
      m_max_total_allowed_size = std::numeric_limits<size_t>::max();
      m_low_watermark_limit.store(
          defaultLowWatermarkLimit(), std::memory_order_relaxed);
    } else {
      m_max_total_allowed_size = static_cast<size_t>(
          fraction * static_cast<double>(m_recommended_max_memory));
      const size_t scaled_low = static_cast<size_t>(
          0.85 * static_cast<double>(m_max_total_allowed_size));
      m_low_watermark_limit.store(
          std::min(defaultLowWatermarkLimit(), scaled_low),
          std::memory_order_relaxed);
    }
  }

  // Lock-free query so MPSStream::synchronize(COMMIT_ADAPTIVE) can safely
  // inspect memory pressure while holding the stream mutex.
  ssize_t getLowWatermarkValue() const override {
    const size_t limit = m_low_watermark_limit.load(std::memory_order_relaxed);
    const size_t live =
        m_current_allocated_memory.load(std::memory_order_relaxed);
    if (live >= limit) {
      return 0;
    }
    return static_cast<ssize_t>((limit - live) / MB(1));
  }

  id<MTLBuffer> mtlBufferForPointer(const void* ptr) const {
    if (!ptr) {
      return nil;
    }
    const uint64_t ep = m_ptr_cache_epoch.load(std::memory_order_acquire);
    TlsPtrCache& cache = tlsPtrCache();
    if (__builtin_expect(cache.epoch != ep, 0)) {
      std::memset(cache.slots, 0, sizeof(cache.slots));
      cache.epoch = ep;
    }
    TlsPtrCacheSlot& slot = cache.slots[ptrCacheHash(ptr)];
    if (__builtin_expect(slot.ptr == ptr, 1)) {
      return (__bridge id<MTLBuffer>)slot.mtl_buf;
    }
    id<MTLBuffer> found = nil;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      auto it = m_ptr_to_block.find(ptr);
      if (it != m_ptr_to_block.end() && it->second->in_use) {
        found = it->second->buffer;
      }
    }
    if (found) {
      const uint64_t ep2 = m_ptr_cache_epoch.load(std::memory_order_acquire);
      if (cache.epoch == ep2) {
        slot.ptr = ptr;
        slot.mtl_buf = (__bridge void*)found;
      }
    }
    return found;
  }

  void* getMTLBuffer(const void* ptr) const override {
    return (void*)(mtlBufferForPointer(ptr));
  }

  DataPtr allocateFromHostNoCopy(void* ptr,
                                 size_t nbytes,
                                 DeleterFnPtr host_deleter,
                                 void* host_ctx) override {
    return allocateFromHostNoCopyImpl(
        ptr, nbytes, nbytes, host_deleter, host_ctx, Device(DeviceType::MPS, 0));
  }

  DataPtr allocatePinnedHost(size_t nbytes) override {
    return allocatePinnedHostWithDevice(nbytes, Device(DeviceType::MPS, 0));
  }

  DataPtr allocatePinnedHostWithDevice(size_t nbytes, const Device& dev) {
    if (nbytes == 0) {
      return DataPtr(nullptr, nullptr, dev);
    }
    const size_t page_size = vm_page_size;
    const size_t aligned = alignUp(nbytes, page_size);
    void* host_ptr = nullptr;
    if (posix_memalign(&host_ptr, page_size, aligned) != 0 || !host_ptr) {
      TP_THROW(RuntimeError,
               "MPSAllocator::allocatePinnedHost failed to allocate ", aligned,
               " page-aligned bytes");
    }
    try {
      return allocateFromHostNoCopyImpl(
          host_ptr, aligned, nbytes, &freePinnedHostMemory, host_ptr, dev);
    } catch (...) {
      std::free(host_ptr);
      throw;
    }
  }

  void* getResidencySet() const override {
    return (void*)m_residency_set;
  }

 private:
  static constexpr size_t kSmallMaxAlloc = MB(1);
  static constexpr size_t kMediumMaxAlloc = MB(32);
  static constexpr size_t kSmallHeapSize = MB(16);
  static constexpr size_t kMediumHeapSize = MB(128);
  static constexpr size_t kSmallMinSplit = 512;
  static constexpr size_t kMediumMinSplit = 512 * 1024;
  static constexpr size_t kLargeMinRound = MB(2);
  static constexpr size_t kLargeMaxExtraWaste = MB(128);
  static constexpr size_t kPendingCommitBytes = MB(256);
  static constexpr size_t kPendingCommitBytesLowMem = MB(32);
  static constexpr size_t kPendingCommitCount = 512;
  static constexpr double kDefaultLowWatermarkRatio = 1.0;
  static constexpr uint32_t kNoStreamId = std::numeric_limits<uint32_t>::max();

  void insertTlsPtrCache(const void* ptr, void* mtl_buf) const noexcept {
    if (!ptr || !mtl_buf) {
      return;
    }
    const uint64_t ep = m_ptr_cache_epoch.load(std::memory_order_acquire);
    TlsPtrCache& cache = tlsPtrCache();
    if (__builtin_expect(cache.epoch != ep, 0)) {
      std::memset(cache.slots, 0, sizeof(cache.slots));
      cache.epoch = ep;
    }
    TlsPtrCacheSlot& slot = cache.slots[ptrCacheHash(ptr)];
    slot.ptr = ptr;
    slot.mtl_buf = mtl_buf;
  }

  void invalidateTlsPtrOnFree(const void* ptr, uint64_t alloc_tid) noexcept {
    if (!ptr) {
      return;
    }
    TlsPtrCache& cache = tlsPtrCache();
    TlsPtrCacheSlot& slot = cache.slots[ptrCacheHash(ptr)];
    if (slot.ptr == ptr) {
      slot.ptr = nullptr;
      slot.mtl_buf = nullptr;
    }
    if (alloc_tid != currentAllocTid()) {
      m_ptr_cache_epoch.fetch_add(1, std::memory_order_release);
    }
  }

  static size_t computeAlignment(id<MTLDevice> device,
                                 MTLResourceOptions opts) {
    if (!device) {
      return 256;
    }
    const size_t align =
        [device heapBufferSizeAndAlignWithLength:1 options:opts].align;
    return std::max<size_t>(align, 256);
  }

  static bool probeLinearHeapAlignFast(id<MTLDevice> device,
                                       size_t alignment,
                                       MTLResourceOptions opts) {
    if (!device) {
      return true;
    }
    constexpr size_t kProbeSizes[] = {1, 257, 4096, 65536, MB(1), MB(32)};
    for (size_t sz : kProbeSizes) {
      const MTLSizeAndAlign sa =
          [device heapBufferSizeAndAlignWithLength:sz options:opts];
      if (sa.align > alignment || sa.size > alignUp(sz, alignment)) {
        return false;
      }
    }
    return true;
  }

  static size_t computeMaxBufferSize(id<MTLDevice> device) {
    return device ? static_cast<size_t>([device maxBufferLength]) : 0;
  }

  static size_t computeRecommendedMaxMemory(id<MTLDevice> device) {
    return device ? static_cast<size_t>([device recommendedMaxWorkingSetSize]) : 0;
  }

  size_t defaultLowWatermarkLimit() const {
    return static_cast<size_t>(
        kDefaultLowWatermarkRatio *
        static_cast<double>(m_recommended_max_memory));
  }

  void initResidencySet() {
    if (!m_device) {
      return;
    }
    if (!MPSDevice::getInstance()->caps().hasResidencySet) {
      return;
    }
    if (@available(macOS 15.0, *)) {
      @autoreleasepool {
        MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = 64;
        desc.label = @"TensorPlay.MPSAllocator";
        NSError* error = nil;
        id<MTLResidencySet> rset =
            [m_device newResidencySetWithDescriptor:desc error:&error];
        [desc release];
        if (rset) {
          [rset commit];
          [rset requestResidency];
          m_residency_set = rset;
          // Register process-wide so all existing and lazily-created streams
          // attach this residency set on both Metal 3 and Metal 4 queues.
          registerResidencySet((void*)m_residency_set);
        }
      }
    }
  }

  void destroyResidencySet() {
    if (!m_residency_set) {
      return;
    }
    unregisterResidencySet((void*)m_residency_set);
    if (@available(macOS 15.0, *)) {
      id<MTLResidencySet> rset = (id<MTLResidencySet>)m_residency_set;
      [rset endResidency];
      [rset release];
    }
    m_residency_set = nil;
  }

  void addResidencyAllocationLocked(id allocation, bool commit_now) {
    if (!m_residency_set || !allocation) {
      return;
    }
    if (@available(macOS 15.0, *)) {
      id<MTLResidencySet> rset = (id<MTLResidencySet>)m_residency_set;
      [rset addAllocation:(id<MTLAllocation>)allocation];
      if (commit_now) {
        [rset commit];
      }
    }
  }

  void removeResidencyAllocationLocked(id allocation, bool commit_now) {
    if (!m_residency_set || !allocation) {
      return;
    }
    if (@available(macOS 15.0, *)) {
      id<MTLResidencySet> rset = (id<MTLResidencySet>)m_residency_set;
      [rset removeAllocation:(id<MTLAllocation>)allocation];
      if (commit_now) {
        [rset commit];
      }
    }
  }

  void commitResidencySetLocked() {
    if (!m_residency_set) {
      return;
    }
    if (@available(macOS 15.0, *)) {
      [(id<MTLResidencySet>)m_residency_set commit];
    }
  }

  DataPtr allocateFromHostNoCopyImpl(void* ptr,
                                     size_t aligned_nbytes,
                                     size_t requested_nbytes,
                                     DeleterFnPtr host_deleter,
                                     void* host_ctx,
                                     const Device& target_device) {
    if (!m_device) {
      TP_THROW(RuntimeError,
               "MPSAllocator::allocateFromHostNoCopy: no Metal device is available");
    }
    if (aligned_nbytes == 0) {
      return DataPtr(nullptr, host_ctx, host_deleter, target_device);
    }
    if (!ptr) {
      TP_THROW(ValueError,
               "MPSAllocator::allocateFromHostNoCopy: ptr must not be null");
    }
    const size_t page_size = vm_page_size;
    if (reinterpret_cast<uintptr_t>(ptr) % page_size != 0) {
      TP_THROW(ValueError,
               "MPSAllocator::allocateFromHostNoCopy: host pointer must be "
               "aligned to VM page size (",
               page_size, " bytes)");
    }
    if (aligned_nbytes % page_size != 0) {
      TP_THROW(ValueError,
               "MPSAllocator::allocateFromHostNoCopy: nbytes (", aligned_nbytes,
               ") must be a multiple of VM page size (", page_size, " bytes)");
    }
    if (aligned_nbytes > m_max_buffer_size) {
      TP_THROW(RuntimeError,
               "MPSAllocator::allocateFromHostNoCopy: nbytes (", aligned_nbytes,
               ") exceeds device maxBufferLength (", m_max_buffer_size, ")");
    }

    const uint32_t current_sid = getCurrentStreamId();
    const uint64_t tid = currentAllocTid();

    BufferBlock* block = nullptr;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      auto it = m_ptr_to_block.find(ptr);
      if (it != m_ptr_to_block.end() && it->second->in_use) {
        TP_THROW(ValueError,
                 "MPSAllocator::allocateFromHostNoCopy: host pointer is "
                 "already wrapped by a live MPS buffer");
      }

      void (^deallocator)(void*, NSUInteger) = nil;
      if (host_deleter) {
        DeleterFnPtr fn = host_deleter;
        void* ctx = host_ctx;
        deallocator = ^(void* /*pointer*/, NSUInteger /*length*/) {
          fn(ctx);
        };
      }

      id<MTLBuffer> buffer =
          [m_device newBufferWithBytesNoCopy:ptr
                                      length:aligned_nbytes
                                     options:m_resource_options
                                 deallocator:deallocator];
      if (!buffer) {
        TP_THROW(RuntimeError,
                 "MPSAllocator::allocateFromHostNoCopy failed to wrap ",
                 aligned_nbytes, " bytes");
      }

      block = new BufferBlock(
          aligned_nbytes, requested_nbytes, 0, nullptr, PoolKind::EXTERNAL);
      block->buffer = buffer;
      block->cpu_ptr = ptr;
      block->in_use = true;
      block->is_external_nocopy = true;
      block->alloc_stream_id = current_sid;
      block->alloc_tid = tid;

      addResidencyAllocationLocked(buffer, /*commit_now=*/true);
      m_ptr_to_block[ptr] = block;
      block->in_ptr_map = true;
    }

    insertTlsPtrCache(ptr, (__bridge void*)block->buffer);
    recordMpsMemAlloc(ptr, aligned_nbytes, current_sid);

    return DataPtr(block->cpu_ptr, block, &releaseMPSBlock, target_device);
  }

  void freeInactiveBuffersImpl() {
    std::lock_guard<std::mutex> lock(m_mutex);
    reclaimReadyPendingLocked();
    releaseUnusedMemoryLocked();
  }

  HeapPool& heapPoolFor(PoolKind kind) {
    return kind == PoolKind::SMALL ? m_small_pool : m_medium_pool;
  }

  // Maps a requested byte size to its segregated pool, required placement
  // offset alignment, and size-class aligned allocation size.
  size_t alignSize(size_t nbytes, PoolKind& out_kind, size_t& out_align) const {
    if (nbytes <= kMediumMaxAlloc) {
      size_t min_align = m_alignment;
      size_t base = 0;
      if (m_linear_heap_align_fast) {
        base = alignUp(nbytes, min_align);
      } else {
        const MTLSizeAndAlign sa =
            [m_device heapBufferSizeAndAlignWithLength:nbytes
                                               options:m_resource_options];
        min_align = std::max<size_t>(m_alignment, static_cast<size_t>(sa.align));
        base = alignUp(static_cast<size_t>(sa.size), min_align);
      }
      out_align = min_align;

      if (base <= kSmallMaxAlloc) {
        out_kind = PoolKind::SMALL;
        size_t quantum = std::max<size_t>(min_align, 512);
        if (base > 4096 && base <= 65536) {
          quantum = std::max<size_t>(quantum, 4096);
        } else if (base > 65536) {
          quantum = std::max<size_t>(quantum, 16384);
        }
        size_t aligned = alignUp(base, quantum);
        if (aligned > kSmallMaxAlloc) {
          aligned = kSmallMaxAlloc;
        }
        return aligned;
      }

      if (base <= kMediumMaxAlloc) {
        out_kind = PoolKind::MEDIUM;
        // 16 buckets per power-of-two magnitude (<= 6.25% internal rounding).
        const size_t msb = size_t(1) << (63 - __builtin_clzll(base));
        const size_t quantum =
            std::max<size_t>(std::max<size_t>(min_align, 256 * 1024), msb >> 4);
        size_t aligned = alignUp(base, quantum);
        if (aligned > kMediumMaxAlloc) {
          aligned = kMediumMaxAlloc;
        }
        return aligned;
      }
    }

    out_kind = PoolKind::LARGE;
    const size_t page_align = std::max<size_t>(m_alignment, vm_page_size);
    out_align = page_align;
    const size_t base = alignUp(nbytes, page_align);
    // 32 buckets per power-of-two magnitude (<= 3.125% internal rounding).
    const size_t msb = size_t(1) << (63 - __builtin_clzll(base));
    const size_t quantum = std::max<size_t>(kLargeMinRound, msb >> 5);
    size_t aligned = alignUp(base, quantum);
    if (aligned > m_max_buffer_size) {
      aligned = base <= m_max_buffer_size ? base : nbytes;
    }
    return aligned;
  }

  void insertAvailableLocked(HeapPool& pool, BufferBlock* block) {
    block->is_available = true;
    pool.available_bytes += block->size;
    if (block->buffer != nil) {
      const int16_t bkt = fastBucketFor(pool.kind, block->size);
      if (bkt >= 0) {
        BufferBlock* head = m_fast_bins[bkt];
        block->fast_prev = nullptr;
        block->fast_next = head;
        if (head) {
          head->fast_prev = block;
        }
        m_fast_bins[bkt] = block;
        block->fast_bucket = bkt;
        return;
      }
    }
    block->fast_bucket = -1;
    pool.available_blocks.insert(block);
  }

  void eraseAvailableLocked(HeapPool& pool, BufferBlock* block) {
    if (!block->is_available) {
      return;
    }
    if (block->fast_bucket >= 0) {
      const int16_t bkt = block->fast_bucket;
      if (block->fast_prev) {
        block->fast_prev->fast_next = block->fast_next;
      } else {
        m_fast_bins[bkt] = block->fast_next;
      }
      if (block->fast_next) {
        block->fast_next->fast_prev = block->fast_prev;
      }
      block->fast_prev = nullptr;
      block->fast_next = nullptr;
      block->fast_bucket = -1;
    } else {
      pool.available_blocks.erase(block);
    }
    pool.available_bytes -= block->size;
    block->is_available = false;
  }

  BufferBlock* popFastBinLocked(HeapPool& pool,
                                int16_t bkt,
                                size_t aligned_size,
                                size_t requested_size,
                                size_t req_align) {
    for (BufferBlock* b = m_fast_bins[bkt]; b != nullptr; b = b->fast_next) {
      if (b->size == aligned_size && b->buffer != nil &&
          (b->offset % req_align) == 0) {
        eraseAvailableLocked(pool, b);
        HeapSlab* slab = b->heap;
        slab->free_bytes -= b->size;
        slab->max_free_run = std::min(slab->max_free_run, slab->free_bytes);
        b->requested_size = requested_size;
        return b;
      }
    }
    return nullptr;
  }

  void releaseBlockBufferLocked(BufferBlock* block) {
    if (block->in_ptr_map) {
      if (block->cpu_ptr) {
        auto it = m_ptr_to_block.find(block->cpu_ptr);
        if (it != m_ptr_to_block.end() && it->second == block) {
          m_ptr_to_block.erase(it);
        }
      }
      block->in_ptr_map = false;
    }
    if (block->buffer) {
      m_ptr_cache_epoch.fetch_add(1, std::memory_order_release);
      [block->buffer release];
      block->buffer = nil;
      block->cpu_ptr = nullptr;
    }
  }

  BufferBlock* splitAndTakeHeapBlockLocked(HeapPool& pool,
                                           BufferBlock* block,
                                           size_t aligned_offset,
                                           size_t alloc_size,
                                           size_t requested_size) {
    HeapSlab* slab = block->heap;
    const size_t original_size = block->size;
    const size_t prefix_size = aligned_offset - block->offset;
    const size_t suffix_size = original_size - prefix_size - alloc_size;
    const bool need_prefix_split = (prefix_size > 0);
    const bool need_suffix_split = (suffix_size >= pool.min_split);
    const size_t placed_size =
        need_suffix_split ? alloc_size : (original_size - prefix_size);

    // Fast path: exact/within-min_split reuse of an already-placed buffer at
    // an aligned offset (zero Metal calls).
    if (!need_prefix_split && !need_suffix_split && block->buffer != nil) {
      eraseAvailableLocked(pool, block);
      slab->free_bytes -= original_size;
      block->requested_size = requested_size;
      slab->max_free_run = std::min(slab->max_free_run, slab->free_bytes);
      return block;
    }

    // Place the new MTLBuffer BEFORE mutating the slab partition so a nil
    // return from Metal leaves the slab block list completely untouched.
    id<MTLBuffer> placed_buf =
        [slab->heap newBufferWithLength:placed_size
                                options:m_resource_options
                                 offset:aligned_offset];
    if (!placed_buf) {
      return nullptr;
    }

    eraseAvailableLocked(pool, block);
    slab->free_bytes -= original_size;
    releaseBlockBufferLocked(block);

    BufferBlock* target = block;
    if (need_prefix_split) {
      // Keep `block` as the free leading prefix [block->offset, aligned_offset).
      block->size = prefix_size;
      insertAvailableLocked(pool, block);
      slab->free_bytes += prefix_size;

      auto* taken = new BufferBlock(
          placed_size, requested_size, aligned_offset, slab, pool.kind);
      taken->prev = block;
      taken->next = block->next;
      if (block->next) {
        block->next->prev = taken;
      }
      block->next = taken;
      target = taken;
    } else {
      target->size = placed_size;
    }

    if (need_suffix_split) {
      auto* suffix = new BufferBlock(
          suffix_size, 0, aligned_offset + alloc_size, slab, pool.kind);
      suffix->prev = target;
      suffix->next = target->next;
      if (target->next) {
        target->next->prev = suffix;
      }
      target->next = suffix;

      insertAvailableLocked(pool, suffix);
      slab->free_bytes += suffix_size;
    }

    target->buffer = placed_buf;
    target->cpu_ptr = [placed_buf contents];
    target->requested_size = requested_size;
    slab->max_free_run = std::min(slab->max_free_run, slab->free_bytes);
    return target;
  }

  // Merges a contiguous run [first .. last] of available blocks in a HeapSlab
  // into `first`, destroying any cached MTLBuffers over the absorbed slices.
  BufferBlock* mergeHeapRunLocked(HeapPool& pool,
                                  BufferBlock* first,
                                  BufferBlock* last) {
    if (first == last) {
      return first;
    }
    BufferBlock* after = last->next;
    eraseAvailableLocked(pool, first);
    releaseBlockBufferLocked(first);

    size_t merged_size = first->size;
    for (BufferBlock* cur = first->next; cur != after;) {
      BufferBlock* nxt = cur->next;
      eraseAvailableLocked(pool, cur);
      releaseBlockBufferLocked(cur);
      merged_size += cur->size;
      delete cur;
      cur = nxt;
    }

    first->size = merged_size;
    first->next = after;
    if (after) {
      after->prev = first;
    }
    insertAvailableLocked(pool, first);
    return first;
  }

  BufferBlock* findOrCoalesceHeapBlockLocked(HeapPool& pool,
                                             size_t alloc_size,
                                             size_t requested_size,
                                             size_t req_align) {
    // 1. Best-fit lookup among single available blocks that satisfy the
    // placement alignment contract (block->offset + block->size >=
    // alignUp(block->offset, req_align) + alloc_size).
    BufferBlock key(alloc_size);
    for (auto it = pool.available_blocks.lower_bound(&key);
         it != pool.available_blocks.end();
         ++it) {
      BufferBlock* candidate = *it;
      const size_t aligned_offset = alignUp(candidate->offset, req_align);
      const size_t prefix = aligned_offset - candidate->offset;
      if (candidate->size < prefix + alloc_size) {
        continue;
      }
      BufferBlock* taken = splitAndTakeHeapBlockLocked(
          pool, candidate, aligned_offset, alloc_size, requested_size);
      if (taken) {
        return taken;
      }
    }

    // 2. Coalesce adjacent available blocks within any slab whose upper-bound
    // max_free_run can satisfy `alloc_size`. Every available block has already
    // passed its GPU timeline fence, so merging is unconditionally safe.
    if (pool.available_bytes < alloc_size) {
      return nullptr;
    }
    for (HeapSlab* slab : pool.heaps) {
      if (slab->max_free_run < alloc_size) {
        continue;
      }
      size_t largest_run = 0;
      size_t cur_run = 0;
      BufferBlock* run_first = nullptr;
      for (BufferBlock* b = slab->first_block; b != nullptr; b = b->next) {
        if (!b->is_available) {
          cur_run = 0;
          run_first = nullptr;
          continue;
        }
        if (!run_first) {
          run_first = b;
        }
        cur_run += b->size;
        largest_run = std::max(largest_run, cur_run);
        const size_t aligned_offset = alignUp(run_first->offset, req_align);
        const size_t prefix = aligned_offset - run_first->offset;
        if (cur_run >= prefix + alloc_size) {
          BufferBlock* merged = mergeHeapRunLocked(pool, run_first, b);
          return splitAndTakeHeapBlockLocked(
              pool, merged, aligned_offset, alloc_size, requested_size);
        }
      }
      slab->max_free_run = largest_run;
    }
    return nullptr;
  }

  BufferBlock* findReusableLargeBlockLocked(size_t alloc_size) {
    BufferBlock key(alloc_size);
    auto it = m_large_pool.available_blocks.lower_bound(&key);
    if (it == m_large_pool.available_blocks.end()) {
      return nullptr;
    }
    BufferBlock* block = *it;
    // Bounded best-fit: never reuse a standalone large buffer that would lock
    // more than min(2x requested, requested + 128 MiB).
    const size_t max_reusable =
        std::min(alloc_size * 2, alloc_size + kLargeMaxExtraWaste);
    if (block->size > max_reusable) {
      return nullptr;
    }
    m_large_pool.available_blocks.erase(it);
    m_large_pool.available_bytes -= block->size;
    block->is_available = false;
    return block;
  }

  BufferBlock* findOrCoalesceBlockLocked(PoolKind kind,
                                         size_t alloc_size,
                                         size_t requested_size,
                                         size_t req_align) {
    if (kind == PoolKind::LARGE) {
      return findReusableLargeBlockLocked(alloc_size);
    }
    return findOrCoalesceHeapBlockLocked(
        heapPoolFor(kind), alloc_size, requested_size, req_align);
  }

  size_t chooseHeapSlabSizeLocked(const HeapPool& pool,
                                  size_t alloc_size,
                                  size_t req_align) const {
    const size_t total_reserved =
        m_total_allocated_memory.load(std::memory_order_relaxed);
    const size_t page_align =
        std::max<size_t>(std::max<size_t>(m_alignment, req_align), vm_page_size);
    const size_t min_slab = alignUp(alloc_size, page_align);
    if (total_reserved + min_slab > m_max_total_allowed_size) {
      return 0;
    }
    const size_t remaining = m_max_total_allowed_size - total_reserved;
    size_t target = std::max(pool.default_slab_size, min_slab);
    if (getLowWatermarkValue() <= 0) {
      // Under memory pressure, use tighter slabs to limit headroom overshoot.
      target = std::min(target, std::max(min_slab, pool.default_slab_size / 4));
    }
    if (target > remaining) {
      const size_t clamped = alignDown(remaining, page_align);
      target = clamped >= alloc_size ? clamped : 0;
    }
    return target;
  }

  BufferBlock* tryGrowPoolLocked(PoolKind kind,
                                 size_t alloc_size,
                                 size_t requested_size,
                                 size_t req_align) {
    const size_t total_reserved =
        m_total_allocated_memory.load(std::memory_order_relaxed);

    if (kind == PoolKind::LARGE) {
      if (total_reserved + alloc_size > m_max_total_allowed_size) {
        return nullptr;
      }
      id<MTLBuffer> buffer =
          [m_device newBufferWithLength:alloc_size
                                options:m_resource_options];
      if (!buffer) {
        return nullptr;
      }
      const size_t actual_size = static_cast<size_t>([buffer length]);
      auto* block = new BufferBlock(
          actual_size, requested_size, 0, nullptr, PoolKind::LARGE);
      block->buffer = buffer;
      block->cpu_ptr = [buffer contents];
      addResidencyAllocationLocked(buffer, /*commit_now=*/true);
      m_total_allocated_memory.fetch_add(actual_size, std::memory_order_relaxed);
      return block;
    }

    HeapPool& pool = heapPoolFor(kind);
    const size_t slab_size =
        chooseHeapSlabSizeLocked(pool, alloc_size, req_align);
    if (slab_size == 0) {
      return nullptr;
    }

    id<MTLHeap> mtl_heap = nil;
    @autoreleasepool {
      MTLHeapDescriptor* desc = [MTLHeapDescriptor new];
      desc.size = slab_size;
      desc.storageMode = MTLStorageModeShared;
      desc.cpuCacheMode = MTLCPUCacheModeDefaultCache;
      desc.hazardTrackingMode = m_use_untracked
          ? MTLHazardTrackingModeUntracked
          : MTLHazardTrackingModeTracked;
      desc.type = MTLHeapTypePlacement;
      mtl_heap = [m_device newHeapWithDescriptor:desc];
      [desc release];
    }
    if (!mtl_heap) {
      return nullptr;
    }

    [mtl_heap setPurgeableState:MTLPurgeableStateNonVolatile];
    const size_t actual_heap_size = static_cast<size_t>([mtl_heap size]);
    const size_t usable_size =
        alignDown(actual_heap_size, std::max<size_t>(m_alignment, req_align));
    if (usable_size < alloc_size) {
      [mtl_heap setPurgeableState:MTLPurgeableStateEmpty];
      [mtl_heap release];
      return nullptr;
    }

    addResidencyAllocationLocked(mtl_heap, /*commit_now=*/true);
    auto* slab = new HeapSlab(mtl_heap, kind, actual_heap_size);
    slab->free_bytes = usable_size;
    slab->max_free_run = usable_size;
    pool.heaps.insert(slab);
    m_total_allocated_memory.fetch_add(
        actual_heap_size, std::memory_order_relaxed);

    auto* initial = new BufferBlock(usable_size, 0, 0, slab, kind);
    slab->first_block = initial;
    insertAvailableLocked(pool, initial);

    return splitAndTakeHeapBlockLocked(
        pool, initial, /*aligned_offset=*/0, alloc_size, requested_size);
  }

  void returnBlockToPoolLocked(BufferBlock* block) {
    if (block->is_external_nocopy) {
      removeResidencyAllocationLocked(block->buffer, /*commit_now=*/true);
      releaseBlockBufferLocked(block);
      delete block;
      return;
    }

    if (block->pool_kind == PoolKind::LARGE) {
      block->is_available = true;
      m_large_pool.available_blocks.insert(block);
      m_large_pool.available_bytes += block->size;
      return;
    }

    HeapPool& pool = heapPoolFor(block->pool_kind);
    HeapSlab* slab = block->heap;
    insertAvailableLocked(pool, block);
    slab->free_bytes += block->size;
    // Adjacent blocks may now be free; free_bytes is a safe upper bound on the
    // largest coalescable run until the next coalescing scan refines it.
    slab->max_free_run = slab->free_bytes;
  }

  static constexpr uint32_t kFastStreamSlots = 33;

  StreamPendingQueue& pendingQueueForLocked(uint32_t stream_id) {
    if (__builtin_expect(stream_id < kFastStreamSlots, 1)) {
      m_active_fast_streams_mask |= (uint64_t(1) << stream_id);
      return m_fast_pending[stream_id];
    }
    return m_pending_by_stream[stream_id];
  }

  uint32_t enqueuePendingLocked(uint32_t stream_id,
                                BufferBlock* block,
                                uint64_t fence_value) {
    StreamPendingQueue& q = pendingQueueForLocked(stream_id);
    // Preserve non-decreasing fence order even if two threads race between
    // signalFence() and acquiring m_mutex.
    uint64_t effective_fence = fence_value;
    if (!q.entries.empty() && effective_fence < q.entries.back().fence_value) {
      effective_fence = q.entries.back().fence_value;
    }
    q.entries.push_back(PendingEntry{block, effective_fence});
    q.pending_bytes += block->size;
    q.since_last_commit_count += 1;
    q.since_last_commit_bytes += block->size;
    m_total_pending_bytes += block->size;

    const size_t commit_bytes =
        (getLowWatermarkValue() <= 64) ? kPendingCommitBytesLowMem
                                       : kPendingCommitBytes;
    if (q.since_last_commit_bytes >= commit_bytes ||
        q.since_last_commit_count >= kPendingCommitCount) {
      q.since_last_commit_count = 0;
      q.since_last_commit_bytes = 0;
      return stream_id;
    }
    return kNoStreamId;
  }

  void enqueuePendingSecondaryLocked(uint32_t stream_id,
                                     BufferBlock* block,
                                     uint64_t fence_value) {
    StreamPendingQueue& q = pendingQueueForLocked(stream_id);
    uint64_t effective_fence = fence_value;
    if (!q.entries.empty() && effective_fence < q.entries.back().fence_value) {
      effective_fence = q.entries.back().fence_value;
    }
    q.entries.push_back(PendingEntry{block, effective_fence});
    q.pending_bytes += block->size;
    m_total_pending_bytes += block->size;
  }

  bool hasPendingBlocksLocked() const {
    return m_total_pending_bytes > 0;
  }

  std::vector<uint32_t> collectPendingStreamIdsLocked() const {
    std::set<uint32_t> unique_sids;
    auto collect_from = [&](uint32_t sid, const StreamPendingQueue& q) {
      bool any = false;
      for (const auto& entry : q.entries) {
        if (!entry.block) {
          continue;
        }
        any = true;
        if (entry.block->has_secondary_wait) {
          unique_sids.insert(entry.block->secondary_stream_id);
        }
      }
      if (any) {
        unique_sids.insert(sid);
      }
    };
    uint64_t mask = m_active_fast_streams_mask;
    while (mask != 0) {
      const uint32_t sid = static_cast<uint32_t>(__builtin_ctzll(mask));
      mask &= (mask - 1);
      collect_from(sid, m_fast_pending[sid]);
    }
    for (const auto& kv : m_pending_by_stream) {
      collect_from(kv.first, kv.second);
    }
    return std::vector<uint32_t>(unique_sids.begin(), unique_sids.end());
  }

  // Drains all pending blocks whose stream timeline fence has already signaled.
  // Uses lock-free CPU completion/commit watermarks first so synced or still-
  // open command buffers avoid ObjC [MTLSharedEvent signaledValue] calls.
  void reclaimReadyPendingLocked() {
    if (m_total_pending_bytes == 0) {
      return;
    }
    std::vector<std::pair<uint32_t, PendingEntry>> secondary_moves;
    auto drain_queue = [&](uint32_t sid, StreamPendingQueue& q) {
      while (!q.entries.empty() && q.entries.front().block == nullptr) {
        q.entries.pop_front();
      }
      if (q.entries.empty()) {
        if (sid < kFastStreamSlots) {
          m_active_fast_streams_mask &= ~(uint64_t(1) << sid);
        }
        return;
      }
      MPSStream* stream = getActiveMPSStreamById(sid);
      uint64_t completed = std::numeric_limits<uint64_t>::max();
      if (stream) {
        completed = stream->completedFenceHint();
        if (q.entries.front().fence_value > completed) {
          if (q.entries.front().fence_value > stream->committedFenceValue()) {
            return;
          }
          completed = stream->completedFenceValue();
        }
      }
      while (!q.entries.empty()) {
        BufferBlock* block = q.entries.front().block;
        if (!block) {
          q.entries.pop_front();
          continue;
        }
        if (q.entries.front().fence_value > completed) {
          break;
        }
        q.entries.pop_front();
        q.pending_bytes -= block->size;
        m_total_pending_bytes -= block->size;
        if (q.since_last_commit_bytes > q.pending_bytes) {
          q.since_last_commit_bytes = q.pending_bytes;
        }
        if (q.since_last_commit_count > q.entries.size()) {
          q.since_last_commit_count = q.entries.size();
        }

        if (block->has_secondary_wait) {
          const uint32_t sec_sid = block->secondary_stream_id;
          const uint64_t sec_fence = block->secondary_fence;
          block->has_secondary_wait = false;
          block->secondary_stream_id = 0;
          block->secondary_fence = 0;
          MPSStream* sec_stream = getActiveMPSStreamById(sec_sid);
          uint64_t sec_completed = std::numeric_limits<uint64_t>::max();
          if (sec_stream) {
            sec_completed = sec_stream->completedFenceHint();
            if (sec_fence > sec_completed) {
              sec_completed = sec_stream->completedFenceValue();
            }
          }
          if (sec_fence > sec_completed) {
            secondary_moves.push_back({sec_sid, PendingEntry{block, sec_fence}});
            continue;
          }
        }

        block->pending_reclaim = false;
        if (block->heap) {
          block->heap->pending_blocks -= 1;
        }
        returnBlockToPoolLocked(block);
      }
      if (q.entries.empty() && sid < kFastStreamSlots) {
        m_active_fast_streams_mask &= ~(uint64_t(1) << sid);
      }
    };
    do {
      secondary_moves.clear();
      uint64_t mask = m_active_fast_streams_mask;
      while (mask != 0) {
        const uint32_t sid = static_cast<uint32_t>(__builtin_ctzll(mask));
        mask &= (mask - 1);
        drain_queue(sid, m_fast_pending[sid]);
      }
      if (__builtin_expect(!m_pending_by_stream.empty(), 0)) {
        for (auto& kv : m_pending_by_stream) {
          drain_queue(kv.first, kv.second);
        }
      }
      for (const auto& move : secondary_moves) {
        enqueuePendingSecondaryLocked(
            move.first, move.second.block, move.second.fence_value);
      }
    } while (!secondary_moves.empty());
  }

  // Releases every empty heap slab in `pool` back to Metal.
  size_t releaseEmptyHeapsLocked(HeapPool& pool, bool& residency_dirty) {
    std::vector<HeapSlab*> empty_slabs;
    for (HeapSlab* slab : pool.heaps) {
      if (slab->live_blocks == 0 && slab->pending_blocks == 0) {
        empty_slabs.push_back(slab);
      }
    }
    size_t freed_bytes = 0;
    for (HeapSlab* slab : empty_slabs) {
      for (BufferBlock* b = slab->first_block; b != nullptr;) {
        BufferBlock* nxt = b->next;
        eraseAvailableLocked(pool, b);
        releaseBlockBufferLocked(b);
        delete b;
        b = nxt;
      }
      slab->first_block = nullptr;
      slab->free_bytes = 0;
      slab->max_free_run = 0;
      pool.heaps.erase(slab);

      removeResidencyAllocationLocked(slab->heap, /*commit_now=*/false);
      residency_dirty = true;
      [slab->heap setPurgeableState:MTLPurgeableStateEmpty];
      [slab->heap release];
      slab->heap = nil;

      freed_bytes += slab->total_size;
      m_total_allocated_memory.fetch_sub(
          slab->total_size, std::memory_order_relaxed);
      delete slab;
    }
    return freed_bytes;
  }

  // Releases all cached large standalone buffers and all empty small/medium
  // heaps back to Metal, committing residency set removals in one batch.
  size_t releaseUnusedMemoryLocked() {
    bool residency_dirty = false;
    size_t freed_bytes = 0;

    for (BufferBlock* block : m_large_pool.available_blocks) {
      block->is_available = false;
      removeResidencyAllocationLocked(block->buffer, /*commit_now=*/false);
      residency_dirty = true;
      releaseBlockBufferLocked(block);
      freed_bytes += block->size;
      m_total_allocated_memory.fetch_sub(
          block->size, std::memory_order_relaxed);
      delete block;
    }
    m_large_pool.available_blocks.clear();
    m_large_pool.available_bytes = 0;

    freed_bytes += releaseEmptyHeapsLocked(m_small_pool, residency_dirty);
    freed_bytes += releaseEmptyHeapsLocked(m_medium_pool, residency_dirty);

    if (residency_dirty) {
      commitResidencySetLocked();
    }
    return freed_bytes;
  }

  MTLDevice_t m_device = nil;
  const bool m_use_untracked;
  const MTLResourceOptions m_resource_options;
  const size_t m_alignment;
  const bool m_linear_heap_align_fast;
  const size_t m_max_buffer_size;
  const size_t m_recommended_max_memory;

  // Retained id<MTLResidencySet> stored as id so availability checks remain
  // cleanly scoped inside macOS 15+ guards.
  id m_residency_set = nil;

  mutable std::atomic<uint64_t> m_ptr_cache_epoch{1};
  std::atomic<size_t> m_low_watermark_limit{0};
  std::atomic<size_t> m_total_allocated_memory{0};
  std::atomic<size_t> m_current_allocated_memory{0};

  mutable std::mutex m_mutex;
  size_t m_peak_allocated_memory = 0;
  size_t m_peak_total_allocated_memory = 0;
  double m_memory_fraction = 0.0;
  size_t m_max_total_allowed_size = std::numeric_limits<size_t>::max();
  size_t m_total_pending_bytes = 0;

  BufferBlock* m_fast_bins[kNumFastBuckets] = {};
  HeapPool m_small_pool;
  HeapPool m_medium_pool;
  LargePool m_large_pool;
  uint64_t m_active_fast_streams_mask = 0;
  StreamPendingQueue m_fast_pending[kFastStreamSlots];
  std::unordered_map<uint32_t, StreamPendingQueue> m_pending_by_stream;
  std::unordered_map<const void*, BufferBlock*> m_ptr_to_block;
};

void releaseMPSBlock(void* ctx) noexcept {
  if (!ctx) {
    return;
  }
  auto* block = static_cast<BufferBlock*>(ctx);
  MPSAllocatorImpl::instance()->freeBlockDirect(block);
}

class MPSPinnedHostAllocator final : public Allocator {
 public:
  static MPSPinnedHostAllocator* instance() {
    static auto* inst = new MPSPinnedHostAllocator();
    return inst;
  }

  DataPtr allocate(size_t nbytes) const override {
    return allocate(nbytes, Device(DeviceType::CPU));
  }

  DataPtr allocate(size_t nbytes, const Device& requested_device) const override {
    if (!requested_device.is_cpu()) {
      TP_THROW(ValueError,
               "MPSPinnedHostAllocator only allocates CPU-visible pinned memory");
    }
    return MPSAllocatorImpl::instance()->allocatePinnedHostWithDevice(
        nbytes, Device(DeviceType::CPU));
  }
};

} // namespace

IMPSAllocator* getIMPSAllocator() {
  return MPSAllocatorImpl::instance();
}

void* getMTLBufferFromPointer(const void* ptr) {
  return getIMPSAllocator()->getMTLBuffer(ptr);
}

} // namespace mps

Allocator* getMPSAllocator() {
  return mps::getIMPSAllocator();
}

#if defined(USE_MPS) && !defined(USE_CUDA)
Allocator* getPinnedMemoryAllocator() {
  return mps::MPSPinnedHostAllocator::instance();
}
#endif

} // namespace tensorplay
