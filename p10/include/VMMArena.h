#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "Device.h"
#include "Macros.h"

namespace tensorplay {

class Storage;

namespace cuda {

// One named virtual-address region inside a VMM arena.  ``base`` stays fixed
// for the lifetime of the arena even while physical pages are unmapped and
// mapped again.
struct VMMRegionInfo {
    std::string name;
    int device = -1;
    uint64_t base = 0;
    uint64_t size = 0;          // virtual bytes reserved for the region
    uint64_t chunk_size = 0;    // physical mapping granularity
    uint64_t mapped_bytes = 0;  // currently backed by physical memory
    uint64_t total_chunks = 0;
    uint64_t mapped_chunks = 0;
};

// Donor/consumer identity for cross-pool physical chunk recycling telemetry.
enum class VMMChunkDonor : uint8_t {
    Arena = 1,
    Allocator = 2,
};

// Live telemetry for the per-device unified VMM physical chunk pool shared
// between VMMArena (KV/weights) and CUDAAllocator expandable segments.
struct VMMPoolStats {
    int device = -1;
    uint64_t cached_chunks = 0;
    uint64_t cached_bytes = 0;
    uint64_t limit_bytes = 0;
    uint64_t pool_hits = 0;
    uint64_t pool_misses = 0;
    uint64_t chunks_recycled = 0;
    uint64_t chunks_released = 0;
    uint64_t cross_pool_stitches = 0;
    uint64_t oom_reclaims = 0;
};

// Configure or query the per-device unified VMM physical chunk pool budget.
// When limit_bytes > 0 (or when unmap_region(..., recycle=true) is called),
// unmapped physical VMM chunks are retained as live handles for microsecond
// zero-copy re-mapping across VMMArena and CUDAAllocator expandable segments.
P10_API void vmm_set_physical_pool_limit(int device, uint64_t limit_bytes);
P10_API uint64_t vmm_get_physical_pool_limit(int device);
// Release cached physical chunks back to the GPU driver until cached_bytes <=
// target_bytes (target_bytes == 0 drains the pool completely).  Returns bytes
// released.
P10_API uint64_t vmm_trim_physical_pool(int device, uint64_t target_bytes = 0);
P10_API VMMPoolStats vmm_physical_pool_stats(int device);
P10_API void vmm_reset_physical_pool_stats(int device);

// Internal cross-pool hooks used by both VMMArena and CUDAAllocator.
P10_API bool vmm_pool_acquire_chunk(int device, uint64_t chunk_size,
                                    VMMChunkDonor requester,
                                    uint64_t* out_handle);
P10_API bool vmm_pool_recycle_chunk(int device, uint64_t chunk_size,
                                    uint64_t handle, VMMChunkDonor donor,
                                    bool force_recycle = false);
P10_API void vmm_pool_record_oom_reclaim(int device);
P10_API void vmm_register_allocator_reclaim_hook(void (*hook)(int device));

// A CUDA virtual-memory-backed arena with named, fixed-address regions.
//
// The arena reserves one contiguous virtual address range and hands out
// non-overlapping named regions inside it.  Physical memory is allocated per
// chunk on map_region() (preferring recycled handles from the unified
// physical chunk pool) and returned either to the unified pool or to the
// driver on unmap_region(), while virtual addresses (and tensors / CUDA
// graphs pointing at them) remain stable.  Storage views returned by storage()
// keep the arena backing alive until they are destroyed.
class P10_API VMMArena {
public:
    // reserve_bytes == 0 asks for the device's total global memory.
    VMMArena(int device, uint64_t reserve_bytes);
    ~VMMArena();

    VMMArena(const VMMArena&) = delete;
    VMMArena& operator=(const VMMArena&) = delete;

    int device() const;
    uint64_t base() const;
    uint64_t reserved_bytes() const;
    uint64_t used_bytes() const;
    uint64_t chunk_size() const;

    // Carve a fixed-address region out of the arena.  Sizes and offsets are
    // rounded up to chunk_size().  Region names are unique.
    VMMRegionInfo add_region(const std::string& name, uint64_t bytes,
                             uint64_t alignment = 0);
    VMMRegionInfo region(const std::string& name) const;
    std::vector<VMMRegionInfo> regions() const;

    // Allocate physical backing for [offset, offset + bytes).  bytes == 0 maps
    // the whole region.  Mapping is idempotent for chunks already mapped.
    VMMRegionInfo map_region(const std::string& name, uint64_t offset = 0,
                             uint64_t bytes = 0);
    // Release physical backing for [offset, offset + bytes), leaving the
    // virtual address range reserved.  When recycle == true (or when the
    // per-device VMM physical chunk pool has budget), live physical chunk
    // handles are recycled into the unified pool for microsecond cross-pool
    // stitching instead of invoking cuMemRelease.
    VMMRegionInfo unmap_region(const std::string& name, uint64_t offset = 0,
                               uint64_t bytes = 0, bool recycle = false);
    bool is_mapped(const std::string& name, uint64_t offset = 0,
                   uint64_t bytes = 0) const;
    void unmap_all(bool recycle = false);

    // Build a non-owning tensor storage view over bytes of ``name``.
    // The returned storage keeps the arena alive; callers must not access it
    // after the covering chunks have been unmapped.  The Python layer checks
    // residency when a view requires mapped bytes and skips that check for
    // paged pools whose block table addresses only resident pages.
    Storage storage(const std::string& name, uint64_t offset, uint64_t nbytes) const;

    // Byte copies intended for staging/offload tests and checkpointing.
    void copy_from_host(const std::string& name, uint64_t offset,
                        const void* source, uint64_t nbytes);
    void copy_to_host(const std::string& name, uint64_t offset, void* destination,
                      uint64_t nbytes) const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace cuda
}  // namespace tensorplay
