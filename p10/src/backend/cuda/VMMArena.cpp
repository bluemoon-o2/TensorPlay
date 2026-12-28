#include "VMMArena.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "DataPtr.h"
#include "Exception.h"
#include "Storage.h"
#include "backend/cuda/DriverApi.h"

#if defined(USE_DCU)
#define TP_VMM_ARENA_DRIVER 1
#define TP_VMM_ARENA_HIP 1
#elif !defined(USE_ROCM) && !defined(USE_COREX)
#define TP_VMM_ARENA_DRIVER 1
#endif

namespace tensorplay {
namespace cuda {

#ifdef TP_VMM_ARENA_DRIVER

namespace {

constexpr uint64_t kAlignment = 2ULL * 1024ULL * 1024ULL;

uint64_t roundUp(uint64_t value, uint64_t alignment) {
    if (alignment == 0) return value;
    const uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

struct VmmDriver {
#if defined(TP_VMM_ARENA_HIP)
    using VmmAddress = void*;
    using VmmHandle = hipMemGenericAllocationHandle_t;
    using VmmAllocProp = hipMemAllocationProp;
    using VmmAccessDesc = hipMemAccessDesc;
    using VmmStatus = hipError_t;

    bool loaded_ = true;

    static VmmAddress offsetAddress(VmmAddress base, uint64_t offset) {
        return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base) + offset);
    }

    static uint64_t addressToU64(VmmAddress base) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base));
    }

    static bool isSuccess(VmmStatus status) { return status == hipSuccess; }

    static bool isOom(VmmStatus status) {
        return status == hipErrorMemoryAllocation;
    }

    static VmmAllocProp makeAllocProp(int device) {
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = device;
        return prop;
    }

    static VmmAccessDesc makeAccessDesc(int device) {
        hipMemAccessDesc access{};
        access.location.type = hipMemLocationTypeDevice;
        access.location.id = device;
        access.flags = hipMemAccessFlagsProtReadWrite;
        return access;
    }

    VmmStatus queryVmmSupported(int* supported, int device) const {
        return ::hipDeviceGetAttribute(
            supported, hipDeviceAttributeVirtualMemoryManagementSupported, device);
    }

    VmmStatus getGranularity(size_t* granularity,
                             const VmmAllocProp* prop) const {
        return ::hipMemGetAllocationGranularity(
            granularity, prop, hipMemAllocationGranularityMinimum);
    }

    VmmStatus reserve(VmmAddress* base, size_t bytes, size_t alignment) const {
        return ::hipMemAddressReserve(base, bytes, alignment, nullptr, 0ULL);
    }

    VmmStatus freeAddress(VmmAddress base, size_t bytes) const {
        return ::hipMemAddressFree(base, bytes);
    }

    VmmStatus create(VmmHandle* handle, size_t bytes,
                     const VmmAllocProp* prop) const {
        return ::hipMemCreate(handle, bytes, prop, 0ULL);
    }

    VmmStatus release(VmmHandle handle) const {
        return ::hipMemRelease(handle);
    }

    VmmStatus map(VmmAddress address, size_t bytes, VmmHandle handle) const {
        return ::hipMemMap(address, bytes, 0, handle, 0ULL);
    }

    VmmStatus unmap(VmmAddress address, size_t bytes) const {
        return ::hipMemUnmap(address, bytes);
    }

    VmmStatus setAccess(VmmAddress address, size_t bytes,
                        const VmmAccessDesc* access) const {
        return ::hipMemSetAccess(address, bytes, access, 1);
    }

    void check(VmmStatus res, const char* op) const {
        if (res == hipSuccess) return;
        const char* msg = ::hipGetErrorString(res);
        TP_THROW(RuntimeError, "HIP VMM error in ", op, ": ",
                 msg ? msg : std::to_string(static_cast<int>(res)));
    }
#elif !defined(USE_ROCM) && !defined(USE_COREX)
    using VmmAddress = CUdeviceptr;
    using VmmHandle = CUmemGenericAllocationHandle;
    using VmmAllocProp = CUmemAllocationProp;
    using VmmAccessDesc = CUmemAccessDesc;
    using VmmStatus = CUresult;

    using MemAddressReserveFn = CUresult (*)(CUdeviceptr*, size_t, size_t,
                                             CUdeviceptr, unsigned long long);
    using MemAddressFreeFn = CUresult (*)(CUdeviceptr, size_t);
    using MemCreateFn = CUresult (*)(CUmemGenericAllocationHandle*, size_t,
                                     const CUmemAllocationProp*,
                                     unsigned long long);
    using MemReleaseFn = CUresult (*)(CUmemGenericAllocationHandle);
    using MemMapFn = CUresult (*)(CUdeviceptr, size_t, size_t,
                                  CUmemGenericAllocationHandle,
                                  unsigned long long);
    using MemUnmapFn = CUresult (*)(CUdeviceptr, size_t);
    using MemSetAccessFn = CUresult (*)(CUdeviceptr, size_t,
                                        const CUmemAccessDesc*, size_t);
    using MemGetGranularityFn = CUresult (*)(size_t*, const CUmemAllocationProp*,
                                             CUmemAllocationGranularity_flags);
    using DeviceGetAttributeFn = CUresult (*)(int*, CUdevice_attribute, CUdevice);
    using GetErrorStringFn = CUresult (*)(CUresult, const char**);
    using DeviceGetFn = CUresult (*)(CUdevice*, int);

    MemAddressReserveFn cuMemAddressReserve_ = nullptr;
    MemAddressFreeFn cuMemAddressFree_ = nullptr;
    MemCreateFn cuMemCreate_ = nullptr;
    MemReleaseFn cuMemRelease_ = nullptr;
    MemMapFn cuMemMap_ = nullptr;
    MemUnmapFn cuMemUnmap_ = nullptr;
    MemSetAccessFn cuMemSetAccess_ = nullptr;
    MemGetGranularityFn cuMemGetAllocationGranularity_ = nullptr;
    DeviceGetAttributeFn cuDeviceGetAttribute_ = nullptr;
    GetErrorStringFn cuGetErrorString_ = nullptr;
    DeviceGetFn cuDeviceGet_ = nullptr;
    bool loaded_ = false;

    VmmDriver() {
        cuMemAddressReserve_ = driver::resolve_symbol<MemAddressReserveFn>(
            "cuMemAddressReserve");
        cuMemAddressFree_ =
            driver::resolve_symbol<MemAddressFreeFn>("cuMemAddressFree");
        cuMemCreate_ = driver::resolve_symbol<MemCreateFn>("cuMemCreate");
        cuMemRelease_ = driver::resolve_symbol<MemReleaseFn>("cuMemRelease");
        cuMemMap_ = driver::resolve_symbol<MemMapFn>("cuMemMap");
        cuMemUnmap_ = driver::resolve_symbol<MemUnmapFn>("cuMemUnmap");
        cuMemSetAccess_ =
            driver::resolve_symbol<MemSetAccessFn>("cuMemSetAccess");
        cuMemGetAllocationGranularity_ =
            driver::resolve_symbol<MemGetGranularityFn>(
                "cuMemGetAllocationGranularity");
        cuDeviceGetAttribute_ =
            driver::resolve_symbol<DeviceGetAttributeFn>("cuDeviceGetAttribute");
        cuGetErrorString_ =
            driver::resolve_symbol<GetErrorStringFn>("cuGetErrorString");
        cuDeviceGet_ = driver::resolve_symbol<DeviceGetFn>("cuDeviceGet");
        loaded_ = cuMemAddressReserve_ && cuMemAddressFree_ && cuMemCreate_ &&
                  cuMemRelease_ && cuMemMap_ && cuMemUnmap_ && cuMemSetAccess_ &&
                  cuMemGetAllocationGranularity_ && cuDeviceGetAttribute_ &&
                  cuDeviceGet_;
    }

    static VmmAddress offsetAddress(VmmAddress base, uint64_t offset) {
        return base + offset;
    }

    static uint64_t addressToU64(VmmAddress base) {
        return static_cast<uint64_t>(base);
    }

    static bool isSuccess(VmmStatus status) { return status == CUDA_SUCCESS; }

    static bool isOom(VmmStatus status) {
        return status == CUDA_ERROR_OUT_OF_MEMORY;
    }

    static VmmAllocProp makeAllocProp(int device) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        return prop;
    }

    static VmmAccessDesc makeAccessDesc(int device) {
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return access;
    }

    VmmStatus queryVmmSupported(int* supported, int device) const {
        return cuDeviceGetAttribute_(
            supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            device);
    }

    VmmStatus getGranularity(size_t* granularity,
                             const VmmAllocProp* prop) const {
        return cuMemGetAllocationGranularity_(
            granularity, prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    }

    VmmStatus reserve(VmmAddress* base, size_t bytes, size_t alignment) const {
        return cuMemAddressReserve_(base, bytes, alignment, 0, 0ULL);
    }

    VmmStatus freeAddress(VmmAddress base, size_t bytes) const {
        return cuMemAddressFree_(base, bytes);
    }

    VmmStatus create(VmmHandle* handle, size_t bytes,
                     const VmmAllocProp* prop) const {
        return cuMemCreate_(handle, bytes, prop, 0ULL);
    }

    VmmStatus release(VmmHandle handle) const { return cuMemRelease_(handle); }

    VmmStatus map(VmmAddress address, size_t bytes, VmmHandle handle) const {
        return cuMemMap_(address, bytes, 0, handle, 0ULL);
    }

    VmmStatus unmap(VmmAddress address, size_t bytes) const {
        return cuMemUnmap_(address, bytes);
    }

    VmmStatus setAccess(VmmAddress address, size_t bytes,
                        const VmmAccessDesc* access) const {
        return cuMemSetAccess_(address, bytes, access, 1);
    }

    void check(CUresult res, const char* op) const {
        if (res == CUDA_SUCCESS) return;
        const char* msg = nullptr;
        if (cuGetErrorString_) (void)cuGetErrorString_(res, &msg);
        TP_THROW(RuntimeError, "CUDA VMM error in ", op, ": ",
                 msg ? msg : std::to_string(static_cast<int>(res)));
    }
#endif
};

const VmmDriver& vmmDriver() {
    static const VmmDriver instance;
    return instance;
}

struct CudaDeviceGuard {
    int previous = -1;
    bool restore = false;

    CudaDeviceGuard(int device, const char* operation) {
        if (cudaGetDevice(&previous) != cudaSuccess) previous = -1;
        cudaError_t err = cudaSetDevice(device);
        if (err != cudaSuccess) {
            TP_THROW(RuntimeError, "cudaSetDevice failed during ", operation,
                     ": ", cudaGetErrorString(err));
        }
        restore = previous >= 0 && previous != device;
    }

    ~CudaDeviceGuard() {
        if (restore) (void)cudaSetDevice(previous);
    }
};

struct Chunk {
    std::optional<VmmDriver::VmmHandle> handle;
};

struct Region {
    VMMRegionInfo info;
    std::vector<Chunk> chunks;
};

}  // namespace

struct VMMArena::Impl {
    int device = -1;
    uint64_t chunk_size = 0;
    uint64_t reserved_bytes = 0;
    uint64_t used_bytes = 0;
    VmmDriver::VmmAddress base_ptr{};
    VmmDriver::VmmAllocProp alloc_prop{};
    mutable std::mutex mutex;
    std::map<uint64_t, Region> regions;  // offset -> region
    std::unordered_map<std::string, uint64_t> by_name;

    explicit Impl(int device_index, uint64_t request_bytes) : device(device_index) {
        if (device < 0) {
            TP_THROW(ValueError, "VMMArena requires a non-negative CUDA device index");
        }
        const auto& api = vmmDriver();
        if (!api.loaded_) {
            TP_THROW(RuntimeError, "CUDA Driver VMM entry points are not available");
        }
        CudaDeviceGuard guard(device, "VMMArena construction");
        int supported = 0;
        api.check(api.queryVmmSupported(&supported, device),
                  "queryVmmSupported");
        if (!supported) {
            TP_THROW(RuntimeError,
                     "CUDA device ", device,
                     " does not support virtual memory management");
        }
        cudaDeviceProp prop{};
        cudaError_t err = cudaGetDeviceProperties(&prop, device);
        if (err != cudaSuccess) {
            TP_THROW(RuntimeError, "cudaGetDeviceProperties failed: ",
                     cudaGetErrorString(err));
        }
        alloc_prop = VmmDriver::makeAllocProp(device);
        size_t granularity = kAlignment;
        api.check(api.getGranularity(&granularity, &alloc_prop),
                  "getAllocationGranularity");
        chunk_size = std::max<uint64_t>(granularity, 4096);
        const uint64_t max_bytes = roundUp(
            request_bytes == 0
                ? static_cast<uint64_t>(prop.totalGlobalMem) * 2
                : request_bytes,
            chunk_size);
        if (max_bytes == 0) {
            TP_THROW(ValueError, "VMMArena reserve size must be positive");
        }
        reserved_bytes = max_bytes;
        const size_t align =
            (chunk_size & (chunk_size - 1)) == 0 ? static_cast<size_t>(chunk_size) : 0;
        VmmDriver::VmmStatus status = api.reserve(&base_ptr, reserved_bytes, align);
        api.check(status, "memAddressReserve");
    }

    ~Impl() {
        const auto& api = vmmDriver();
        if (base_ptr) {
            int previous = -1;
            if (cudaGetDevice(&previous) != cudaSuccess) previous = -1;
            (void)cudaSetDevice(device);
            (void)cudaDeviceSynchronize();
            for (auto& [offset, region] : regions) {
                for (size_t i = 0; i < region.chunks.size(); ++i) {
                    if (region.chunks[i].handle.has_value()) {
                        (void)api.unmap(
                            VmmDriver::offsetAddress(
                                base_ptr, offset + i * chunk_size),
                            chunk_size);
                        (void)api.release(*region.chunks[i].handle);
                        region.chunks[i].handle = std::nullopt;
                    }
                }
            }
            (void)api.freeAddress(base_ptr, reserved_bytes);
            base_ptr = VmmDriver::VmmAddress{};
            if (previous >= 0 && previous != device) {
                (void)cudaSetDevice(previous);
            }
        }
    }

    VMMRegionInfo infoLocked(const Region& entry) const {
        VMMRegionInfo info = entry.info;
        info.mapped_bytes = 0;
        info.mapped_chunks = 0;
        for (const auto& chunk : entry.chunks) {
            if (chunk.handle.has_value()) {
                info.mapped_chunks++;
                info.mapped_bytes += chunk_size;
            }
        }
        return info;
    }

    Region& findLocked(const std::string& name) {
        auto it = by_name.find(name);
        if (it == by_name.end()) {
            TP_THROW(ValueError, "unknown VMM region: '", name, "'");
        }
        return regions.at(it->second);
    }

    const Region& findLocked(const std::string& name) const {
        auto it = by_name.find(name);
        if (it == by_name.end()) {
            TP_THROW(ValueError, "unknown VMM region: '", name, "'");
        }
        return regions.at(it->second);
    }

    // Validate and resolve [offset, offset + bytes) in chunks.  bytes == 0
    // selects the rest of the region from offset.
    std::pair<size_t, size_t> chunkRange(const Region& entry, uint64_t offset,
                                         uint64_t bytes) const {
        const uint64_t region_size = entry.info.size;
        if (offset % chunk_size != 0) {
            TP_THROW(ValueError, "VMM region offset must be chunk-aligned (",
                     chunk_size, " bytes)");
        }
        if (offset > region_size) {
            TP_THROW(ValueError, "VMM region offset exceeds region size");
        }
        if (bytes == 0) bytes = region_size - offset;
        if (bytes % chunk_size != 0) {
            TP_THROW(ValueError, "VMM region size must be chunk-aligned (",
                     chunk_size, " bytes)");
        }
        if (bytes == 0) {
            TP_THROW(ValueError, "VMM region range must be non-empty");
        }
        if (offset + bytes > region_size) {
            TP_THROW(ValueError, "VMM region range exceeds region size");
        }
        return {static_cast<size_t>(offset / chunk_size),
                static_cast<size_t>((offset + bytes) / chunk_size)};
    }
};

VMMArena::VMMArena(int device, uint64_t reserve_bytes)
    : impl_(std::make_shared<Impl>(device, reserve_bytes)) {}

VMMArena::~VMMArena() = default;

int VMMArena::device() const { return impl_->device; }
uint64_t VMMArena::base() const { return VmmDriver::addressToU64(impl_->base_ptr); }
uint64_t VMMArena::reserved_bytes() const { return impl_->reserved_bytes; }
uint64_t VMMArena::used_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->used_bytes;
}
uint64_t VMMArena::chunk_size() const { return impl_->chunk_size; }

VMMRegionInfo VMMArena::add_region(const std::string& name, uint64_t bytes,
                                   uint64_t alignment) {
    if (name.empty()) TP_THROW(ValueError, "VMM region name must not be empty");
    if (bytes == 0) TP_THROW(ValueError, "VMM region size must be positive");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->by_name.count(name)) {
        TP_THROW(ValueError, "duplicate VMM region name: '", name, "'");
    }
    const uint64_t chunk = impl_->chunk_size;
    const uint64_t align = std::max(chunk, roundUp(alignment ? alignment : chunk, chunk));
    const uint64_t rounded = roundUp(bytes, chunk);
    if (rounded == 0 || rounded > impl_->reserved_bytes) {
        TP_THROW(ValueError, "VMM region size exceeds arena reservation");
    }
    const uint64_t start = roundUp(impl_->used_bytes, align);
    if (start > impl_->reserved_bytes ||
        rounded > impl_->reserved_bytes - start) {
        TP_THROW(RuntimeError, "VMMArena has no room for region '", name, "' (",
                 rounded, " bytes requested, ", impl_->reserved_bytes - impl_->used_bytes,
                 " bytes left)");
    }
    Region entry;
    entry.info.name = name;
    entry.info.device = impl_->device;
    entry.info.base =
        VmmDriver::addressToU64(impl_->base_ptr) + start;
    entry.info.size = rounded;
    entry.info.chunk_size = chunk;
    entry.info.total_chunks = rounded / chunk;
    entry.chunks.resize(static_cast<size_t>(entry.info.total_chunks));
    impl_->by_name[name] = start;
    impl_->regions[start] = std::move(entry);
    impl_->used_bytes = start + rounded;
    return impl_->infoLocked(impl_->regions.at(start));
}

VMMRegionInfo VMMArena::region(const std::string& name) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->infoLocked(impl_->findLocked(name));
}

std::vector<VMMRegionInfo> VMMArena::regions() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<VMMRegionInfo> out;
    out.reserve(impl_->regions.size());
    for (const auto& [offset, entry] : impl_->regions) {
        (void)offset;
        out.push_back(impl_->infoLocked(entry));
    }
    return out;
}

VMMRegionInfo VMMArena::map_region(const std::string& name, uint64_t offset,
                                   uint64_t bytes) {
    const auto& api = vmmDriver();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Region& entry = impl_->findLocked(name);
    auto [begin, end] = impl_->chunkRange(entry, offset, bytes);
    const uint64_t region_offset = impl_->by_name.at(name);
    CudaDeviceGuard guard(impl_->device, "map_region");
    std::vector<size_t> created;
    created.reserve(end - begin);
    for (size_t i = begin; i < end; ++i) {
        if (entry.chunks[i].handle.has_value()) continue;
        VmmDriver::VmmHandle handle{};
        VmmDriver::VmmStatus status = api.create(&handle, impl_->chunk_size,
                                                 &impl_->alloc_prop);
        if (!VmmDriver::isSuccess(status)) {
            for (size_t index : created) {
                (void)api.release(*entry.chunks[index].handle);
                entry.chunks[index].handle = std::nullopt;
            }
            if (VmmDriver::isOom(status)) {
                TP_THROW(RuntimeError, "CUDA out of memory mapping VMM region '",
                         name, "' (", (end - begin) * impl_->chunk_size, " bytes)");
            }
            api.check(status, "memCreate");
        }
        entry.chunks[i].handle = handle;
        created.push_back(i);
    }
    std::vector<size_t> mapped;
    mapped.reserve(created.size());
    for (size_t index : created) {
        const VmmDriver::VmmAddress address = VmmDriver::offsetAddress(
            impl_->base_ptr, region_offset + index * impl_->chunk_size);
        VmmDriver::VmmStatus status =
            api.map(address, impl_->chunk_size, *entry.chunks[index].handle);
        if (!VmmDriver::isSuccess(status)) {
            for (size_t j : mapped) {
                (void)api.unmap(
                    VmmDriver::offsetAddress(
                        impl_->base_ptr, region_offset + j * impl_->chunk_size),
                    impl_->chunk_size);
            }
            for (size_t j : created) {
                if (entry.chunks[j].handle.has_value()) {
                    (void)api.release(*entry.chunks[j].handle);
                    entry.chunks[j].handle = std::nullopt;
                }
            }
            api.check(status, "memMap");
        }
        mapped.push_back(index);
    }
    if (!created.empty()) {
        VmmDriver::VmmAccessDesc access =
            VmmDriver::makeAccessDesc(impl_->device);
        api.check(api.setAccess(
                      VmmDriver::offsetAddress(
                          impl_->base_ptr,
                          region_offset + begin * impl_->chunk_size),
                      (end - begin) * impl_->chunk_size, &access),
                  "memSetAccess");
    }
    return impl_->infoLocked(entry);
}

VMMRegionInfo VMMArena::unmap_region(const std::string& name, uint64_t offset,
                                     uint64_t bytes) {
    const auto& api = vmmDriver();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Region& entry = impl_->findLocked(name);
    auto [begin, end] = impl_->chunkRange(entry, offset, bytes);
    const uint64_t region_offset = impl_->by_name.at(name);
    bool any = false;
    for (size_t i = begin; i < end; ++i) {
        if (entry.chunks[i].handle.has_value()) {
            any = true;
            break;
        }
    }
    if (!any) return impl_->infoLocked(entry);
    CudaDeviceGuard guard(impl_->device, "unmap_region");
    cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        TP_THROW(RuntimeError, "cudaDeviceSynchronize failed before VMM unmap: ",
                 cudaGetErrorString(sync));
    }
    for (size_t i = begin; i < end; ++i) {
        if (!entry.chunks[i].handle.has_value()) continue;
        const VmmDriver::VmmAddress address = VmmDriver::offsetAddress(
            impl_->base_ptr, region_offset + i * impl_->chunk_size);
        api.check(api.unmap(address, impl_->chunk_size), "memUnmap");
        api.check(api.release(*entry.chunks[i].handle), "memRelease");
        entry.chunks[i].handle = std::nullopt;
    }
    return impl_->infoLocked(entry);
}

bool VMMArena::is_mapped(const std::string& name, uint64_t offset,
                         uint64_t bytes) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Region& entry = impl_->findLocked(name);
    const uint64_t region_size = entry.info.size;
    if (offset > region_size) {
        TP_THROW(ValueError, "VMM region offset exceeds region size");
    }
    if (bytes == 0) bytes = region_size - offset;
    if (bytes == 0 || bytes > region_size - offset) {
        TP_THROW(ValueError, "VMM region range is empty or exceeds region size");
    }
    // Check the chunks covering the arbitrary byte range; this accepts byte
    // ranges that are not chunk-aligned, such as tensor views at typed offsets.
    const uint64_t first = offset / impl_->chunk_size;
    const uint64_t last = (offset + bytes - 1) / impl_->chunk_size;
    for (uint64_t i = first; i <= last; ++i) {
        if (i >= entry.chunks.size() || !entry.chunks[i].handle.has_value()) {
            return false;
        }
    }
    return true;
}

void VMMArena::unmap_all() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    CudaDeviceGuard guard(impl_->device, "unmap_all");
    (void)cudaDeviceSynchronize();
    for (auto& [offset, entry] : impl_->regions) {
        (void)offset;
        for (auto& chunk : entry.chunks) {
            if (chunk.handle.has_value()) {
                // Delegate through the public path is impossible while holding
                // the lock; perform the driver calls inline.
                const auto& api = vmmDriver();
                const uint64_t index =
                    static_cast<uint64_t>(&chunk - entry.chunks.data());
                const VmmDriver::VmmAddress address = VmmDriver::offsetAddress(
                    impl_->base_ptr, offset + index * impl_->chunk_size);
                (void)api.unmap(address, impl_->chunk_size);
                (void)api.release(*chunk.handle);
                chunk.handle = std::nullopt;
            }
        }
    }
}

namespace {

void storageRelease(void* ctx) noexcept {
    delete static_cast<std::shared_ptr<void>*>(ctx);
}

}  // namespace

Storage VMMArena::storage(const std::string& name, uint64_t offset,
                          uint64_t nbytes) const {
    if (nbytes == 0) TP_THROW(ValueError, "VMM storage size must be positive");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Region& entry = impl_->findLocked(name);
    if (offset > entry.info.size || nbytes > entry.info.size - offset) {
        TP_THROW(ValueError, "VMM storage view exceeds region size");
    }
    void* ptr = reinterpret_cast<void*>(entry.info.base + offset);
    auto* ctx = new std::shared_ptr<void>(impl_);
    DataPtr data(ptr, ctx, &storageRelease,
                 Device(DeviceType::CUDA, impl_->device));
    return Storage(std::move(data), static_cast<size_t>(nbytes), nullptr, false);
}

void VMMArena::copy_from_host(const std::string& name, uint64_t offset,
                              const void* source, uint64_t nbytes) {
    if (nbytes == 0) return;
    if (!source) TP_THROW(ValueError, "VMM copy source must not be null");
    if (!is_mapped(name, offset, nbytes)) {
        TP_THROW(RuntimeError,
                 "VMM copy_from_host requires mapped chunks (region '",
                 name, "')");
    }
    Storage view = storage(name, offset, nbytes);
    CudaDeviceGuard guard(impl_->device, "copy_from_host");
    cudaError_t err = cudaMemcpy(view.data(), source,
                                 static_cast<size_t>(nbytes),
                                 cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        TP_THROW(RuntimeError, "VMM copy_from_host failed: ",
                 cudaGetErrorString(err));
    }
}

void VMMArena::copy_to_host(const std::string& name, uint64_t offset,
                            void* destination, uint64_t nbytes) const {
    if (nbytes == 0) return;
    if (!destination) TP_THROW(ValueError, "VMM copy destination must not be null");
    if (!is_mapped(name, offset, nbytes)) {
        TP_THROW(RuntimeError,
                 "VMM copy_to_host requires mapped chunks (region '",
                 name, "')");
    }
    Storage view = storage(name, offset, nbytes);
    CudaDeviceGuard guard(impl_->device, "copy_to_host");
    cudaError_t err = cudaMemcpy(destination, view.data(),
                                 static_cast<size_t>(nbytes),
                                 cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        TP_THROW(RuntimeError, "VMM copy_to_host failed: ",
                 cudaGetErrorString(err));
    }
}

#else  // TP_VMM_ARENA_DRIVER

struct VMMArena::Impl {};

VMMArena::VMMArena(int, uint64_t) {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}
VMMArena::~VMMArena() = default;
int VMMArena::device() const { return -1; }
uint64_t VMMArena::base() const { return 0; }
uint64_t VMMArena::reserved_bytes() const { return 0; }
uint64_t VMMArena::used_bytes() const { return 0; }
uint64_t VMMArena::chunk_size() const { return 0; }
VMMRegionInfo VMMArena::add_region(const std::string&, uint64_t, uint64_t) {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}
VMMRegionInfo VMMArena::region(const std::string&) const {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}
std::vector<VMMRegionInfo> VMMArena::regions() const { return {}; }
VMMRegionInfo VMMArena::map_region(const std::string&, uint64_t, uint64_t) {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}
VMMRegionInfo VMMArena::unmap_region(const std::string&, uint64_t, uint64_t) {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}
bool VMMArena::is_mapped(const std::string&, uint64_t, uint64_t) const {
    return false;
}
void VMMArena::unmap_all() {}
Storage VMMArena::storage(const std::string&, uint64_t, uint64_t) const {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}
void VMMArena::copy_from_host(const std::string&, uint64_t, const void*, uint64_t) {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}
void VMMArena::copy_to_host(const std::string&, uint64_t, void*, uint64_t) const {
    TP_THROW(RuntimeError, "VMMArena is only available on the CUDA backend");
}

#endif

}  // namespace cuda
}  // namespace tensorplay
