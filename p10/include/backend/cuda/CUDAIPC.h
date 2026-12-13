#pragma once

#include "CUDARuntime.h"
#include "Storage.h"

#include <string>
#include <vector>

#if defined(USE_CUDA) && defined(__linux__) && !defined(USE_ROCM) && \
    !defined(USE_METAX) && !defined(USE_COREX)
#define TP_HAS_CUDA_IPC 1

namespace tensorplay::cuda {

// The allocator owns the segment. An export pins one block of it, even if
// the originating storage is subsequently resized or destroyed.
struct IpcAllocation {
    DataPtr pin;
    void* base = nullptr;
    size_t size = 0;
    size_t offset = 0;
    std::vector<cudaStream_t> streams;
};

IpcAllocation pinIpcAllocation(const Storage& storage);
void recordIpcStream(void* ptr, const CUDAStream& stream);

P10_API std::string shareIpcStorage(const Storage& storage, int consumers);
P10_API Storage openIpcStorage(int device, const std::string& token);
P10_API void cancelIpcExport(const std::string& token);
P10_API void collectIpcExports();
P10_API void ipcSignal(const Storage& pad, size_t slot, bool wait, uint64_t timeout_ms);

} // namespace tensorplay::cuda
#endif
