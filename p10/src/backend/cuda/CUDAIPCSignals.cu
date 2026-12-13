#include "backend/cuda/CUDAIPC.h"

#ifdef TP_HAS_CUDA_IPC

#include "Exception.h"
#include <cuda/atomic>
#include <limits>

namespace tensorplay::cuda {
namespace {

__device__ uint64_t ipcTimeNs() {
    uint64_t timer;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timer) :: "memory");
    return timer;
}

// Each (source, destination, channel) has exactly one writer and one reader.
// The writer publishes data by setting an empty slot. The reader clears
// the same slot after acquiring it. This protocol needs only peer loads and
// stores, including on PCIe links without remote read-modify-write support.
__global__ void ipcSignalKernel(uint32_t* word, bool wait, uint64_t timeout_ns) {
    ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> flag(*word);
    uint64_t start = ipcTimeNs();
    const uint32_t expected = wait ? 1u : 0u;
    while (flag.load(::cuda::memory_order_acquire) != expected) {
        if (timeout_ns && ipcTimeNs() - start >= timeout_ns) {
            printf("CUDA IPC signal %s timed out after %llu ms\n",
                   wait ? "wait" : "send", static_cast<unsigned long long>(timeout_ns / 1000000));
            __trap();
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(128);
#endif
    }
    flag.store(1u - expected, ::cuda::memory_order_release);
}

} // namespace

void ipcSignal(const Storage& pad, size_t slot, bool wait, uint64_t timeout_ms) {
    TP_CHECK(pad.defined() && pad.device().is_cuda(), "Expected a CUDA signal pad");
    TP_CHECK(slot < pad.nbytes() / sizeof(uint32_t), "Signal slot is out of bounds");
    TP_CHECK(timeout_ms <= std::numeric_limits<uint64_t>::max() / 1000000,
             "Signal timeout is too large");
    CUDAGuard guard(pad.device());
    auto stream = getCurrentCUDAStream(static_cast<int>(pad.device().index()));
    recordStream(pad.data(), stream);
    ipcSignalKernel<<<1, 1, 0, stream.stream()>>>(
        pad.data<uint32_t>() + slot, wait, timeout_ms * 1000000);
    checkCuda(cudaGetLastError(), "CUDA IPC signal kernel");
}

} // namespace tensorplay::cuda
#endif
