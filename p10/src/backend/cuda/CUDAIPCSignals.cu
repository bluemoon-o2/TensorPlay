#include "backend/cuda/CUDAIPC.h"

#ifdef TP_HAS_CUDA_IPC

#include "Exception.h"
#if !defined(USE_METAX)
#include <cuda/atomic>
#endif
#include <limits>

namespace tensorplay::cuda {
namespace {

#if !defined(USE_METAX)
__device__ uint64_t ipcTimeNs() {
    uint64_t timer;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timer) :: "memory");
    return timer;
}
#endif

// Each (source, destination, channel) has exactly one writer and one reader.
// The writer publishes data by setting an empty slot. The reader clears
// the same slot after acquiring it. This protocol needs only peer loads and
// stores, including on PCIe links without remote read-modify-write support.
__global__ void ipcSignalKernel(uint32_t* word, bool wait, uint64_t timeout_ticks,
                                uint64_t timeout_ms) {
    const uint32_t expected = wait ? 1u : 0u;
#if defined(USE_METAX)
    volatile uint32_t* flag = word;
    const uint64_t start = static_cast<uint64_t>(clock64());
    while (true) {
        const uint32_t cur = *flag;
        __threadfence_system();
        if (cur == expected) break;
        if (timeout_ticks &&
            static_cast<uint64_t>(clock64()) - start >= timeout_ticks) {
            printf("CUDA IPC signal %s timed out after %llu ms\n",
                   wait ? "wait" : "send", static_cast<unsigned long long>(timeout_ms));
            __trap();
        }
        __nanosleep(128);
    }
    __threadfence_system();
    *flag = 1u - expected;
    __threadfence_system();
#else
    ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> flag(*word);
    uint64_t start = ipcTimeNs();
    while (flag.load(::cuda::memory_order_acquire) != expected) {
        if (timeout_ticks && ipcTimeNs() - start >= timeout_ticks) {
            printf("CUDA IPC signal %s timed out after %llu ms\n",
                   wait ? "wait" : "send", static_cast<unsigned long long>(timeout_ms));
            __trap();
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(128);
#endif
    }
    flag.store(1u - expected, ::cuda::memory_order_release);
#endif
}

} // namespace

void ipcSignal(const Storage& pad, size_t slot, bool wait, uint64_t timeout_ms) {
    TP_CHECK(pad.defined() && pad.device().is_cuda(), "Expected a CUDA signal pad");
    TP_CHECK(slot < pad.nbytes() / sizeof(uint32_t), "Signal slot is out of bounds");
    TP_CHECK(timeout_ms <= std::numeric_limits<uint64_t>::max() / 1000000,
             "Signal timeout is too large");
    CUDAGuard guard(pad.device());
    const int dev_idx = static_cast<int>(pad.device().index());
    auto stream = getCurrentCUDAStream(dev_idx);
    recordStream(pad.data(), stream);
#if defined(USE_METAX)
    cudaDeviceProp prop{};
    uint64_t cycles_per_ms = 1000000ULL;
    if (cudaGetDeviceProperties(&prop, dev_idx) == cudaSuccess && prop.clockRate > 0) {
        cycles_per_ms = static_cast<uint64_t>(prop.clockRate);
    }
    const uint64_t timeout_ticks =
        (timeout_ms > 0 && timeout_ms <= std::numeric_limits<uint64_t>::max() / cycles_per_ms)
            ? timeout_ms * cycles_per_ms
            : (timeout_ms > 0 ? std::numeric_limits<uint64_t>::max() : 0ULL);
#else
    const uint64_t timeout_ticks = timeout_ms * 1000000ULL;
#endif
    ipcSignalKernel<<<1, 1, 0, stream.stream()>>>(
        pad.data<uint32_t>() + slot, wait, timeout_ticks, timeout_ms);
    checkCuda(cudaGetLastError(), "CUDA IPC signal kernel");
}

} // namespace tensorplay::cuda
#endif
