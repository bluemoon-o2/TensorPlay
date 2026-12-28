#pragma once

// Driver entry points are resolved lazily through the runtime's loader so
// that CUDA wheels can be imported on machines without the NVIDIA driver.
// A null result means the symbol could not be resolved (driver missing or
// too old); callers must check before invoking.

#include <cuda.h>
#include <cuda_runtime_api.h>
#if (defined(USE_DCU) || defined(USE_ROCM)) && !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace tensorplay {
namespace cuda {
namespace driver {

template <typename Fn>
Fn resolve_symbol(const char* name) {
    void* symbol = nullptr;
#if (defined(USE_DCU) || defined(USE_ROCM)) && !defined(_WIN32)
    // Resolve runtime/driver symbols through the process loader and HIP shared
    // library directly (DTK-26.04 HIP 6.3 does not expose hipGetDriverEntryPoint).
#ifdef RTLD_DEFAULT
    symbol = dlsym(RTLD_DEFAULT, name);
#else
    static void* main_handle = dlopen(nullptr, RTLD_LAZY | RTLD_LOCAL);
    if (main_handle != nullptr) {
        symbol = dlsym(main_handle, name);
    }
#endif
    if (symbol == nullptr) {
        static void* hip_lib_handle = []() -> void* {
            const char* libs[] = {
                "libgalaxyhip.so.5",
                "libgalaxyhip.so",
                "libamdhip64.so",
            };
            for (const char* lib : libs) {
                if (void* h = dlopen(lib, RTLD_LAZY | RTLD_NOLOAD)) {
                    return h;
                }
            }
            for (const char* lib : libs) {
                if (void* h = dlopen(lib, RTLD_LAZY | RTLD_LOCAL)) {
                    return h;
                }
            }
            return nullptr;
        }();
        if (hip_lib_handle != nullptr) {
            symbol = dlsym(hip_lib_handle, name);
        }
    }
    if (symbol != nullptr) {
        return reinterpret_cast<Fn>(symbol);
    }
#elif defined(USE_ROCM)
    // The AMD runtime exposes a single unversioned query: it looks the
    // requested API base name up in the loaded runtime library, which is
    // the exact counterpart of the two CUDA queries below (there is no
    // versioned form and nothing is deprecated on this side).
    hipDriverEntryPointQueryResult query{};
    if (hipGetDriverEntryPoint(name, &symbol, hipEnableDefault, &query) ==
            hipSuccess &&
        query == hipDriverEntryPointSuccess && symbol != nullptr) {
        return reinterpret_cast<Fn>(symbol);
    }
#else
#if defined(USE_METAX) || defined(USE_COREX)
    // The compatibility runtime ships the first-generation query: a plain
    // three-argument call with no status out-parameter, where a successful
    // return already means the symbol was found.
    if (cudaGetDriverEntryPoint(name, &symbol, cudaEnableDefault) == cudaSuccess &&
        symbol != nullptr) {
        return reinterpret_cast<Fn>(symbol);
    }
#else
    cudaDriverEntryPointQueryResult query{};
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12050)
    if (cudaGetDriverEntryPointByVersion(name, &symbol, 12000, cudaEnableDefault,
                                         &query) == cudaSuccess &&
        query == cudaDriverEntryPointSuccess && symbol != nullptr) {
        return reinterpret_cast<Fn>(symbol);
    }
#endif
#if defined(CUDA_VERSION) && (CUDA_VERSION < 13000)
    if (cudaGetDriverEntryPoint(name, &symbol, cudaEnableDefault, &query) ==
            cudaSuccess &&
        query == cudaDriverEntryPointSuccess && symbol != nullptr) {
        return reinterpret_cast<Fn>(symbol);
    }
#endif
#endif
#endif
    return nullptr;
}

}  // namespace driver
}  // namespace cuda
}  // namespace tensorplay
