#pragma once

// Driver entry points are resolved lazily through the runtime's loader so
// that CUDA wheels can be imported on machines without the NVIDIA driver.
// A null result means the symbol could not be resolved (driver missing or
// too old); callers must check before invoking.

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstring>
#include <string>
#if !defined(_WIN32)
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
    hipDriverEntryPointQueryResult query{};
    if (hipGetDriverEntryPoint(name, &symbol, hipEnableDefault, &query) ==
            hipSuccess &&
        query == hipDriverEntryPointSuccess && symbol != nullptr) {
        return reinterpret_cast<Fn>(symbol);
    }
#else
#if defined(USE_METAX) || defined(USE_COREX)
    // Compatibility runtime ships the three-argument query; fall back to
    // dynamic resolution across loaded runtime libraries and MetaX hc* aliases.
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
#if !defined(_WIN32)
    // Zero-link-dep fallback for containerized CUDA drivers and MetaX HPCC
    // (`cuMem*` / `hcMem*` VMM entry points via dlopen/dlsym).
    auto lookupInLoaded = [](const char* sym) -> void* {
#ifdef RTLD_DEFAULT
        if (void* p = dlsym(RTLD_DEFAULT, sym)) {
            return p;
        }
#endif
        static void* drv_handle = []() -> void* {
            const char* libs[] = {
#if defined(USE_METAX)
                "libhcruntime.so",
                "libruntime_cu.so",
                "libmaca_runtime.so",
#endif
                "libcuda.so.1",
                "libcuda.so",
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
        return drv_handle ? dlsym(drv_handle, sym) : nullptr;
    };
    if (void* p = lookupInLoaded(name)) {
        return reinterpret_cast<Fn>(p);
    }
#if defined(USE_METAX)
    if (name && std::strncmp(name, "cu", 2) == 0) {
        std::string hc_name = std::string("hc") + (name + 2);
        if (void* p = lookupInLoaded(hc_name.c_str())) {
            return reinterpret_cast<Fn>(p);
        }
    }
#endif
#endif
#endif
    return nullptr;
}

}  // namespace driver
}  // namespace cuda
}  // namespace tensorplay
