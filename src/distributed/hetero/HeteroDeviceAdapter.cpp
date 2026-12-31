#include "HeteroDeviceAdapter.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include <PrivateUse1Hooks.h>

#ifdef USE_MPS
#include "backend/mps/MPSStream.h"
#endif

namespace tensorplay {
namespace distributed {

namespace {

std::string normalizeFamily(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c == ':') {
      break;
    }
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

#if !defined(_WIN32)
void* dlopenFirst(const char* const* candidates, size_t count) {
  // Prefer already-loaded shared libraries via RTLD_NOLOAD (handles Python
  // extensions loaded with RTLD_LOCAL) before loading fresh handles.
  for (size_t i = 0; i < count; ++i) {
    if (void* h = ::dlopen(candidates[i], RTLD_LAZY | RTLD_NOLOAD)) {
      return h;
    }
  }
  for (size_t i = 0; i < count; ++i) {
    if (void* h = ::dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL)) {
      return h;
    }
  }
  return nullptr;
}
#endif

// ---------------------------------------------------------------------------
// 1. CUDA Runtime + Optional Driver DMA-BUF Adapter (zero header/link dep)
// ---------------------------------------------------------------------------

struct CudaAdapterState {
  using SetDeviceFn = int (*)(int);
  using StreamCreateWithFlagsFn = int (*)(void**, unsigned int);
  using StreamDestroyFn = int (*)(void*);
  using StreamSyncFn = int (*)(void*);
  using EventCreateWithFlagsFn = int (*)(void**, unsigned int);
  using EventDestroyFn = int (*)(void*);
  using EventRecordFn = int (*)(void*, void*);
  using EventSyncFn = int (*)(void*);
  using MemcpyAsyncFn = int (*)(void*, const void*, size_t, int, void*);
  using HostAllocFn = int (*)(void**, size_t, unsigned int);
  using FreeHostFn = int (*)(void*);
  using CuMemGetHandleForAddressRangeFn =
      int (*)(void*, unsigned long long, size_t, int, unsigned long long);

  static constexpr unsigned int kStreamNonBlocking = 0x01u;
  static constexpr unsigned int kEventDisableTiming = 0x02u;
  static constexpr int kMemcpyH2D = 1;
  static constexpr int kMemcpyD2H = 2;
  static constexpr int kMemcpyD2D = 3;
  // CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 0x1
  static constexpr int kCuHandleTypeDmaBufFd = 1;

  bool loaded{false};
  bool has_dmabuf{false};
  SetDeviceFn set_device{nullptr};
  StreamCreateWithFlagsFn stream_create{nullptr};
  StreamDestroyFn stream_destroy{nullptr};
  StreamSyncFn stream_sync{nullptr};
  EventCreateWithFlagsFn event_create{nullptr};
  EventDestroyFn event_destroy{nullptr};
  EventRecordFn event_record{nullptr};
  EventSyncFn event_sync{nullptr};
  MemcpyAsyncFn memcpy_async{nullptr};
  HostAllocFn host_alloc{nullptr};
  FreeHostFn free_host{nullptr};
  CuMemGetHandleForAddressRangeFn cu_get_dmabuf{nullptr};

  static CudaAdapterState& instance() {
    static CudaAdapterState st = []() {
      CudaAdapterState s;
#if !defined(_WIN32)
      auto bindPrefixed = [&](void* h, const char* pfx, const char* host_alloc_sym, const char* host_free_sym) -> bool {
        auto sym = [&](const char* suffix) {
          std::string name = std::string(pfx) + suffix;
          return ::dlsym(h, name.c_str());
        };
        s.set_device = reinterpret_cast<SetDeviceFn>(sym("SetDevice"));
        s.stream_create =
            reinterpret_cast<StreamCreateWithFlagsFn>(sym("StreamCreateWithFlags"));
        s.stream_destroy =
            reinterpret_cast<StreamDestroyFn>(sym("StreamDestroy"));
        s.stream_sync =
            reinterpret_cast<StreamSyncFn>(sym("StreamSynchronize"));
        s.event_create =
            reinterpret_cast<EventCreateWithFlagsFn>(sym("EventCreateWithFlags"));
        s.event_destroy =
            reinterpret_cast<EventDestroyFn>(sym("EventDestroy"));
        s.event_record = reinterpret_cast<EventRecordFn>(sym("EventRecord"));
        s.event_sync = reinterpret_cast<EventSyncFn>(sym("EventSynchronize"));
        s.memcpy_async = reinterpret_cast<MemcpyAsyncFn>(sym("MemcpyAsync"));
        s.host_alloc =
            reinterpret_cast<HostAllocFn>(::dlsym(h, host_alloc_sym));
        if (!s.host_alloc && std::strcmp(pfx, "hc") == 0) {
          s.host_alloc =
              reinterpret_cast<HostAllocFn>(::dlsym(h, "hcHostAlloc_v0"));
        }
        s.free_host = reinterpret_cast<FreeHostFn>(::dlsym(h, host_free_sym));
        if (!s.free_host && std::strcmp(pfx, "hc") == 0) {
          s.free_host =
              reinterpret_cast<FreeHostFn>(::dlsym(h, "hcFreeHost_v0"));
        }
        return s.set_device && s.stream_create && s.stream_destroy &&
            s.stream_sync && s.event_create && s.event_destroy &&
            s.event_record && s.event_sync && s.memcpy_async;
      };
      if (bindPrefixed(RTLD_DEFAULT, "cuda", "cudaHostAlloc", "cudaFreeHost")) {
        s.loaded = true;
      } else if (bindPrefixed(RTLD_DEFAULT, "hc", "hcHostAlloc", "hcFreeHost")) {
        s.loaded = true;
      } else {
        static constexpr const char* kCudaLibs[] = {
            "libcudart.so.13",
            "libcudart.so.12",
            "libcudart.so.11.0",
            "libcudart.so",
            "libruntime_cu.so",
        };
        if (void* h = dlopenFirst(kCudaLibs, 5)) {
          s.loaded = bindPrefixed(h, "cuda", "cudaHostAlloc", "cudaFreeHost");
        }
        if (!s.loaded) {
          static constexpr const char* kHpccLibs[] = {
              "libhcruntime.so",
              "libmcruntime.so",
          };
          if (void* h = dlopenFirst(kHpccLibs, 2)) {
            s.loaded = bindPrefixed(h, "hc", "hcHostAlloc", "hcFreeHost") ||
                bindPrefixed(h, "mc", "mcHostAlloc", "mcFreeHost");
          }
        }
      }
      if (s.loaded) {
        static constexpr const char* kDrvLibs[] = {
            "libcuda.so.1",
            "libcuda.so",
        };
        if (void* dh = dlopenFirst(kDrvLibs, 2)) {
          s.cu_get_dmabuf = reinterpret_cast<CuMemGetHandleForAddressRangeFn>(
              ::dlsym(dh, "cuMemGetHandleForAddressRange"));
          s.has_dmabuf = (s.cu_get_dmabuf != nullptr);
        }
      }
#endif
      return s;
    }();
    return st;
  }
};

int cudaSetDeviceCb(int dev) {
  auto& s = CudaAdapterState::instance();
  return s.loaded ? s.set_device(dev) : -1;
}
int cudaSyncCallingStreamCb(int dev) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded) return 0;
  if (dev >= 0) {
    (void)s.set_device(dev);
  }
  return s.stream_sync(nullptr);
}
int cudaCreateStreamCb(int dev, void** out) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !out) return -1;
  if (dev >= 0 && s.set_device(dev) != 0) return -1;
  return s.stream_create(out, CudaAdapterState::kStreamNonBlocking);
}
int cudaDestroyStreamCb(int dev, void* st) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !st) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.stream_destroy(st);
}
int cudaSyncStreamCb(int dev, void* st) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !st) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.stream_sync(st);
}
int cudaCreateEventCb(int dev, void** out) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !out) return -1;
  if (dev >= 0 && s.set_device(dev) != 0) return -1;
  return s.event_create(out, CudaAdapterState::kEventDisableTiming);
}
int cudaDestroyEventCb(int dev, void* ev) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !ev) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.event_destroy(ev);
}
int cudaRecordEventCb(int dev, void* ev, void* st) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !ev) return -1;
  if (dev >= 0) (void)s.set_device(dev);
  return s.event_record(ev, st);
}
int cudaSyncEventCb(int dev, void* ev) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !ev) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.event_sync(ev);
}
int cudaD2HAsyncCb(void* dst, const void* src, size_t n, void* st) {
  auto& s = CudaAdapterState::instance();
  return s.loaded ? s.memcpy_async(dst, src, n, CudaAdapterState::kMemcpyD2H, st)
                  : -1;
}
int cudaH2DAsyncCb(void* dst, const void* src, size_t n, void* st) {
  auto& s = CudaAdapterState::instance();
  return s.loaded ? s.memcpy_async(dst, src, n, CudaAdapterState::kMemcpyH2D, st)
                  : -1;
}
int cudaD2DAsyncCb(void* dst, const void* src, size_t n, void* st) {
  auto& s = CudaAdapterState::instance();
  return s.loaded ? s.memcpy_async(dst, src, n, CudaAdapterState::kMemcpyD2D, st)
                  : -1;
}
void* cudaAllocPinnedCb(size_t n) {
  auto& s = CudaAdapterState::instance();
  if (!s.loaded || !s.host_alloc || n == 0) return nullptr;
  void* ptr = nullptr;
  if (s.host_alloc(&ptr, n, 0u) != 0) return nullptr;
  return ptr;
}
void cudaFreePinnedCb(void* p) {
  auto& s = CudaAdapterState::instance();
  if (s.loaded && s.free_host && p) {
    (void)s.free_host(p);
  }
}
int cudaExportDmaBufCb(
    const void* dev_ptr,
    size_t nbytes,
    int* out_fd,
    uint64_t* out_offset) {
  auto& s = CudaAdapterState::instance();
  if (!s.has_dmabuf || !s.cu_get_dmabuf || !dev_ptr || nbytes == 0 || !out_fd) {
    return -1;
  }
  int fd = -1;
  const int rc = s.cu_get_dmabuf(
      &fd,
      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(dev_ptr)),
      nbytes,
      CudaAdapterState::kCuHandleTypeDmaBufFd,
      0ULL);
  if (rc != 0 || fd < 0) {
    return -1;
  }
  *out_fd = fd;
  if (out_offset) {
    *out_offset = 0;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 2. Apple Silicon MPS Unified Memory Adapter
// ---------------------------------------------------------------------------

#ifdef USE_MPS
int mpsSyncCallingStreamCb(int) {
  if (auto* stream = tensorplay::mps::getCurrentMPSStream()) {
    stream->synchronize(tensorplay::mps::SyncType::COMMIT_AND_WAIT);
  }
  return 0;
}
#endif

// ---------------------------------------------------------------------------
// 3. Ascend NPU CANN Runtime Adapter (dlopen("libascendcl.so"))
// ---------------------------------------------------------------------------

struct AclAdapterState {
  using SetDeviceFn = int (*)(int32_t);
  using CreateStreamFn = int (*)(void**);
  using DestroyStreamFn = int (*)(void*);
  using SyncStreamFn = int (*)(void*);
  using CreateEventFn = int (*)(void**);
  using DestroyEventFn = int (*)(void*);
  using RecordEventFn = int (*)(void*, void*);
  using SyncEventFn = int (*)(void*);
  using MemcpyAsyncFn = int (*)(void*, size_t, const void*, size_t, int, void*);
  using MallocHostFn = int (*)(void**, size_t);
  using FreeHostFn = int (*)(void*);

  // aclrtMemcpyKind: H2D = 1, D2H = 2, D2D = 3
  static constexpr int kAclH2D = 1;
  static constexpr int kAclD2H = 2;
  static constexpr int kAclD2D = 3;

  bool loaded{false};
  SetDeviceFn set_device{nullptr};
  CreateStreamFn create_stream{nullptr};
  DestroyStreamFn destroy_stream{nullptr};
  SyncStreamFn sync_stream{nullptr};
  CreateEventFn create_event{nullptr};
  DestroyEventFn destroy_event{nullptr};
  RecordEventFn record_event{nullptr};
  SyncEventFn sync_event{nullptr};
  MemcpyAsyncFn memcpy_async{nullptr};
  MallocHostFn malloc_host{nullptr};
  FreeHostFn free_host{nullptr};

  static AclAdapterState& instance() {
    static AclAdapterState st = []() {
      AclAdapterState s;
#if defined(__linux__)
      static constexpr const char* kLibs[] = {
          "libascendcl.so",
          "libascendcl.so.1",
      };
      if (void* h = dlopenFirst(kLibs, 2)) {
        s.set_device =
            reinterpret_cast<SetDeviceFn>(::dlsym(h, "aclrtSetDevice"));
        s.create_stream =
            reinterpret_cast<CreateStreamFn>(::dlsym(h, "aclrtCreateStream"));
        s.destroy_stream = reinterpret_cast<DestroyStreamFn>(
            ::dlsym(h, "aclrtDestroyStream"));
        s.sync_stream = reinterpret_cast<SyncStreamFn>(
            ::dlsym(h, "aclrtSynchronizeStream"));
        s.create_event =
            reinterpret_cast<CreateEventFn>(::dlsym(h, "aclrtCreateEvent"));
        s.destroy_event =
            reinterpret_cast<DestroyEventFn>(::dlsym(h, "aclrtDestroyEvent"));
        s.record_event =
            reinterpret_cast<RecordEventFn>(::dlsym(h, "aclrtRecordEvent"));
        s.sync_event =
            reinterpret_cast<SyncEventFn>(::dlsym(h, "aclrtSynchronizeEvent"));
        s.memcpy_async =
            reinterpret_cast<MemcpyAsyncFn>(::dlsym(h, "aclrtMemcpyAsync"));
        s.malloc_host =
            reinterpret_cast<MallocHostFn>(::dlsym(h, "aclrtMallocHost"));
        s.free_host = reinterpret_cast<FreeHostFn>(::dlsym(h, "aclrtFreeHost"));
        s.loaded = s.set_device && s.create_stream && s.destroy_stream &&
            s.sync_stream && s.create_event && s.destroy_event &&
            s.record_event && s.sync_event && s.memcpy_async;
      }
#endif
      return s;
    }();
    return st;
  }
};

int aclSetDeviceCb(int dev) {
  auto& s = AclAdapterState::instance();
  return s.loaded ? s.set_device(dev) : -1;
}
int aclSyncCallingStreamCb(int dev) {
  if (is_privateuse1_hooks_registered()) {
    get_privateuse1_hooks().synchronize(dev);
    return 0;
  }
  return 0;
}
int aclCreateStreamCb(int dev, void** out) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !out) return -1;
  if (dev >= 0) (void)s.set_device(dev);
  return s.create_stream(out);
}
int aclDestroyStreamCb(int dev, void* st) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !st) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.destroy_stream(st);
}
int aclSyncStreamCb(int dev, void* st) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !st) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.sync_stream(st);
}
int aclCreateEventCb(int dev, void** out) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !out) return -1;
  if (dev >= 0) (void)s.set_device(dev);
  return s.create_event(out);
}
int aclDestroyEventCb(int dev, void* ev) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !ev) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.destroy_event(ev);
}
int aclRecordEventCb(int dev, void* ev, void* st) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !ev) return -1;
  if (dev >= 0) (void)s.set_device(dev);
  return s.record_event(ev, st);
}
int aclSyncEventCb(int dev, void* ev) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !ev) return 0;
  if (dev >= 0) (void)s.set_device(dev);
  return s.sync_event(ev);
}
int aclD2HAsyncCb(void* dst, const void* src, size_t n, void* st) {
  auto& s = AclAdapterState::instance();
  return s.loaded ? s.memcpy_async(dst, n, src, n, AclAdapterState::kAclD2H, st)
                  : -1;
}
int aclH2DAsyncCb(void* dst, const void* src, size_t n, void* st) {
  auto& s = AclAdapterState::instance();
  return s.loaded ? s.memcpy_async(dst, n, src, n, AclAdapterState::kAclH2D, st)
                  : -1;
}
int aclD2DAsyncCb(void* dst, const void* src, size_t n, void* st) {
  auto& s = AclAdapterState::instance();
  return s.loaded ? s.memcpy_async(dst, n, src, n, AclAdapterState::kAclD2D, st)
                  : -1;
}
void* aclAllocPinnedCb(size_t n) {
  auto& s = AclAdapterState::instance();
  if (!s.loaded || !s.malloc_host || n == 0) return nullptr;
  void* ptr = nullptr;
  return (s.malloc_host(&ptr, n) == 0) ? ptr : nullptr;
}
void aclFreePinnedCb(void* p) {
  auto& s = AclAdapterState::instance();
  if (s.loaded && s.free_host && p) {
    (void)s.free_host(p);
  }
}

// ---------------------------------------------------------------------------
// 4. Generic CUDA-like Runtime Adapter Template for MUSA & ROCm/HIP/DCU
// ---------------------------------------------------------------------------

struct HipMusaRuntime {
  using SetDeviceFn = int (*)(int);
  using StreamCreateWithFlagsFn = int (*)(void**, unsigned int);
  using StreamDestroyFn = int (*)(void*);
  using StreamSyncFn = int (*)(void*);
  using EventCreateWithFlagsFn = int (*)(void**, unsigned int);
  using EventDestroyFn = int (*)(void*);
  using EventRecordFn = int (*)(void*, void*);
  using EventSyncFn = int (*)(void*);
  using MemcpyAsyncFn = int (*)(void*, const void*, size_t, int, void*);
  using HostMallocFn = int (*)(void**, size_t, unsigned int);
  using HostFreeFn = int (*)(void*);

  static constexpr unsigned int kStreamNonBlocking = 0x01u;
  static constexpr unsigned int kEventDisableTiming = 0x02u;
  static constexpr int kH2D = 1;
  static constexpr int kD2H = 2;
  static constexpr int kD2D = 3;

  bool loaded{false};
  SetDeviceFn set_device{nullptr};
  StreamCreateWithFlagsFn stream_create{nullptr};
  StreamDestroyFn stream_destroy{nullptr};
  StreamSyncFn stream_sync{nullptr};
  EventCreateWithFlagsFn event_create{nullptr};
  EventDestroyFn event_destroy{nullptr};
  EventRecordFn event_record{nullptr};
  EventSyncFn event_sync{nullptr};
  MemcpyAsyncFn memcpy_async{nullptr};
  HostMallocFn host_alloc{nullptr};
  HostFreeFn host_free{nullptr};

  bool load(
      const char* const* libs,
      size_t nlibs,
      const char* pfx,
      const char* alloc_name,
      const char* free_name) {
#if defined(__linux__)
    void* h = dlopenFirst(libs, nlibs);
    if (!h) return false;
    auto sym = [&](const char* suffix) {
      std::string name = std::string(pfx) + suffix;
      return ::dlsym(h, name.c_str());
    };
    set_device = reinterpret_cast<SetDeviceFn>(sym("SetDevice"));
    stream_create =
        reinterpret_cast<StreamCreateWithFlagsFn>(sym("StreamCreateWithFlags"));
    stream_destroy = reinterpret_cast<StreamDestroyFn>(sym("StreamDestroy"));
    stream_sync = reinterpret_cast<StreamSyncFn>(sym("StreamSynchronize"));
    event_create =
        reinterpret_cast<EventCreateWithFlagsFn>(sym("EventCreateWithFlags"));
    event_destroy = reinterpret_cast<EventDestroyFn>(sym("EventDestroy"));
    event_record = reinterpret_cast<EventRecordFn>(sym("EventRecord"));
    event_sync = reinterpret_cast<EventSyncFn>(sym("EventSynchronize"));
    memcpy_async = reinterpret_cast<MemcpyAsyncFn>(sym("MemcpyAsync"));
    host_alloc = reinterpret_cast<HostMallocFn>(::dlsym(h, alloc_name));
    host_free = reinterpret_cast<HostFreeFn>(::dlsym(h, free_name));
    loaded = set_device && stream_create && stream_destroy && stream_sync &&
        event_create && event_destroy && event_record && event_sync &&
        memcpy_async;
    return loaded;
#else
    (void)libs;
    (void)nlibs;
    (void)pfx;
    (void)alloc_name;
    (void)free_name;
    return false;
#endif
  }
};

HipMusaRuntime& musaRuntime() {
  static HipMusaRuntime rt = []() {
    HipMusaRuntime r;
    static constexpr const char* kLibs[] = {"libmusart.so", "libmusart.so.1"};
    r.load(kLibs, 2, "musa", "musaHostAlloc", "musaFreeHost");
    return r;
  }();
  return rt;
}

HipMusaRuntime& hipRuntime() {
  static HipMusaRuntime rt = []() {
    HipMusaRuntime r;
    static constexpr const char* kLibs[] = {
        "libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5", "libgalaxyhip.so"};
    r.load(kLibs, 4, "hip", "hipHostMalloc", "hipHostFree");
    return r;
  }();
  return rt;
}

#define DEFINE_HIPMUSA_CBS(PREFIX, GETTER)                                     \
  int PREFIX##SetDeviceCb(int d) {                                             \
    auto& r = GETTER();                                                        \
    return r.loaded ? r.set_device(d) : -1;                                    \
  }                                                                            \
  int PREFIX##SyncCallingCb(int d) {                                           \
    if (is_privateuse1_hooks_registered()) {                                   \
      get_privateuse1_hooks().synchronize(d);                                  \
    }                                                                          \
    return 0;                                                                  \
  }                                                                            \
  int PREFIX##CreateStreamCb(int d, void** out) {                              \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !out) return -1;                                          \
    if (d >= 0) (void)r.set_device(d);                                         \
    return r.stream_create(out, HipMusaRuntime::kStreamNonBlocking);           \
  }                                                                            \
  int PREFIX##DestroyStreamCb(int d, void* st) {                               \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !st) return 0;                                            \
    if (d >= 0) (void)r.set_device(d);                                         \
    return r.stream_destroy(st);                                               \
  }                                                                            \
  int PREFIX##SyncStreamCb(int d, void* st) {                                  \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !st) return 0;                                            \
    if (d >= 0) (void)r.set_device(d);                                         \
    return r.stream_sync(st);                                                  \
  }                                                                            \
  int PREFIX##CreateEventCb(int d, void** out) {                               \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !out) return -1;                                          \
    if (d >= 0) (void)r.set_device(d);                                         \
    return r.event_create(out, HipMusaRuntime::kEventDisableTiming);           \
  }                                                                            \
  int PREFIX##DestroyEventCb(int d, void* ev) {                                \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !ev) return 0;                                            \
    if (d >= 0) (void)r.set_device(d);                                         \
    return r.event_destroy(ev);                                                \
  }                                                                            \
  int PREFIX##RecordEventCb(int d, void* ev, void* st) {                       \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !ev) return -1;                                           \
    if (d >= 0) (void)r.set_device(d);                                         \
    return r.event_record(ev, st);                                             \
  }                                                                            \
  int PREFIX##SyncEventCb(int d, void* ev) {                                   \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !ev) return 0;                                            \
    if (d >= 0) (void)r.set_device(d);                                         \
    return r.event_sync(ev);                                                   \
  }                                                                            \
  int PREFIX##D2HCb(void* dst, const void* src, size_t n, void* st) {          \
    auto& r = GETTER();                                                        \
    return r.loaded ? r.memcpy_async(dst, src, n, HipMusaRuntime::kD2H, st)    \
                    : -1;                                                      \
  }                                                                            \
  int PREFIX##H2DCb(void* dst, const void* src, size_t n, void* st) {          \
    auto& r = GETTER();                                                        \
    return r.loaded ? r.memcpy_async(dst, src, n, HipMusaRuntime::kH2D, st)    \
                    : -1;                                                      \
  }                                                                            \
  int PREFIX##D2DCb(void* dst, const void* src, size_t n, void* st) {          \
    auto& r = GETTER();                                                        \
    return r.loaded ? r.memcpy_async(dst, src, n, HipMusaRuntime::kD2D, st)    \
                    : -1;                                                      \
  }                                                                            \
  void* PREFIX##AllocPinnedCb(size_t n) {                                      \
    auto& r = GETTER();                                                        \
    if (!r.loaded || !r.host_alloc || n == 0) return nullptr;                  \
    void* p = nullptr;                                                         \
    return (r.host_alloc(&p, n, 0u) == 0) ? p : nullptr;                       \
  }                                                                            \
  void PREFIX##FreePinnedCb(void* p) {                                         \
    auto& r = GETTER();                                                        \
    if (r.loaded && r.host_free && p) (void)r.host_free(p);                    \
  }

DEFINE_HIPMUSA_CBS(musa, musaRuntime)
DEFINE_HIPMUSA_CBS(hip, hipRuntime)

#undef DEFINE_HIPMUSA_CBS

// ---------------------------------------------------------------------------
// Global Adapter Registry
// ---------------------------------------------------------------------------

struct AdapterEntry {
  std::string family;
  std::string ccl;
  HeteroDeviceAdapterV1 vtable;
};

struct AdapterRegistry {
  std::mutex mu;
  std::once_flag init_once;
  std::unordered_map<std::string, std::unique_ptr<AdapterEntry>> entries;

  static AdapterRegistry& instance() {
    static AdapterRegistry reg;
    return reg;
  }

  void insertUnlocked(const HeteroDeviceAdapterV1& adapter) {
    if (!adapter.device_family || !adapter.device_family[0]) {
      return;
    }
    auto entry = std::make_unique<AdapterEntry>();
    entry->family = normalizeFamily(adapter.device_family);
    entry->ccl = adapter.native_ccl_backend
        ? normalizeFamily(adapter.native_ccl_backend)
        : preferredNativeCclBackend(entry->family);
    entry->vtable = adapter;
    entry->vtable.device_family = entry->family.c_str();
    entry->vtable.native_ccl_backend = entry->ccl.c_str();
    entries[entry->family] = std::move(entry);
  }
};

} // namespace

std::string preferredNativeCclBackend(const std::string& device_family) {
  const std::string fam = normalizeFamily(device_family);
  if (fam == "cuda" || fam == "metax" || fam == "rocm" || fam == "dcu") return "nccl";
  if (fam == "mps" || fam == "cpu") return "tb";
  if (fam == "npu") return "hccl";
  if (fam == "musa") return "mccl";
  if (fam == "mlu") return "cncl";
  if (fam == "gcu") return "eccl";
  return "tb";
}

void ensureBuiltinHeteroDeviceAdapters() {
  auto& reg = AdapterRegistry::instance();
  std::call_once(reg.init_once, [&]() {
    std::lock_guard<std::mutex> lock(reg.mu);

    // CPU always present (UMA direct host access).
    {
      HeteroDeviceAdapterV1 cpu{};
      cpu.abi_version = kHeteroDeviceAdapterAbiV1;
      cpu.device_family = "cpu";
      cpu.native_ccl_backend = "tb";
      cpu.capabilities =
          kHeteroDevCapUnifiedHostAccessible | kHeteroDevCapDevicePutSignal;
      reg.insertUnlocked(cpu);
    }

    // CUDA runtime adapter.
    if (CudaAdapterState::instance().loaded) {
      HeteroDeviceAdapterV1 cuda{};
      cuda.abi_version = kHeteroDeviceAdapterAbiV1;
      cuda.device_family = "cuda";
      cuda.native_ccl_backend = "nccl";
      cuda.capabilities = kHeteroDevCapAsyncDma | kHeteroDevCapGpuDirectRdma |
          kHeteroDevCapDevicePutSignal;
      if (CudaAdapterState::instance().host_alloc) {
        cuda.capabilities |= kHeteroDevCapPinnedHostAlloc;
      }
      if (CudaAdapterState::instance().has_dmabuf) {
        cuda.capabilities |= kHeteroDevCapDmaBufExport;
      }
      cuda.set_device = cudaSetDeviceCb;
      cuda.sync_calling_stream = cudaSyncCallingStreamCb;
      cuda.create_stream = cudaCreateStreamCb;
      cuda.destroy_stream = cudaDestroyStreamCb;
      cuda.sync_stream = cudaSyncStreamCb;
      cuda.create_event = cudaCreateEventCb;
      cuda.destroy_event = cudaDestroyEventCb;
      cuda.record_event = cudaRecordEventCb;
      cuda.sync_event = cudaSyncEventCb;
      cuda.memcpy_d2h_async = cudaD2HAsyncCb;
      cuda.memcpy_h2d_async = cudaH2DAsyncCb;
      cuda.memcpy_d2d_async = cudaD2DAsyncCb;
      cuda.alloc_pinned = cudaAllocPinnedCb;
      cuda.free_pinned = cudaFreePinnedCb;
      cuda.export_dmabuf_fd = cudaExportDmaBufCb;
      reg.insertUnlocked(cuda);
      // Also register under "metax" when MetaX HPCC/MACA CUDA-compatible runtime is loaded.
      HeteroDeviceAdapterV1 metax = cuda;
      metax.device_family = "metax";
      metax.native_ccl_backend = "nccl";
      reg.insertUnlocked(metax);
    }

    // Apple Silicon MPS unified-memory adapter.
#ifdef USE_MPS
    {
      HeteroDeviceAdapterV1 mps{};
      mps.abi_version = kHeteroDeviceAdapterAbiV1;
      mps.device_family = "mps";
      mps.native_ccl_backend = "tb";
      mps.capabilities =
          kHeteroDevCapUnifiedHostAccessible | kHeteroDevCapDevicePutSignal;
      mps.sync_calling_stream = mpsSyncCallingStreamCb;
      reg.insertUnlocked(mps);
    }
#endif

    // Ascend NPU CANN runtime adapter.
    if (AclAdapterState::instance().loaded) {
      HeteroDeviceAdapterV1 npu{};
      npu.abi_version = kHeteroDeviceAdapterAbiV1;
      npu.device_family = "npu";
      npu.native_ccl_backend = "hccl";
      npu.capabilities = kHeteroDevCapAsyncDma | kHeteroDevCapGpuDirectRdma;
      if (AclAdapterState::instance().malloc_host) {
        npu.capabilities |= kHeteroDevCapPinnedHostAlloc;
      }
      npu.set_device = aclSetDeviceCb;
      npu.sync_calling_stream = aclSyncCallingStreamCb;
      npu.create_stream = aclCreateStreamCb;
      npu.destroy_stream = aclDestroyStreamCb;
      npu.sync_stream = aclSyncStreamCb;
      npu.create_event = aclCreateEventCb;
      npu.destroy_event = aclDestroyEventCb;
      npu.record_event = aclRecordEventCb;
      npu.sync_event = aclSyncEventCb;
      npu.memcpy_d2h_async = aclD2HAsyncCb;
      npu.memcpy_h2d_async = aclH2DAsyncCb;
      npu.memcpy_d2d_async = aclD2DAsyncCb;
      npu.alloc_pinned = aclAllocPinnedCb;
      npu.free_pinned = aclFreePinnedCb;
      reg.insertUnlocked(npu);
    }

    // Moore Threads MUSA runtime adapter.
    if (musaRuntime().loaded) {
      HeteroDeviceAdapterV1 musa{};
      musa.abi_version = kHeteroDeviceAdapterAbiV1;
      musa.device_family = "musa";
      musa.native_ccl_backend = "mccl";
      musa.capabilities = kHeteroDevCapAsyncDma | kHeteroDevCapGpuDirectRdma;
      if (musaRuntime().host_alloc) {
        musa.capabilities |= kHeteroDevCapPinnedHostAlloc;
      }
      musa.set_device = musaSetDeviceCb;
      musa.sync_calling_stream = musaSyncCallingCb;
      musa.create_stream = musaCreateStreamCb;
      musa.destroy_stream = musaDestroyStreamCb;
      musa.sync_stream = musaSyncStreamCb;
      musa.create_event = musaCreateEventCb;
      musa.destroy_event = musaDestroyEventCb;
      musa.record_event = musaRecordEventCb;
      musa.sync_event = musaSyncEventCb;
      musa.memcpy_d2h_async = musaD2HCb;
      musa.memcpy_h2d_async = musaH2DCb;
      musa.memcpy_d2d_async = musaD2DCb;
      musa.alloc_pinned = musaAllocPinnedCb;
      musa.free_pinned = musaFreePinnedCb;
      reg.insertUnlocked(musa);
    }

    // ROCm / DCU HIP runtime adapter.
    if (hipRuntime().loaded) {
      for (const char* fam : {"rocm", "dcu"}) {
        HeteroDeviceAdapterV1 hip{};
        hip.abi_version = kHeteroDeviceAdapterAbiV1;
        hip.device_family = fam;
        hip.native_ccl_backend = "nccl";
        hip.capabilities = kHeteroDevCapAsyncDma | kHeteroDevCapGpuDirectRdma;
        if (hipRuntime().host_alloc) {
          hip.capabilities |= kHeteroDevCapPinnedHostAlloc;
        }
        hip.set_device = hipSetDeviceCb;
        hip.sync_calling_stream = hipSyncCallingCb;
        hip.create_stream = hipCreateStreamCb;
        hip.destroy_stream = hipDestroyStreamCb;
        hip.sync_stream = hipSyncStreamCb;
        hip.create_event = hipCreateEventCb;
        hip.destroy_event = hipDestroyEventCb;
        hip.record_event = hipRecordEventCb;
        hip.sync_event = hipSyncEventCb;
        hip.memcpy_d2h_async = hipD2HCb;
        hip.memcpy_h2d_async = hipH2DCb;
        hip.memcpy_d2d_async = hipD2DCb;
        hip.alloc_pinned = hipAllocPinnedCb;
        hip.free_pinned = hipFreePinnedCb;
        reg.insertUnlocked(hip);
      }
    }
  });
}

bool registerHeteroDeviceAdapter(const HeteroDeviceAdapterV1& adapter) {
  if (adapter.abi_version != kHeteroDeviceAdapterAbiV1 ||
      !adapter.device_family || !adapter.device_family[0]) {
    return false;
  }
  ensureBuiltinHeteroDeviceAdapters();
  auto& reg = AdapterRegistry::instance();
  std::lock_guard<std::mutex> lock(reg.mu);
  reg.insertUnlocked(adapter);
  return true;
}

const HeteroDeviceAdapterV1* getHeteroDeviceAdapter(
    const std::string& device_family) {
  ensureBuiltinHeteroDeviceAdapters();
  const std::string fam = normalizeFamily(device_family);
  auto& reg = AdapterRegistry::instance();
  std::lock_guard<std::mutex> lock(reg.mu);
  auto it = reg.entries.find(fam);
  return (it != reg.entries.end()) ? &it->second->vtable : nullptr;
}

const HeteroDeviceAdapterV1* getHeteroDeviceAdapterForDevice(const Device& dev) {
  const std::string fam = device_type_name(dev.type());
  return getHeteroDeviceAdapter(fam);
}

std::vector<HeteroDeviceAdapterInfo> listHeteroDeviceAdapters() {
  ensureBuiltinHeteroDeviceAdapters();
  auto& reg = AdapterRegistry::instance();
  std::lock_guard<std::mutex> lock(reg.mu);
  std::vector<HeteroDeviceAdapterInfo> out;
  out.reserve(reg.entries.size());
  for (const auto& kv : reg.entries) {
    const auto& v = kv.second->vtable;
    HeteroDeviceAdapterInfo info;
    info.device_family = kv.second->family;
    info.native_ccl_backend = kv.second->ccl;
    info.capabilities = v.capabilities;
    info.async_dma = (v.capabilities & kHeteroDevCapAsyncDma) != 0;
    info.unified_memory =
        (v.capabilities & kHeteroDevCapUnifiedHostAccessible) != 0;
    info.pinned_host_alloc =
        (v.capabilities & kHeteroDevCapPinnedHostAlloc) != 0;
    info.gpudirect_rdma = (v.capabilities & kHeteroDevCapGpuDirectRdma) != 0;
    info.dmabuf_export = (v.capabilities & kHeteroDevCapDmaBufExport) != 0;
    info.device_put_signal =
        (v.capabilities & kHeteroDevCapDevicePutSignal) != 0;
    out.push_back(std::move(info));
  }
  std::sort(
      out.begin(),
      out.end(),
      [](const HeteroDeviceAdapterInfo& a, const HeteroDeviceAdapterInfo& b) {
        return a.device_family < b.device_family;
      });
  return out;
}

} // namespace distributed
} // namespace tensorplay

extern "C" int tp_register_hetero_device_adapter_v1(
    const tensorplay::distributed::HeteroDeviceAdapterV1* adapter) {
  if (!adapter) {
    return -1;
  }
  return tensorplay::distributed::registerHeteroDeviceAdapter(*adapter) ? 0 : -1;
}
