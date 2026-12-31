#pragma once

// Unified Multi-Vendor Async Device DMA & Synchronization Adapter ABI
// for Layer-0 `ProcessGroupHetero`.
//
// Decouples the heterogeneous distributed engine from any single accelerator
// vendor SDK: built-in runtime `dlopen` adapters cover CUDA, Apple Silicon MPS,
// Ascend NPU (libascendcl), Moore Threads MUSA (libmusart), ROCm/DCU
// (libamdhip64), and generic PrivateUse1 hooks, while out-of-tree backends
// (MLU, GCU, custom accelerators) may register their own v1 adapter table via
// `tp_register_hetero_device_adapter_v1` or `registerHeteroDeviceAdapter`.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Device.h>

namespace tensorplay {
namespace distributed {

// Capability bitmask for `HeteroDeviceAdapterV1::capabilities`.
inline constexpr uint32_t kHeteroDevCapUnifiedHostAccessible = 1u << 0;
inline constexpr uint32_t kHeteroDevCapAsyncDma = 1u << 1;
inline constexpr uint32_t kHeteroDevCapPinnedHostAlloc = 1u << 2;
inline constexpr uint32_t kHeteroDevCapGpuDirectRdma = 1u << 3;
inline constexpr uint32_t kHeteroDevCapDmaBufExport = 1u << 4;
inline constexpr uint32_t kHeteroDevCapDevicePutSignal = 1u << 5;

inline constexpr uint32_t kHeteroDeviceAdapterAbiV1 = 1u;

// C-compatible versioned adapter table so out-of-tree accelerator plugins can
// register high-speed async DMA, pinned memory, stream/event sync, and DMA-BUF
// GPUDirect RDMA hooks across shared-library boundaries without C++ RTTI or
// compile-time SDK header dependencies.
struct HeteroDeviceAdapterV1 {
  uint32_t abi_version{kHeteroDeviceAdapterAbiV1};
  uint32_t capabilities{0};
  const char* device_family{nullptr}; // e.g. "cuda", "mps", "npu", "musa", "rocm", "dcu", "mlu", "gcu"
  const char* native_ccl_backend{nullptr}; // e.g. "nccl", "tb", "hccl", "mccl", "cncl", "eccl"

  // Device selection & calling-thread stream synchronization (returns 0 on ok).
  int (*set_device)(int device_idx){nullptr};
  int (*sync_calling_stream)(int device_idx){nullptr};

  // Dedicated non-blocking DMA stream & event lifecycle (returns 0 on ok).
  int (*create_stream)(int device_idx, void** out_stream){nullptr};
  int (*destroy_stream)(int device_idx, void* stream){nullptr};
  int (*sync_stream)(int device_idx, void* stream){nullptr};

  int (*create_event)(int device_idx, void** out_event){nullptr};
  int (*destroy_event)(int device_idx, void* event){nullptr};
  int (*record_event)(int device_idx, void* event, void* stream){nullptr};
  int (*sync_event)(int device_idx, void* event){nullptr};

  // Asynchronous device-host / host-device / device-device copies (0 on ok).
  int (*memcpy_d2h_async)(
      void* host_dst,
      const void* dev_src,
      size_t nbytes,
      void* stream){nullptr};
  int (*memcpy_h2d_async)(
      void* dev_dst,
      const void* host_src,
      size_t nbytes,
      void* stream){nullptr};
  int (*memcpy_d2d_async)(
      void* dev_dst,
      const void* dev_src,
      size_t nbytes,
      void* stream){nullptr};

  // Optional pinned host memory allocator for fast DMA staging.
  void* (*alloc_pinned)(size_t nbytes){nullptr};
  void (*free_pinned)(void* ptr){nullptr};

  // Optional DMA-BUF fd export for Linux GPUDirect RDMA (`ibv_reg_dmabuf_mr`).
  // Returns 0 on success and populates `out_fd` (caller owns & closes) and
  // `out_offset`. Returns non-zero if unsupported on this driver/kernel.
  int (*export_dmabuf_fd)(
      const void* dev_ptr,
      size_t nbytes,
      int* out_fd,
      uint64_t* out_offset){nullptr};
};

struct HeteroDeviceAdapterInfo {
  std::string device_family;
  std::string native_ccl_backend;
  uint32_t capabilities{0};
  bool async_dma{false};
  bool unified_memory{false};
  bool pinned_host_alloc{false};
  bool gpudirect_rdma{false};
  bool dmabuf_export{false};
  bool device_put_signal{false};
};

// Initialize built-in zero-link-dependency runtime adapters (idempotent).
void ensureBuiltinHeteroDeviceAdapters();

// Register or override a device adapter for `adapter.device_family`.
// Returns true on success.
bool registerHeteroDeviceAdapter(const HeteroDeviceAdapterV1& adapter);

// Lookup adapter by lowercase device family name ("cuda", "mps", "npu", ...),
// or directly by `tensorplay::Device`. Returns nullptr if unavailable.
const HeteroDeviceAdapterV1* getHeteroDeviceAdapter(
    const std::string& device_family);
const HeteroDeviceAdapterV1* getHeteroDeviceAdapterForDevice(const Device& dev);

// Resolve the preferred native intra-vendor collective backend for a device
// family ("cuda" -> "nccl", "mps" -> "tb", "npu" -> "hccl", "musa" -> "mccl",
// "mlu" -> "cncl", "gcu" -> "eccl", "rocm"/"dcu" -> "nccl", "cpu" -> "tb").
std::string preferredNativeCclBackend(const std::string& device_family);

// Inspect all currently active / registered device adapters.
std::vector<HeteroDeviceAdapterInfo> listHeteroDeviceAdapters();

} // namespace distributed
} // namespace tensorplay

extern "C" {
// Stable C entry point for out-of-tree backend shared libraries.
int tp_register_hetero_device_adapter_v1(
    const tensorplay::distributed::HeteroDeviceAdapterV1* adapter);
}
