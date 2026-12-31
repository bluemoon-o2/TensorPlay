#pragma once

// Zero-link-dependency Linux IB/RoCEv2 GPUDirect RDMA & UCX One-Sided Data Plane
// for Layer-0 `ProcessGroupHetero`.
//
// Dynamically loads `libucp.so.0` (UCX) and/or `libibverbs.so.1` (InfiniBand /
// RoCEv2 RC QPs + DMA-BUF / GPUDirect RDMA) at runtime via `dlopen` so a single
// TensorPlay wheel works on any Linux/macOS host with zero hard RDMA library
// link dependencies:
//   - UCX backend: full-mesh `ucp_ep_h` via `Store` address exchange, tag
//     send/recv (`ucp_tag_send_nbx` / `ucp_tag_recv_nbx`), and one-sided RDMA
//     `ucp_put_nbx` + `ucp_rkey_pack` / `ucp_ep_flush_nbx`.
//   - IB/RoCEv2 verbs backend: active HCA port & RoCEv2 GID discovery, per-peer
//     RC QPs (`RESET -> INIT -> RTR -> RTS` via `Store`), GPUDirect RDMA direct
//     device MR registration (`ibv_reg_dmabuf_mr` via `HeteroDeviceAdapterV1`
//     or `ibv_reg_mr` via peer-mem) with transparent host-MR fallback, two-sided
//     `IBV_WR_SEND`/`ibv_post_recv`, and chained one-sided `IBV_WR_RDMA_WRITE`
//     + `IBV_WR_RDMA_WRITE_WITH_IMM` batched KV cache put!

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Device.h>

#include "HeteroDeviceAdapter.h"
#include "store/Store.h"

namespace tensorplay {
namespace distributed {

// Remote memory descriptor exchanged between peers for one-sided KV/tensor PUT.
struct RemoteBufferDescriptor {
  uint64_t addr{0};
  uint64_t length{0};
  uint32_t rkey{0};
  uint32_t flags{0}; // bit 0 = gpudirect_device_mr, bit 1 = ucx_rkey_present
  std::vector<uint8_t> ucx_rkey_bytes;
};

struct LocalRegisteredBuffer {
  uint64_t handle_id{0};
  void* ptr{nullptr};
  size_t length{0};
  bool is_device_memory{false};
  bool gpudirect_mr{false};
  int dmabuf_fd{-1};
  void* ibv_mr{nullptr};
  void* ucp_memh{nullptr};
  RemoteBufferDescriptor desc;
};

struct RdmaDataPlaneStats {
  std::string provider{"none"}; // "ucx", "ibverbs_rc", or "none"
  std::string device_name;
  bool active{false};
  bool gpudirect_rdma_enabled{false};
  uint64_t onesided_puts{0};
  uint64_t bytes_onesided_put{0};
  uint64_t bytes_gpudirect_rdma{0};
  uint64_t registered_buffers{0};
};

class HeteroRdmaTransport {
 public:
  // Probe local host RDMA/UCX capability bitmask (bit 0 = UCX, bit 1 = active IB).
  static uint32_t probeLocalMask(const std::string& requested_provider = "auto");

  HeteroRdmaTransport(
      std::shared_ptr<Store> store,
      int rank,
      int size,
      const std::string& group_name,
      const std::string& requested_provider = "auto",
      std::chrono::milliseconds timeout = std::chrono::seconds(30),
      int64_t prenegotiated_common_mask = -1);
  ~HeteroRdmaTransport();

  HeteroRdmaTransport(const HeteroRdmaTransport&) = delete;
  HeteroRdmaTransport& operator=(const HeteroRdmaTransport&) = delete;

  bool isActive() const noexcept;
  std::string providerName() const;
  RdmaDataPlaneStats stats() const;

  // Register a host or device buffer for zero-copy RDMA / GPUDirect RDMA
  // one-sided operations. Attempts DMA-BUF (`ibv_reg_dmabuf_mr`) and direct
  // peer-mem (`ibv_reg_mr` / `ucp_mem_map`) on device memory before returning
  // whether true GPUDirect RDMA succeeded.
  uint64_t registerBuffer(
      void* ptr,
      size_t nbytes,
      const Device& dev,
      RemoteBufferDescriptor* out_desc = nullptr);
  void deregisterBuffer(uint64_t handle_id);
  bool getRegisteredDescriptor(
      uint64_t handle_id,
      RemoteBufferDescriptor* out_desc) const;

  // Two-sided ordered byte stream send/recv over UCX tag API or IB RC QP.
  bool sendBytes(int dst_rank, uint64_t tag, const void* buf, size_t nbytes);
  bool recvBytes(int src_rank, uint64_t tag, void* buf, size_t nbytes);

  // True one-sided RDMA batched PUT (`IBV_WR_RDMA_WRITE` chain + final
  // `IBV_WR_RDMA_WRITE_WITH_IMM`, or `ucp_put_nbx` + `ucp_ep_flush_nbx`) into
  // remote registered KV/tensor memory without remote CPU copy involvement.
  struct PutSegment {
    uint64_t local_handle{0};
    size_t local_offset{0};
    RemoteBufferDescriptor remote_desc;
    size_t remote_offset{0};
    size_t length{0};
  };
  bool putBatch(
      int dst_rank,
      const std::vector<PutSegment>& segments,
      uint32_t imm_tag);
  bool waitPutImm(int src_rank, uint32_t expected_imm_tag);

  void shutdown();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace distributed
} // namespace tensorplay
