#pragma once

// Native C++ Thunderbolt 5 RDMA & POSIX TCP process group for Apple Silicon
// MPS unified memory and POSIX hosts.
//
// Primary transport (macOS 26.2+ / Thunderbolt 5 RDMA): dynamically resolves
// `librdma.dylib` verbs via dlopen/dlsym at runtime (zero SDK link dependency),
// registers 16 KiB page-aligned unified memory regions for IBV_QPT_UC
// RDMA_WRITE_WITH_IMM (1-hop direct write < 128 KiB, up to 4-cable striping
// >= 128 KiB).
//
// Fallback transport (zero-dependency POSIX TCP-over-Thunderbolt / Ethernet /
// loopback): persistent full-mesh TCP_NODELAY sockets with 16 MiB kernel
// buffers, dedicated collective + P2P channels, simultaneous bidirectional
// full-duplex exchanges (1-hop for W=2, ring/direct for W>=3), MPSStream
// timeline-fence synchronization on unified memory data_ptr(), and FP32-
// accumulated SIMD/scalar reductions across all standard dtypes.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Tensor.h>

#include "../Types.h"
#include "store/Store.h"

namespace tensorplay {
namespace distributed {

using Tensor = tensorplay::Tensor;

// Apple Silicon unified memory page size (16 KiB) for zero-copy MR registration.
inline constexpr size_t kTBApplePageSize = 16 * 1024;
// Threshold separating 1-hop decode writes (<128 KiB) from multi-cable TB5
// striping (>=128 KiB).
inline constexpr size_t kTBRdmaStripeThresholdBytes = 128 * 1024;
// Maximum Thunderbolt 5 RDMA links striped simultaneously (4 x 80 Gbps).
inline constexpr int kTBMaxStripes = 4;

struct TBOptions {
  std::chrono::milliseconds timeout{std::chrono::minutes(30)};
  std::string group_name;
  // Transport selection: "auto" (RDMA when active, else TCP), "rdma", or "tcp".
  std::string transport{"auto"};
  // Optional bind/advertise IP address (empty = auto-detect from MASTER_ADDR).
  std::string interface_addr;
  int num_stripes{kTBMaxStripes};
};

struct TBTransportStats {
  std::string active_transport;
  uint64_t all_reduces{0};
  uint64_t p2p_sends{0};
  uint64_t p2p_recvs{0};
  uint64_t bytes_sent{0};
  uint64_t bytes_received{0};
  uint64_t rdma_direct_ops{0};
  uint64_t striped_ops{0};
};

class WorkTB {
 public:
  explicit WorkTB(std::string op_name = "", std::vector<Tensor> outputs = {});
  ~WorkTB() = default;

  bool wait(int64_t timeout_ms = -1);
  bool is_completed() const;
  void abort();
  int source_rank() const;
  const std::string& op_name() const {
    return op_name_;
  }
  std::vector<Tensor> result() const {
    return outputs_;
  }

  void finish(int source_rank = -1);
  void finishWithError(std::exception_ptr eptr);

 private:
  std::string op_name_;
  std::vector<Tensor> outputs_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool completed_{false};
  std::atomic<bool> completed_fast_{false};
  std::atomic<bool> has_error_{false};
  int source_rank_{-1};
  std::exception_ptr exception_;
};

class ProcessGroupTB {
 public:
  ProcessGroupTB(
      std::shared_ptr<Store> store,
      int rank,
      int size,
      TBOptions options = TBOptions{});
  ~ProcessGroupTB();

  ProcessGroupTB(const ProcessGroupTB&) = delete;
  ProcessGroupTB& operator=(const ProcessGroupTB&) = delete;

  int getRank() const noexcept {
    return rank_;
  }
  int getSize() const noexcept {
    return size_;
  }
  const std::string& groupName() const noexcept {
    return options_.group_name;
  }
  void setTimeout(std::chrono::milliseconds timeout);
  uint64_t getSequenceNumberForGroup() const noexcept {
    return seq_.load(std::memory_order_relaxed);
  }
  std::string activeTransport() const;
  bool rdmaAvailable() const;
  std::vector<std::string> rdmaDeviceNames() const;
  TBTransportStats getStats() const;

  // Static Thunderbolt 5 RDMA probe & alignment helpers (native Layer 0).
  static bool isRdmaRuntimeAvailable();
  static std::vector<std::string> probeRdmaDeviceNames();
  static size_t pageAlignedSize(size_t nbytes);
  static int selectStripeCount(size_t nbytes, int available_links);

  void destroy();

  // ---- Collectives ----
  std::shared_ptr<WorkTB> broadcast(
      std::vector<Tensor>& tensors,
      int root_rank,
      int root_tensor = 0,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> broadcast(
      std::vector<Tensor>& tensors,
      const BroadcastOptions& options) {
    return broadcast(
        tensors,
        static_cast<int>(options.rootRank),
        static_cast<int>(options.rootTensor),
        options.timeout);
  }

  std::shared_ptr<WorkTB> allreduce(
      std::vector<Tensor>& tensors,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> allreduce(
      std::vector<Tensor>& tensors,
      const AllreduceOptions& options) {
    return allreduce(tensors, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkTB> allreduce_coalesced(
      std::vector<Tensor>& tensors,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> allreduce_coalesced(
      std::vector<Tensor>& tensors,
      const AllreduceCoalescedOptions& options) {
    return allreduce_coalesced(tensors, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkTB> reduce(
      std::vector<Tensor>& tensors,
      int root_rank,
      int root_tensor = 0,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> reduce(
      std::vector<Tensor>& tensors,
      const ReduceOptions& options) {
    return reduce(
        tensors,
        static_cast<int>(options.rootRank),
        static_cast<int>(options.rootTensor),
        options.reduceOp,
        options.timeout);
  }

  std::shared_ptr<WorkTB> allgather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> allgather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      const AllgatherOptions& options) {
    return allgather(outputs, inputs, options.timeout);
  }

  std::shared_ptr<WorkTB> all_gather_into_tensor(
      Tensor& output,
      Tensor& input,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> all_gather_into_tensor(
      Tensor& output,
      Tensor& input,
      const AllgatherOptions& options) {
    return all_gather_into_tensor(output, input, options.timeout);
  }

  std::shared_ptr<WorkTB> all_gather_single(
      Tensor& output,
      Tensor& input,
      std::chrono::milliseconds timeout = kUnsetTimeout) {
    return all_gather_into_tensor(output, input, timeout);
  }
  std::shared_ptr<WorkTB> all_gather_single(
      Tensor& output,
      Tensor& input,
      const AllgatherOptions& options) {
    return all_gather_into_tensor(output, input, options.timeout);
  }

  std::shared_ptr<WorkTB> allgather_coalesced(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> allgather_coalesced(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      const AllgatherOptions& options) {
    return allgather_coalesced(outputs, inputs, options.timeout);
  }

  std::shared_ptr<WorkTB> all_gather_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> all_gather_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      const AllgatherOptions& options) {
    return all_gather_single_coalesced(outputs, inputs, options.timeout);
  }

  std::shared_ptr<WorkTB> gather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      int root_rank,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> gather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      const GatherOptions& options) {
    return gather(outputs, inputs, static_cast<int>(options.rootRank), options.timeout);
  }

  std::shared_ptr<WorkTB> gather_single(
      Tensor& output,
      Tensor& input,
      int root_rank,
      std::chrono::milliseconds timeout = kUnsetTimeout);

  std::shared_ptr<WorkTB> scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      int root_rank,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      const ScatterOptions& options) {
    return scatter(outputs, inputs, static_cast<int>(options.rootRank), options.timeout);
  }

  std::shared_ptr<WorkTB> reduce_scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> reduce_scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      const ReduceScatterOptions& options) {
    return reduce_scatter(outputs, inputs, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkTB> reduce_scatter_tensor(
      Tensor& output,
      Tensor& input,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> reduce_scatter_tensor(
      Tensor& output,
      Tensor& input,
      const ReduceScatterOptions& options) {
    return reduce_scatter_tensor(output, input, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkTB> reduce_scatter_single(
      Tensor& output,
      Tensor& input,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout) {
    return reduce_scatter_tensor(output, input, op, timeout);
  }
  std::shared_ptr<WorkTB> reduce_scatter_single(
      Tensor& output,
      Tensor& input,
      const ReduceScatterOptions& options) {
    return reduce_scatter_tensor(output, input, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkTB> reduce_scatter_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> reduce_scatter_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      const ReduceScatterOptions& options) {
    return reduce_scatter_single_coalesced(
        outputs, inputs, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkTB> all_to_all_single(
      Tensor& output,
      Tensor& input,
      std::vector<int64_t> output_counts = {},
      std::vector<int64_t> input_counts = {},
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> all_to_all_single(
      Tensor& output,
      Tensor& input,
      std::vector<int64_t> output_counts,
      std::vector<int64_t> input_counts,
      const AllToAllOptions& options) {
    return all_to_all_single(
        output,
        input,
        std::move(output_counts),
        std::move(input_counts),
        options.timeout);
  }

  std::shared_ptr<WorkTB> alltoall(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> alltoall(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      const AllToAllOptions& options) {
    return alltoall(outputs, inputs, options.timeout);
  }

  // ---- Point-to-point ----
  std::shared_ptr<WorkTB> send(std::vector<Tensor>& tensors, int dst, int tag);
  void sendSync(const Tensor& tensor, int dst, int tag);

  std::shared_ptr<WorkTB> recv(std::vector<Tensor>& tensors, int src, int tag);
  int recvSync(Tensor& tensor, int src, int tag);

  std::shared_ptr<WorkTB> recvAnysource(std::vector<Tensor>& tensors, int tag);
  int recvAnysourceSync(Tensor& tensor, int tag);

  // ---- Synchronization ----
  std::shared_ptr<WorkTB> barrier(
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkTB> barrier(const BarrierOptions& options) {
    return barrier(options.timeout);
  }
  void barrierSync(std::chrono::milliseconds timeout = kUnsetTimeout);
  void monitoredBarrier(
      std::chrono::milliseconds timeout = kUnsetTimeout,
      bool wait_all_ranks = false);

 private:
  struct RdmaState;
  struct PendingP2PMessage {
    int src_rank{-1};
    uint32_t tag{0};
    std::vector<uint8_t> payload;
  };
  struct QueueItem {
    std::shared_ptr<WorkTB> work;
    std::function<int()> fn;
  };

  void establishMesh();
  void workerLoop();
  void p2pSendLoop();
  void p2pRecvLoop();
  std::shared_ptr<WorkTB> enqueue(
      std::string op_name,
      std::vector<Tensor> outputs,
      std::function<int()> fn);
  std::shared_ptr<WorkTB> enqueueP2PSend(
      std::string op_name,
      std::vector<Tensor> outputs,
      std::function<int()> fn);
  std::shared_ptr<WorkTB> enqueueP2PRecv(
      std::string op_name,
      std::vector<Tensor> outputs,
      std::function<int()> fn);

  // Low-level transport primitives (RDMA fast path when active, non-blocking
  // full-duplex POSIX TCP with adaptive spin-poll fallback).
  void sendAllColl(int peer, const void* data, size_t nbytes);
  void recvAllColl(int peer, void* data, size_t nbytes);
  void sendRecvRingColl(
      int send_peer,
      const void* send_buf,
      size_t send_bytes,
      int recv_peer,
      void* recv_buf,
      size_t recv_bytes);
  void exchangeColl(
      int peer,
      const void* send_buf,
      size_t send_bytes,
      void* recv_buf,
      size_t recv_bytes);
  void exchangeManyColl(
      const std::vector<int>& peers,
      const std::vector<const void*>& send_bufs,
      const std::vector<size_t>& send_bytes,
      const std::vector<void*>& recv_bufs,
      const std::vector<size_t>& recv_bytes);

  void sendP2PImpl(int dst, uint32_t tag, const void* data, size_t nbytes);
  int recvP2PImpl(int src, uint32_t tag, void* data, size_t nbytes);

  // Collective kernel implementations (invoked on worker thread).
  void doAllReduce(Tensor& tensor, const ReduceOp& op);
  void doBroadcast(Tensor& tensor, int root_rank);
  void doReduce(Tensor& tensor, int root_rank, const ReduceOp& op);
  void doAllGatherIntoTensor(Tensor& output, const Tensor& input);
  void doGatherSingle(Tensor& output, const Tensor& input, int root_rank);
  void doScatter(
      Tensor& output,
      const std::vector<Tensor>& inputs,
      int root_rank);
  void doReduceScatterTensor(
      Tensor& output,
      const Tensor& input,
      const ReduceOp& op);
  void doAllToAllSingle(
      Tensor& output,
      const Tensor& input,
      const std::vector<int64_t>& output_counts,
      const std::vector<int64_t>& input_counts);
  void doAllToAll(
      std::vector<Tensor>& outputs,
      const std::vector<Tensor>& inputs);
  void doBarrier();

  std::shared_ptr<Store> store_;
  int rank_{0};
  int size_{1};
  TBOptions options_;

  std::atomic<uint64_t> seq_{0};
  std::atomic<bool> destroyed_{false};

  // Full-mesh persistent non-blocking POSIX TCP sockets:
  // channel 0 = collectives, channel 1 = P2P.
  std::vector<int> coll_fds_;
  std::vector<int> p2p_fds_;

  // Optional Thunderbolt 5 RDMA context (nullptr when unavailable / TCP mode).
  std::unique_ptr<RdmaState> rdma_;

  // Reusable worker-owned scratch arenas (zero per-call heap churn).
  std::vector<uint8_t> scratch_recv_;
  std::vector<uint8_t> scratch_mesh_;
  std::vector<float> scratch_fp32_;

  // Ordered collective worker thread + dedicated async P2P send/recv workers
  // (joined cleanly in destroy() with zero detached threads).
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<QueueItem> queue_;
  std::atomic<bool> queue_has_work_{false};
  bool stop_{false};
  std::thread worker_;

  std::mutex p2p_send_q_mutex_;
  std::condition_variable p2p_send_q_cv_;
  std::deque<QueueItem> p2p_send_q_;
  std::thread p2p_send_worker_;

  std::mutex p2p_recv_q_mutex_;
  std::condition_variable p2p_recv_q_cv_;
  std::deque<QueueItem> p2p_recv_q_;
  std::thread p2p_recv_worker_;

  // P2P framing & unexpected-message buffer.
  std::mutex p2p_send_mutex_;
  std::mutex p2p_recv_mutex_;
  std::deque<PendingP2PMessage> unexpected_p2p_;

  // Telemetry counters (atomic for lock-free reads).
  std::atomic<uint64_t> stat_all_reduces_{0};
  std::atomic<uint64_t> stat_p2p_sends_{0};
  std::atomic<uint64_t> stat_p2p_recvs_{0};
  std::atomic<uint64_t> stat_bytes_sent_{0};
  std::atomic<uint64_t> stat_bytes_received_{0};
  std::atomic<uint64_t> stat_rdma_direct_ops_{0};
  std::atomic<uint64_t> stat_striped_ops_{0};
  std::atomic<uint64_t> mon_barrier_seq_{0};
};

} // namespace distributed
} // namespace tensorplay
