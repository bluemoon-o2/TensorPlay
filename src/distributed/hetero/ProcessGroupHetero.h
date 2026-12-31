#pragma once

// Native Layer-0 C++ Heterogeneous Distributed Engine (`ProcessGroupHetero`).
//
// Unifies cross-vendor, cross-OS distributed execution across CPU, NVIDIA CUDA,
// Apple Silicon MPS unified memory, and out-of-tree accelerators (NPU, MUSA,
// DCU, ROCm) inside a single native process group:
//   - Zero-copy fast path for CPU and Apple Silicon MPS unified memory tensors
//     (timeline-fence synchronized, zero host staging copy).
//   - Persistent multi-slot pinned host staging lanes with chunked asynchronous
//     D2H -> wire -> H2D 3-stage pipelining outside the Python GIL for discrete
//     accelerators.
//   - Built-in vectorized adaptive wire compression (`INT8_BLOCK` 128-element
//     blockwise int8+fp16-scale and `FP8_E4M3` LUT/bit codecs) with automatic
//     16 KiB link-bandwidth probing (`AUTO` selects `INT8_BLOCK` below 500 Mbps).
//   - Native disaggregated KV-cache transfer (`kvSend` / `kvRecv`).
//   - Non-blocking store-backed elastic liveness (`checkHealth` / `peerLiveness`).
//   - Zero-link-dependency runtime `dlopen` IB/RoCEv2/UCX RDMA capability probe
//     and MR registration hook on Linux datacenter hosts.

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
#include <unordered_map>
#include <vector>

#include <Tensor.h>

#include "../Types.h"
#include "HeteroDeviceAdapter.h"
#include "HeteroRdmaTransport.h"
#include "store/Store.h"

namespace tensorplay {
namespace distributed {

using Tensor = tensorplay::Tensor;

// Default chunk size (256 KiB) for async double/triple-buffered staging pipeline.
inline constexpr size_t kHeteroDefaultChunkBytes = 256 * 1024;
// Block size for INT8_BLOCK wire compression (128 elements + 1 FP16 scale).
inline constexpr size_t kHeteroInt8BlockElems = 128;
// Bandwidth threshold (Mbps) below which AUTO wire codec enables INT8_BLOCK.
inline constexpr double kHeteroAutoCompressBwThresholdMbps = 500.0;

enum class HeteroWireCodec : uint8_t {
  NONE = 0,
  INT8_BLOCK = 1,
  FP8_E4M3 = 2,
  AUTO = 3,
};

const char* wireCodecName(HeteroWireCodec codec) noexcept;
HeteroWireCodec parseWireCodec(const std::string& name);

struct HeteroOptions {
  std::chrono::milliseconds timeout{std::chrono::minutes(30)};
  std::string group_name;
  // Underlying wire transport selection: "auto", "tb", "rdma", or "tcp".
  std::string transport{"auto"};
  // Optional bind/advertise IP address (empty = auto-detect from environment).
  std::string interface_addr;
  // Chunk size for async D2H -> wire -> H2D pipelining (bytes).
  size_t chunk_bytes{kHeteroDefaultChunkBytes};
  // Wire compression codec (NONE, INT8_BLOCK, FP8_E4M3, AUTO).
  HeteroWireCodec wire_codec{HeteroWireCodec::AUTO};
  // Keep default allreduce bit-exact uncompressed unless explicitly enabled.
  bool compress_allreduce{false};
  // Prefer pinned host memory for discrete accelerator staging lanes.
  bool use_pinned_staging{true};
  // Local accelerator family label (e.g. "cuda", "mps", "cpu", "npu").
  std::string local_device;
  // Enable zero-link-dep runtime dlopen probe for IB/RoCEv2/UCX RDMA.
  bool enable_rdma_probe{true};
  // Enable automatic two-level hierarchical intra-vendor + C2C collectives.
  bool enable_hierarchical{true};
  // RDMA/UCX data-plane provider ("auto", "ibverbs", "ucx", "off").
  std::string rdma_provider{"auto"};
};

struct HeteroTopologyInfo {
  int rank{0};
  int world_size{1};
  std::string local_device;
  std::unordered_map<int, std::string> rank_devices;
  int domain_id{0};
  int num_domains{1};
  std::string domain_device;
  std::vector<int> domain_ranks;
  int domain_local_rank{0};
  int domain_leader{0};
  bool is_domain_leader{true};
  std::vector<int> leader_ranks;
  std::string preferred_intra_backend;
  bool hierarchical_active{false};
};

struct RdmaUcxCapabilities {
  bool ibverbs_loaded{false};
  bool ucx_loaded{false};
  bool available{false};
  std::string active_provider{"none"};
  std::vector<std::string> devices;
};

struct PeerHealthInfo {
  int rank{0};
  bool alive{false};
  std::string device;
  double rtt_ms{0.0};
  int64_t last_heartbeat_ms{0};
};

struct HeteroNativeStats {
  std::string active_transport;
  std::string active_codec;
  double link_rtt_ms{0.0};
  double link_bw_mbps{0.0};
  uint64_t collectives{0};
  uint64_t pipeline_chunks{0};
  uint64_t bytes_staged_d2h{0};
  uint64_t bytes_staged_h2d{0};
  uint64_t pinned_staging_hits{0};
  uint64_t bytes_wire_raw{0};
  uint64_t bytes_wire_compressed{0};
  uint64_t kv_transfers{0};
  bool rdma_ucx_available{false};
  std::vector<std::string> rdma_devices;
  // Hierarchical & RDMA/UCX data-plane telemetry.
  bool hierarchical_active{false};
  int num_vendor_domains{1};
  std::string domain_device;
  int domain_size{1};
  bool is_domain_leader{true};
  std::string rdma_data_plane_provider{"none"};
  bool gpudirect_rdma_active{false};
  uint64_t intra_collectives{0};
  uint64_t c2c_collectives{0};
  uint64_t onesided_kv_puts{0};
  uint64_t bytes_onesided_kv{0};
  uint64_t bytes_gpudirect_rdma{0};
};

// Runtime zero-link-dependency probe for Linux IB/RoCEv2 (`libibverbs.so.1`),
// UCX (`libucp.so.0`), and macOS Thunderbolt 5 RDMA (`librdma.dylib`).
RdmaUcxCapabilities probeRdmaUcxCapabilities();

class WorkHetero {
 public:
  explicit WorkHetero(std::string op_name = "", std::vector<Tensor> outputs = {});
  ~WorkHetero() = default;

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

class ProcessGroupTB;
class ProcessGroupGloo;

class ProcessGroupHetero {
 public:
  ProcessGroupHetero(
      std::shared_ptr<Store> store,
      int rank,
      int size,
      HeteroOptions options = HeteroOptions{});
  ~ProcessGroupHetero();

  ProcessGroupHetero(const ProcessGroupHetero&) = delete;
  ProcessGroupHetero& operator=(const ProcessGroupHetero&) = delete;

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
  std::string activeCodec() const;
  HeteroWireCodec wireCodec() const noexcept {
    return active_codec_.load(std::memory_order_relaxed);
  }
  void setWireCodec(HeteroWireCodec codec);
  size_t chunkBytes() const noexcept {
    return chunk_bytes_.load(std::memory_order_relaxed);
  }
  void setChunkBytes(size_t bytes);
  bool compressAllreduce() const noexcept {
    return compress_allreduce_.load(std::memory_order_relaxed);
  }
  void setCompressAllreduce(bool enable) noexcept {
    compress_allreduce_.store(enable, std::memory_order_relaxed);
  }

  HeteroNativeStats getStats() const;
  HeteroTopologyInfo topology() const;
  static RdmaUcxCapabilities probeRdmaUcxCapabilities();
  static std::vector<HeteroDeviceAdapterInfo> listDeviceAdapters();

  // ---- Native Elastic Liveness ----
  bool checkHealth(int64_t timeout_ms = 5000);
  std::unordered_map<int, PeerHealthInfo> peerLiveness(int64_t timeout_ms = 5000);

  // ---- Native Disaggregated KV-Cache Transfer (2-sided & 1-sided RDMA/UCX) ----
  uint64_t kvRegisterBuffer(
      const Tensor& tensor,
      RemoteBufferDescriptor* out_desc = nullptr);
  void kvDeregisterBuffer(uint64_t handle);
  std::shared_ptr<WorkHetero> kvSend(
      Tensor& k_cache,
      Tensor& v_cache,
      int dst,
      int tag = 0,
      HeteroWireCodec codec = HeteroWireCodec::AUTO);
  std::shared_ptr<WorkHetero> kvRecv(
      Tensor& k_cache,
      Tensor& v_cache,
      int src,
      int tag = 0);
  std::shared_ptr<WorkHetero> kvPutBatch(
      std::vector<Tensor>& src_tensors,
      int dst,
      int tag = 0,
      HeteroWireCodec codec = HeteroWireCodec::AUTO);
  std::shared_ptr<WorkHetero> kvRecvBatch(
      std::vector<Tensor>& dst_tensors,
      int src,
      int tag = 0);

  // ---- Cross-Vendor Leader-Only C2C Sub-Communicator ----
  // Invoked by hierarchical two-level execution (intra-vendor native xCCL
  // subgroup + inter-vendor C2C leader bridge). Only domain leaders participate.
  std::shared_ptr<WorkHetero> c2cAllReduce(
      std::vector<Tensor>& tensors,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> c2cBroadcast(
      std::vector<Tensor>& tensors,
      int root_domain_idx,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> c2cReduce(
      std::vector<Tensor>& tensors,
      int root_domain_idx,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> c2cAllGatherSingle(
      Tensor& output,
      Tensor& input,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> c2cBarrier(
      std::chrono::milliseconds timeout = kUnsetTimeout);

  void destroy();

  // ---- Collectives ----
  std::shared_ptr<WorkHetero> broadcast(
      std::vector<Tensor>& tensors,
      int root_rank,
      int root_tensor = 0,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> broadcast(
      std::vector<Tensor>& tensors,
      const BroadcastOptions& options) {
    return broadcast(
        tensors,
        static_cast<int>(options.rootRank),
        static_cast<int>(options.rootTensor),
        options.timeout);
  }

  std::shared_ptr<WorkHetero> allreduce(
      std::vector<Tensor>& tensors,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> allreduce(
      std::vector<Tensor>& tensors,
      const AllreduceOptions& options) {
    return allreduce(tensors, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkHetero> allreduce_coalesced(
      std::vector<Tensor>& tensors,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> allreduce_coalesced(
      std::vector<Tensor>& tensors,
      const AllreduceCoalescedOptions& options) {
    return allreduce_coalesced(tensors, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkHetero> reduce(
      std::vector<Tensor>& tensors,
      int root_rank,
      int root_tensor = 0,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> reduce(
      std::vector<Tensor>& tensors,
      const ReduceOptions& options) {
    return reduce(
        tensors,
        static_cast<int>(options.rootRank),
        static_cast<int>(options.rootTensor),
        options.reduceOp,
        options.timeout);
  }

  std::shared_ptr<WorkHetero> allgather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> allgather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      const AllgatherOptions& options) {
    return allgather(outputs, inputs, options.timeout);
  }

  std::shared_ptr<WorkHetero> all_gather_into_tensor(
      Tensor& output,
      Tensor& input,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> all_gather_into_tensor(
      Tensor& output,
      Tensor& input,
      const AllgatherOptions& options) {
    return all_gather_into_tensor(output, input, options.timeout);
  }

  std::shared_ptr<WorkHetero> all_gather_single(
      Tensor& output,
      Tensor& input,
      std::chrono::milliseconds timeout = kUnsetTimeout) {
    return all_gather_into_tensor(output, input, timeout);
  }
  std::shared_ptr<WorkHetero> all_gather_single(
      Tensor& output,
      Tensor& input,
      const AllgatherOptions& options) {
    return all_gather_into_tensor(output, input, options.timeout);
  }

  std::shared_ptr<WorkHetero> allgather_coalesced(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> allgather_coalesced(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      const AllgatherOptions& options) {
    return allgather_coalesced(outputs, inputs, options.timeout);
  }

  std::shared_ptr<WorkHetero> all_gather_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> all_gather_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      const AllgatherOptions& options) {
    return all_gather_single_coalesced(outputs, inputs, options.timeout);
  }

  std::shared_ptr<WorkHetero> gather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      int root_rank,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> gather(
      std::vector<std::vector<Tensor>>& outputs,
      std::vector<Tensor>& inputs,
      const GatherOptions& options) {
    return gather(
        outputs, inputs, static_cast<int>(options.rootRank), options.timeout);
  }

  std::shared_ptr<WorkHetero> gather_single(
      Tensor& output,
      Tensor& input,
      int root_rank,
      std::chrono::milliseconds timeout = kUnsetTimeout);

  std::shared_ptr<WorkHetero> scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      int root_rank,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      const ScatterOptions& options) {
    return scatter(
        outputs, inputs, static_cast<int>(options.rootRank), options.timeout);
  }

  std::shared_ptr<WorkHetero> reduce_scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> reduce_scatter(
      std::vector<Tensor>& outputs,
      std::vector<std::vector<Tensor>>& inputs,
      const ReduceScatterOptions& options) {
    return reduce_scatter(outputs, inputs, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkHetero> reduce_scatter_tensor(
      Tensor& output,
      Tensor& input,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> reduce_scatter_tensor(
      Tensor& output,
      Tensor& input,
      const ReduceScatterOptions& options) {
    return reduce_scatter_tensor(output, input, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkHetero> reduce_scatter_single(
      Tensor& output,
      Tensor& input,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout) {
    return reduce_scatter_tensor(output, input, op, timeout);
  }
  std::shared_ptr<WorkHetero> reduce_scatter_single(
      Tensor& output,
      Tensor& input,
      const ReduceScatterOptions& options) {
    return reduce_scatter_tensor(output, input, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkHetero> reduce_scatter_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      ReduceOp op = ReduceOp(ReduceOp::SUM),
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> reduce_scatter_single_coalesced(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      const ReduceScatterOptions& options) {
    return reduce_scatter_single_coalesced(
        outputs, inputs, options.reduceOp, options.timeout);
  }

  std::shared_ptr<WorkHetero> all_to_all_single(
      Tensor& output,
      Tensor& input,
      std::vector<int64_t> output_counts = {},
      std::vector<int64_t> input_counts = {},
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> all_to_all_single(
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

  std::shared_ptr<WorkHetero> alltoall(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> alltoall(
      std::vector<Tensor>& outputs,
      std::vector<Tensor>& inputs,
      const AllToAllOptions& options) {
    return alltoall(outputs, inputs, options.timeout);
  }

  // ---- Point-to-point ----
  std::shared_ptr<WorkHetero> send(std::vector<Tensor>& tensors, int dst, int tag);
  void sendSync(const Tensor& tensor, int dst, int tag);

  std::shared_ptr<WorkHetero> recv(std::vector<Tensor>& tensors, int src, int tag);
  int recvSync(Tensor& tensor, int src, int tag);

  std::shared_ptr<WorkHetero> recvAnysource(std::vector<Tensor>& tensors, int tag);
  int recvAnysourceSync(Tensor& tensor, int tag);

  // ---- Synchronization ----
  std::shared_ptr<WorkHetero> barrier(
      std::chrono::milliseconds timeout = kUnsetTimeout);
  std::shared_ptr<WorkHetero> barrier(const BarrierOptions& options) {
    return barrier(options.timeout);
  }
  void barrierSync(std::chrono::milliseconds timeout = kUnsetTimeout);
  void monitoredBarrier(
      std::chrono::milliseconds timeout = kUnsetTimeout,
      bool wait_all_ranks = false);

 private:
  struct StagingLane;
  struct RdmaMrContext;
  struct PeerTracker;
  struct QueueItem {
    std::shared_ptr<WorkHetero> work;
    std::function<int()> fn;
  };

  void discoverHierarchicalTopology();
  void probeLinkAndSelectCodec();
  void publishHeartbeat(bool alive);
  void collWorkerLoop();
  void p2pSendWorkerLoop();
  void p2pRecvWorkerLoop();

  std::shared_ptr<WorkHetero> enqueueColl(
      std::string op_name,
      std::vector<Tensor> outputs,
      std::function<int()> fn);
  std::shared_ptr<WorkHetero> enqueueP2PSend(
      std::string op_name,
      std::vector<Tensor> outputs,
      std::function<int()> fn);
  std::shared_ptr<WorkHetero> enqueueP2PRecv(
      std::string op_name,
      std::vector<Tensor> outputs,
      std::function<int()> fn);

  // Low-level wire adapters (delegate to ProcessGroupTB on POSIX/macOS, or
  // ProcessGroupGloo on Windows).
  void wireSendSync(const Tensor& host_tensor, int dst, int tag);
  int wireRecvSync(Tensor& host_tensor, int src, int tag);
  int wireRecvAnysourceSync(Tensor& host_tensor, int tag);
  void wireBroadcastSync(
      Tensor& host_tensor,
      int root_rank,
      std::chrono::milliseconds timeout);
  void wireAllReduceSync(
      Tensor& host_tensor,
      const ReduceOp& op,
      std::chrono::milliseconds timeout);
  void wireReduceSync(
      Tensor& host_tensor,
      int root_rank,
      const ReduceOp& op,
      std::chrono::milliseconds timeout);
  void wireAllGatherSingleSync(
      Tensor& host_out,
      Tensor& host_in,
      std::chrono::milliseconds timeout);
  void wireGatherSingleSync(
      Tensor& host_out,
      Tensor& host_in,
      int root_rank,
      std::chrono::milliseconds timeout);
  void wireScatterSync(
      Tensor& host_out,
      std::vector<Tensor>& host_ins,
      int root_rank,
      std::chrono::milliseconds timeout);
  void wireReduceScatterSingleSync(
      Tensor& host_out,
      Tensor& host_in,
      const ReduceOp& op,
      std::chrono::milliseconds timeout);
  void wireAllToAllSingleSync(
      Tensor& host_out,
      Tensor& host_in,
      const std::vector<int64_t>& output_counts,
      const std::vector<int64_t>& input_counts,
      std::chrono::milliseconds timeout);
  void wireAllToAllSync(
      std::vector<Tensor>& host_outs,
      std::vector<Tensor>& host_ins,
      std::chrono::milliseconds timeout);
  void wireBarrierSync(std::chrono::milliseconds timeout);

  // Worker-thread execution helpers (100% outside the Python GIL).
  void runAllReduceSingle(
      Tensor& tensor,
      const ReduceOp& op,
      std::chrono::milliseconds timeout,
      StagingLane& lane);
  void runBroadcastSingle(
      Tensor& tensor,
      int root_rank,
      std::chrono::milliseconds timeout,
      StagingLane& lane);
  void runP2PSendSingle(
      const Tensor& tensor,
      int dst,
      int tag,
      HeteroWireCodec codec,
      StagingLane& lane);
  int runP2PRecvSingle(
      Tensor& tensor,
      int src,
      int tag,
      bool any_source,
      StagingLane& lane);
  void runKvSendPair(
      const Tensor& k_cache,
      const Tensor& v_cache,
      int dst,
      int tag,
      HeteroWireCodec codec,
      StagingLane& lane);
  int runKvRecvPair(
      Tensor& k_cache,
      Tensor& v_cache,
      int src,
      int tag,
      StagingLane& lane);

  void runC2CAllReduceSingle(
      Tensor& tensor,
      const ReduceOp& op,
      std::chrono::milliseconds timeout,
      StagingLane& lane);
  void runC2CBroadcastSingle(
      Tensor& tensor,
      int root_domain_idx,
      std::chrono::milliseconds timeout,
      StagingLane& lane);
  void runC2CReduceSingle(
      Tensor& tensor,
      int root_domain_idx,
      const ReduceOp& op,
      std::chrono::milliseconds timeout,
      StagingLane& lane);
  void runC2CAllGatherSingle(
      Tensor& output,
      const Tensor& input,
      std::chrono::milliseconds timeout,
      StagingLane& lane);
  void runKvPutBatchList(
      const std::vector<Tensor>& src_tensors,
      int dst,
      int tag,
      HeteroWireCodec codec,
      StagingLane& lane);
  int runKvRecvBatchList(
      std::vector<Tensor>& dst_tensors,
      int src,
      int tag,
      StagingLane& lane);

  std::shared_ptr<Store> store_;
  int rank_{0};
  int size_{1};
  HeteroOptions options_;
  std::string local_device_;
  HeteroTopologyInfo topo_;

  std::atomic<uint64_t> seq_{0};
  std::atomic<bool> destroyed_{false};
  std::atomic<HeteroWireCodec> active_codec_{HeteroWireCodec::NONE};
  std::atomic<size_t> chunk_bytes_{kHeteroDefaultChunkBytes};
  std::atomic<bool> compress_allreduce_{false};
  bool use_pinned_staging_{true};

  // Wire transport backend (world + optional hierarchical intra/C2C subgroups).
#ifdef TP_USE_TB
  std::unique_ptr<ProcessGroupTB> tb_;
  std::unique_ptr<ProcessGroupTB> intra_tb_;
  std::unique_ptr<ProcessGroupTB> c2c_tb_;
#elif defined(USE_P10D_GLOO)
  std::unique_ptr<ProcessGroupGloo> gloo_;
  std::unique_ptr<ProcessGroupGloo> intra_gloo_;
  std::unique_ptr<ProcessGroupGloo> c2c_gloo_;
#endif

  // Real Linux IB/RoCEv2 GPUDirect RDMA & UCX one-sided data plane.
  std::unique_ptr<HeteroRdmaTransport> rdma_transport_;

  // Optional Linux IB/RoCEv2/UCX capability probe & MR registration hook.
  RdmaUcxCapabilities rdma_caps_;
  std::unique_ptr<RdmaMrContext> rdma_mr_;

  // Three lock-free per-worker staging lanes (no cross-lane buffer contention).
  std::unique_ptr<StagingLane> coll_lane_;
  std::unique_ptr<StagingLane> p2p_send_lane_;
  std::unique_ptr<StagingLane> p2p_recv_lane_;

  // Dedicated C++ worker threads (joined cleanly in destroy()).
  std::mutex coll_q_mutex_;
  std::condition_variable coll_q_cv_;
  std::deque<QueueItem> coll_q_;
  bool stop_coll_{false};
  std::thread coll_worker_;

  std::mutex p2p_send_q_mutex_;
  std::condition_variable p2p_send_q_cv_;
  std::deque<QueueItem> p2p_send_q_;
  bool stop_p2p_send_{false};
  std::thread p2p_send_worker_;

  std::mutex p2p_recv_q_mutex_;
  std::condition_variable p2p_recv_q_cv_;
  std::deque<QueueItem> p2p_recv_q_;
  bool stop_p2p_recv_{false};
  std::thread p2p_recv_worker_;

  // Elastic liveness state (on-demand Store heartbeats, zero teardown I/O).
  std::atomic<uint64_t> hb_seq_{0};
  std::unique_ptr<PeerTracker> peer_tracker_;

  // Link probe metrics (written once at init, read lock-free).
  double link_rtt_ms_{0.0};
  double link_bw_mbps_{0.0};

  // Atomic telemetry counters.
  std::atomic<uint64_t> stat_collectives_{0};
  std::atomic<uint64_t> stat_pipeline_chunks_{0};
  std::atomic<uint64_t> stat_bytes_staged_d2h_{0};
  std::atomic<uint64_t> stat_bytes_staged_h2d_{0};
  std::atomic<uint64_t> stat_pinned_staging_hits_{0};
  std::atomic<uint64_t> stat_bytes_wire_raw_{0};
  std::atomic<uint64_t> stat_bytes_wire_compressed_{0};
  std::atomic<uint64_t> stat_kv_transfers_{0};
  std::atomic<uint64_t> stat_intra_collectives_{0};
  std::atomic<uint64_t> stat_c2c_collectives_{0};
};

} // namespace distributed
} // namespace tensorplay
