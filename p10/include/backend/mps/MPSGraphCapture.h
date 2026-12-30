#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "Macros.h"
#include "Tensor.h"

namespace tensorplay {
namespace mps {

class MPSStream;

// Capture safety error mode for MPS command graphs.
enum class MPSCaptureErrorMode : uint32_t {
  GLOBAL = 0,        // Reject unsafe host syncs anywhere in the process
  THREAD_LOCAL = 1,  // Reject unsafe host syncs on the capturing thread
  RELAXED = 2,       // Skip host-sync capture guards
};

// Allocates a fresh process-wide graph memory pool handle token.
P10_API uint64_t graph_pool_handle();

// True if the calling thread's current MPS stream is actively capturing.
P10_API bool is_current_stream_capturing();

// True if the specified stream is currently capturing a command graph.
P10_API bool is_stream_capturing(const MPSStream* stream);

// Internal capture hooks invoked by MPSStream while capture mode is active.
void mpsCaptureGuardHostSync(void* capture_impl, const char* op_name);
void mpsCaptureCheckGlobalHostSync(const char* op_name);
void mpsCaptureResetEncoderState(void* capture_impl);
void mpsCaptureRecordBlit(void* capture_impl,
                          void* src_buffer,
                          size_t src_offset,
                          void* dst_buffer,
                          size_t dst_offset,
                          size_t length);
void mpsCaptureRecordMPSGraph(void* capture_impl,
                              void* mps_graph,
                              void* feeds,
                              void* results);

//-----------------------------------------------------------------
//  MPSCommandGraph
//
// Replayable Metal command graph supporting:
//  - Primary Metal 4 path: pre-encoded immutable MTL4CommandBuffer with
//    data-hazard barrier elision (concurrent GPU dispatch), retained
//    MTL4CommandAllocator, MTL4ArgumentTable, and MTLResidencySet on Metal 4
//    capable Apple Silicon devices.
//  - Coalesced Metal 3.2 encoder path on Apple7-9 devices or graphs
//    containing MPSGraph fallback nodes.
//  - Graph-private pool remapping of transient intermediate buffers freed
//    during capture so post-capture allocations cannot alias graph memory.
//-----------------------------------------------------------------
class P10_API MPSCommandGraph {
 public:
  MPSCommandGraph();
  ~MPSCommandGraph();

  MPSCommandGraph(const MPSCommandGraph&) = delete;
  MPSCommandGraph& operator=(const MPSCommandGraph&) = delete;

  // Begin capturing GPU work on `stream_id` (-1 = calling thread's current
  // stream). `pool_id == 0` assigns a fresh pool id; non-zero shares an
  // existing pool id across graphs.
  void capture_begin(uint64_t pool_id = 0,
                     const std::string& capture_error_mode = "global",
                     int32_t stream_id = -1);

  // End capture and compile/finalize the replayable graph executable.
  void capture_end();

  // Explicit instantiate hook (no-op once finalized at capture_end).
  void instantiate();

  // Replay the captured graph on `stream_id` (-1 = calling thread's current
  // stream).
  void replay(int32_t stream_id = -1);

  // Stage inputs onto static captured buffers via async D2D copies and replay
  // in a single native crossing.
  void stage_and_launch(const std::vector<Tensor>& static_inputs,
                        const std::vector<Tensor>& inputs,
                        int32_t stream_id = -1);

  // Release captured commands, retained Metal resources, residency set, and
  // Metal 4 allocator ring.
  void reset();

  // Opaque pool id associated with this graph.
  uint64_t pool_id() const;

  // Introspection & diagnostics.
  bool is_captured() const;
  bool is_capturing() const;
  size_t num_nodes() const;
  bool uses_metal4_replay() const;
  bool uses_preencoded_metal4() const;
  size_t num_barriers_emitted() const;
  size_t num_barriers_elided() const;
  void enable_debug_mode();
  void debug_dump(const std::string& path) const;

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

} // namespace mps
} // namespace tensorplay
