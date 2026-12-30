#include "backend/mps/MPSGraphCapture.h"

#include "Exception.h"
#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSGraphBridge.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"

#include <objc/runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tensorplay {
namespace mps {

namespace {

constexpr size_t kMaxComputeBufferSlots = 31;
constexpr size_t kMaxThreadgroupSlots = 32;
constexpr size_t kGraphMTL4AllocatorSlots = 8;

// Compiler-verified per-slot buffer access bitmasks (bits 0..30) extracted via
// MTLComputePipelineReflection for bundled compute pipelines. Any pipeline
// without reflection falls back conservatively to read+write on all bound
// buffer slots so hazard analysis is always 100% sound.
struct SlotAccessMask {
  uint32_t read_mask = 0;
  uint32_t write_mask = 0;
  bool known = false;
};

SlotAccessMask reflectFunctionAccess(id<MTLDevice> dev, id<MTLFunction> func) {
  SlotAccessMask mask;
  if (!dev || !func) {
    return mask;
  }
  MTLComputePipelineDescriptor* desc =
      [[MTLComputePipelineDescriptor alloc] init];
  desc.computeFunction = func;
  MTLAutoreleasedComputePipelineReflection refl = nil;
  NSError* err = nil;
  id<MTLComputePipelineState> tmp_pso =
      [dev newComputePipelineStateWithDescriptor:desc
                                         options:MTLPipelineOptionArgumentInfo
                                      reflection:&refl
                                           error:&err];
  [desc release];
  if (!tmp_pso || !refl) {
    [tmp_pso release];
    return mask;
  }
  if (@available(macOS 13.0, *)) {
    if ([refl respondsToSelector:@selector(bindings)]) {
      NSArray<id<MTLBinding>>* bindings = [refl bindings];
      for (id<MTLBinding> b in bindings) {
        if ([b type] != MTLBindingTypeBuffer) {
          continue;
        }
        const NSUInteger idx = [b index];
        if (idx >= kMaxComputeBufferSlots) {
          continue;
        }
        const uint32_t bit = 1u << static_cast<uint32_t>(idx);
        const MTLBindingAccess access = [b access];
        if (access == MTLBindingAccessReadOnly) {
          mask.read_mask |= bit;
        } else if (access == MTLBindingAccessWriteOnly) {
          mask.write_mask |= bit;
        } else {
          mask.read_mask |= bit;
          mask.write_mask |= bit;
        }
      }
      mask.known = true;
    }
  }
  [tmp_pso release];
  return mask;
}

class PsoAccessCache {
 public:
  static PsoAccessCache& instance() {
    static auto* inst = new PsoAccessCache();
    return *inst;
  }

  void registerMask(id<MTLComputePipelineState> pso,
                    uint32_t read_mask,
                    uint32_t write_mask) {
    if (!pso) {
      return;
    }
    SlotAccessMask mask;
    mask.read_mask = read_mask;
    mask.write_mask = write_mask;
    mask.known = true;
    std::lock_guard<std::mutex> lock(mu_);
    cache_[(__bridge void*)pso] = mask;
  }

  SlotAccessMask lookupCached(id<MTLComputePipelineState> pso) {
    if (!pso) {
      return {};
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = cache_.find((__bridge void*)pso);
    return (it != cache_.end()) ? it->second : SlotAccessMask{};
  }

  // Returns cached compiler-verified read/write masks for `pso`, probing only
  // hot concurrent bundled LLM kernel candidates matching `dispatch_kind`,
  // `tg_width`, `slot_count`, and `bytes_mask` on cache misses.
  SlotAccessMask lookupOrResolve(id<MTLDevice> dev,
                                 id<MTLComputePipelineState> pso,
                                 uint8_t dispatch_kind_raw,
                                 uint32_t tg_width,
                                 uint32_t slot_count,
                                 uint32_t bytes_mask) {
    if (!pso) {
      return {};
    }
    void* key = (__bridge void*)pso;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = cache_.find(key);
      if (it != cache_.end()) {
        return it->second;
      }
    }

    SlotAccessMask resolved;
    @autoreleasepool {
      auto& lib = MetalShaderLibrary::getBundledLibrary();
      auto try_name = [&](const std::string& fname) -> bool {
        if (!lib.hasFunction(fname)) {
          return false;
        }
        id<MTLComputePipelineState> cand = lib.getPipelineStateForFunc(fname);
        if (cand != pso) {
          return false;
        }
        id<MTLFunction> func = lib.getFunction(fname);
        if (func) {
          resolved = reflectFunctionAccess(dev, func);
          [func release];
        }
        return resolved.known;
      };

      static constexpr const char* kDTypes[3] = {"bfloat", "half", "float"};
      const bool is_tg_dispatch = (dispatch_kind_raw == 1u);  // kThreadgroups
      const bool is_threads_dispatch = (dispatch_kind_raw == 0u);  // kThreads
      bool matched = false;

      if (is_tg_dispatch) {
        // 1. Check tiny RMSNorm vec16 family FIRST (5 slots, slot 4 bytes)
        //    and fused add+RMSNorm family (6 slots, slot 5 bytes) so
        //    tg_width=256 RMSNorm hits immediately without probing GEMV.
        if (!matched && slot_count == 5u && bytes_mask == (1u << 4u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("rms_norm_vec16_") + dt)) {
              matched = true;
              break;
            }
          }
        }
        if (!matched && slot_count == 6u && bytes_mask == (1u << 5u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("fused_add_rms_norm_vec16_") + dt) ||
                try_name(std::string("fused_add_rms_norm_") + dt) ||
                try_name(std::string("fused_add_rms_norm_looped_") + dt)) {
              matched = true;
              break;
            }
          }
        }

        // 2. Exact instantiated decode GEMV & Thin-M NAX families (5 slots,
        //    slot 4 bytes), strictly partitioned by tg_width.
        if (!matched && slot_count == 5u && bytes_mask == (1u << 4u)) {
          if (tg_width == 512u) {
            // gemv_nn NSIMD=16: only m1, al, kq in {8, 4}.
            for (const char* dt : kDTypes) {
              for (const char* kq : {"8", "4"}) {
                for (const char* bi : {"none", "bias"}) {
                  if (try_name(std::string("gemv_nn_") + dt + "_16_" + kq +
                               "_m1_al_" + bi)) {
                    matched = true;
                    break;
                  }
                }
                if (matched) break;
              }
              if (matched) break;
            }
          } else if (tg_width == 256u) {
            // gemv_nn NSIMD=8 (kq=4), gemv_nt NSIMD=8 (r4/r2), and
            // gemv_nt_sk NSIMD=8 (r4/r2/r1).
            for (const char* dt : kDTypes) {
              for (const char* nr : {"4", "2"}) {
                for (const char* al : {"al", "un"}) {
                  for (const char* bi : {"none", "bias"}) {
                    if (try_name(std::string("gemv_nt_") + dt + "_8_r" + nr +
                                 "_m1_" + al + "_" + bi)) {
                      matched = true;
                      break;
                    }
                  }
                  if (matched) break;
                }
                if (matched) break;
              }
              if (matched) break;
              for (const char* nr : {"4", "2", "1"}) {
                for (const char* al : {"al", "un"}) {
                  for (const char* bi : {"none", "bias"}) {
                    if (try_name(std::string("gemv_nt_sk_") + dt + "_8_r" + nr +
                                 "_" + al + "_" + bi)) {
                      matched = true;
                      break;
                    }
                  }
                  if (matched) break;
                }
                if (matched) break;
              }
              if (matched) break;
              for (const char* mt : {"1", "4"}) {
                for (const char* al : {"al", "un"}) {
                  for (const char* bi : {"none", "bias"}) {
                    if (try_name(std::string("gemv_nn_") + dt + "_8_4_m" + mt +
                                 "_" + al + "_" + bi)) {
                      matched = true;
                      break;
                    }
                  }
                  if (matched) break;
                }
                if (matched) break;
              }
              if (matched) break;
            }
          } else if (tg_width == 128u) {
            // gemv_nt NSIMD=4, gemv_nt_sk NSIMD=4 (r4/r2), and gemm_thin_mpp.
            for (const char* dt : kDTypes) {
              for (const char* al : {"al", "un"}) {
                for (const char* bi : {"none", "bias"}) {
                  if (try_name(std::string("gemv_nt_sk_") + dt + "_4_r4_" + al +
                               "_" + bi) ||
                      try_name(std::string("gemv_nt_sk_") + dt + "_4_r2_" + al +
                               "_" + bi) ||
                      try_name(std::string("gemv_nt_") + dt + "_4_r4_m1_" + al +
                               "_" + bi) ||
                      try_name(std::string("gemv_nt_") + dt + "_4_r1_m1_" + al +
                               "_" + bi) ||
                      try_name(std::string("gemv_nt_") + dt + "_4_r4_m4_" + al +
                               "_" + bi)) {
                    matched = true;
                    break;
                  }
                }
                if (matched) break;
              }
              if (matched) break;
            }
            if (!matched) {
              for (const char* dt : {"bfloat", "half"}) {
                for (const char* tag : {"nn", "nt"}) {
                  for (const char* cfg : {"s11_k4", "s12_k2"}) {
                    for (const char* bi : {"none", "bias"}) {
                      if (try_name(std::string("gemm_thin_mpp_") + dt + "_" +
                                   tag + "_m32_n32_" + cfg + "_" + bi)) {
                        matched = true;
                        break;
                      }
                    }
                    if (matched) break;
                  }
                  if (matched) break;
                }
                if (matched) break;
              }
            }
          }
        }

        // 3. Exact instantiated MPP GEMM (4 slots, slot 3 bytes) & AddMM
        //    (5 slots, slot 4 bytes), restricted to valid (tile, nsg) pairs.
        const bool is_gemm_sig =
            (slot_count == 4u && bytes_mask == (1u << 3u));
        const bool is_addmm_sig =
            (slot_count == 5u && bytes_mask == (1u << 4u));
        if (!matched && (is_gemm_sig || is_addmm_sig) &&
            (tg_width == 64u || tg_width == 128u || tg_width == 256u)) {
          const std::string pfx = is_gemm_sig ? "gemm_mpp_" : "addmm_mpp_";
          auto try_mpp = [&](const char* dt, const char* tile_nsg,
                             bool has_tn, bool has_tt) -> bool {
            if (try_name(pfx + dt + "_nn_" + tile_nsg) ||
                try_name(pfx + dt + "_nt_" + tile_nsg)) {
              return true;
            }
            if (is_gemm_sig && has_tn &&
                try_name(pfx + dt + "_tn_" + tile_nsg)) {
              return true;
            }
            if (is_gemm_sig && has_tt &&
                try_name(pfx + dt + "_tt_" + tile_nsg)) {
              return true;
            }
            return false;
          };
          for (const char* dt : kDTypes) {
            if (tg_width == 256u) {
              if (try_mpp(dt, "128_64_8", true, false) ||
                  try_mpp(dt, "64_128_8", true, false) ||
                  try_mpp(dt, "128_128_8", false, false)) {
                matched = true;
                break;
              }
            } else if (tg_width == 128u) {
              if (try_mpp(dt, "64_128_4", true, false) ||
                  try_mpp(dt, "64_64_4", true, true)) {
                matched = true;
                break;
              }
            } else if (tg_width == 64u) {
              if (try_mpp(dt, "32_32_2", false, false)) {
                matched = true;
                break;
              }
            }
          }
        }

        // 4. Scalar RMSNorm / LayerNorm / W4A16.
        if (!matched && slot_count == 7u &&
            bytes_mask == ((1u << 4u) | (1u << 5u) | (1u << 6u))) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("rms_norm_") + dt) ||
                try_name(std::string("rms_norm_looped_") + dt)) {
              matched = true;
              break;
            }
          }
        }
        if (!matched && slot_count == 7u && bytes_mask == (1u << 6u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("layer_norm_fwd_vec16_") + dt) ||
                try_name(std::string("layer_norm_fwd_fast_") + dt) ||
                try_name(std::string("layer_norm_fwd_looped_") + dt)) {
              matched = true;
              break;
            }
          }
        }
        if (!matched && slot_count == 7u && bytes_mask == (1u << 6u)) {
          if (tg_width == 64u) {
            for (const char* dt : kDTypes) {
              if (try_name(std::string("w4a16_gemv_1_fast_") + dt) ||
                  try_name(std::string("w4a16_gemv_1_") + dt) ||
                  try_name(std::string("w4a16_gemv_4_") + dt) ||
                  try_name(std::string("w4a16_gemv_8_") + dt)) {
                matched = true;
                break;
              }
            }
          } else if (tg_width == 128u || tg_width == 256u) {
            for (const char* dt : kDTypes) {
              if (try_name(std::string("w4a16_gemm_nax_staged_128_64_") + dt) ||
                  try_name(std::string("w4a16_gemm_nax_staged_64_64_") + dt) ||
                  try_name(std::string("w4a16_gemm_mpp_128_64_") + dt) ||
                  try_name(std::string("w4a16_gemm_mpp_64_64_") + dt) ||
                  try_name(std::string("w4a16_gemm_mpp_32_64_") + dt) ||
                  try_name(std::string("w4a16_gemm_") + dt)) {
                matched = true;
                break;
              }
            }
          }
        }
        // 5. Split argmax/argmin reduction (4 slots, slot 3 bytes).
        if (!matched && slot_count == 4u && bytes_mask == (1u << 3u)) {
          if (tg_width == 256u) {
            for (const char* dt : kDTypes) {
              if (try_name(std::string("argmax_split_part_") + dt) ||
                  try_name(std::string("argmin_split_part_") + dt)) {
                matched = true;
                break;
              }
            }
          } else if (tg_width == 128u) {
            if (try_name("argmax_split_final") ||
                try_name("argmin_split_final")) {
              matched = true;
            }
          }
        }
        // 6. Paged / decode attention kernels (read-only Q/K/V/tables, write O).
        if (!matched && slot_count == 9u && bytes_mask == (1u << 8u) &&
            (tg_width == 128u || tg_width == 256u || tg_width == 512u ||
             tg_width == 1024u)) {
          for (const char* dt : kDTypes) {
            if (tg_width == 1024u || tg_width == 512u) {
              const char* bn_tag = (tg_width == 1024u) ? "_bn32" : "_bn16";
              for (const char* d_tag : {"128", "64", "96"}) {
                if (try_name(std::string("paged_attention_1pass_wide_") + dt +
                             "_d" + d_tag + bn_tag)) {
                  matched = true;
                  break;
                }
              }
            }
            if (!matched &&
                try_name(std::string("paged_attention_1pass_") + dt)) {
              matched = true;
            }
            if (matched) break;
          }
        }
        if (!matched && slot_count == 5u && bytes_mask == (1u << 4u) &&
            (tg_width == 128u || tg_width == 256u || tg_width == 512u ||
             tg_width == 1024u)) {
          for (const char* dt : kDTypes) {
            for (const char* d_tag : {"128", "64", "96"}) {
              if (try_name(std::string("sdpa_decode_1pass_wide_") + dt + "_d" +
                           d_tag + "_bn32") ||
                  try_name(std::string("sdpa_decode_1pass_wide_") + dt + "_d" +
                           d_tag + "_bn16")) {
                matched = true;
                break;
              }
            }
            if (matched) break;
          }
        }
      } else if (is_threads_dispatch) {
        // 5. Hot concurrent RoPE NeoX (single & fused Q+K sharing cos/sin).
        if (!matched && slot_count == 5u && bytes_mask == (1u << 4u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("fused_rope_neox_3d8_") + dt + "_" + dt) ||
                try_name(std::string("fused_rope_neox_3d4_") + dt + "_" + dt) ||
                try_name(std::string("fused_rope_neox_3d8_") + dt + "_float") ||
                try_name(std::string("fused_rope_neox_3d4_") + dt + "_float") ||
                try_name(std::string("fused_rope_neox_") + dt + "_" + dt) ||
                try_name(std::string("fused_rope_neox_") + dt + "_float")) {
              matched = true;
              break;
            }
          }
        }
        if (!matched && slot_count == 7u && bytes_mask == (1u << 6u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("fused_rope_neox_qk_3d8_") + dt + "_" + dt) ||
                try_name(std::string("fused_rope_neox_qk_3d4_") + dt + "_" + dt) ||
                try_name(std::string("fused_rope_neox_qk_3d8_") + dt + "_float") ||
                try_name(std::string("fused_rope_neox_qk_3d4_") + dt + "_float") ||
                try_name(std::string("fused_rope_neox_qk_") + dt + "_" + dt) ||
                try_name(std::string("fused_rope_neox_qk_") + dt + "_float")) {
              matched = true;
              break;
            }
          }
        }
        // 6. Hot concurrent indexing (7 slots: 0..2 buffers, 3..5 bytes, 6 err).
        if (!matched && slot_count == 7u &&
            bytes_mask == ((1u << 3u) | (1u << 4u) | (1u << 5u))) {
          if (try_name("index_select_vec16_long") ||
              try_name("index_select_vec8_long") ||
              try_name("index_select_vec4_long") ||
              try_name("index_copy_vec16_long") ||
              try_name("index_copy_vec8_long") ||
              try_name("index_copy_vec4_long")) {
            matched = true;
          }
          if (!matched) {
            for (const char* dt : {"bfloat", "half", "float", "long", "int"}) {
              if (try_name(std::string("index_select_dense_") + dt + "_long") ||
                  try_name(std::string("index_copy_dense_") + dt + "_long")) {
                matched = true;
                break;
              }
            }
          }
        }
        // 7. Embedding (6 slots: 0..2 buffers, 3..4 bytes, 5 err) & KV update
        //    (6 slots: 0..4 buffers, 5 bytes).
        if (!matched && slot_count == 6u &&
            bytes_mask == ((1u << 3u) | (1u << 4u))) {
          if (try_name("embedding_forward_long") ||
              try_name("embedding_forward_int")) {
            matched = true;
          }
        }
        if (!matched && slot_count == 6u && bytes_mask == (1u << 5u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("kv_cache_update_") + dt)) {
              matched = true;
              break;
            }
          }
        }
        // 8. SwiGLU & dense elementwise add (4 slots: 0..2 buffers, 3 bytes)
        //    and scalar add / silu_and_mul (4 slots: 0..1 buffers, 2..3 bytes).
        if (!matched && slot_count == 4u && bytes_mask == (1u << 3u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("fused_swiglu_fwd_v8_") + dt) ||
                try_name(std::string("fused_swiglu_fwd_") + dt) ||
                try_name(std::string("dense_add_") + dt) ||
                try_name(std::string("dense_add_alpha_") + dt)) {
              matched = true;
              break;
            }
          }
          if (!matched && try_name("dense_vec_add_float")) {
            matched = true;
          }
        }
        if (!matched && slot_count == 4u &&
            bytes_mask == ((1u << 2u) | (1u << 3u))) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("silu_and_mul_fwd_") + dt)) {
              matched = true;
              break;
            }
          }
          if (!matched) {
            for (const char* dt : {"long", "int", "bfloat", "half", "float"}) {
              if (try_name(std::string("dense_add_scalar_") + dt)) {
                matched = true;
                break;
              }
            }
          }
          if (!matched && try_name("dense_vec_add_scalar_float")) {
            matched = true;
          }
        }
        // 9. Strided block copy, 2D silu_and_mul, & in-place add (3 slots).
        if (!matched && slot_count == 3u && bytes_mask == (1u << 2u)) {
          for (const char* dt : kDTypes) {
            if (try_name(std::string("silu_and_mul_fwd_2d_v8_") + dt) ||
                try_name(std::string("silu_and_mul_fwd_2d_v4_") + dt)) {
              matched = true;
              break;
            }
          }
          if (!matched && try_name("strided_block_copy")) {
            matched = true;
          }
          if (!matched) {
            for (const char* dt : kDTypes) {
              if (try_name(std::string("inplace_add_alpha_") + dt)) {
                matched = true;
                break;
              }
            }
          }
        }
        if (!matched && slot_count == 3u &&
            bytes_mask == ((1u << 1u) | (1u << 2u))) {
          for (const char* dt : {"long", "int", "bfloat", "half", "float"}) {
            if (try_name(std::string("inplace_add_scalar_") + dt)) {
              matched = true;
              break;
            }
          }
        }
      }
    }

    std::lock_guard<std::mutex> lock(mu_);
    cache_[key] = resolved;
    return resolved;
  }

 private:
  std::mutex mu_;
  std::unordered_map<void*, SlotAccessMask> cache_;
};

enum class NodeKind : uint8_t {
  kCompute = 0,
  kBlit = 1,
  kBarrier = 2,
  kMPSGraph = 3,
};

enum class DispatchKind : uint8_t {
  kThreads = 0,
  kThreadgroups = 1,
  kIndirect = 2,
};

enum class BarrierPlanKind : uint8_t {
  kNone = 0,
  kExecutionOnly = 1,  // Pure WAR hazard: MTL4VisibilityOptionNone
  kDeviceVisible = 2,  // RAW / WAW / explicit barrier: MTL4VisibilityOptionDevice
};

struct ScheduledBarrier {
  BarrierPlanKind kind = BarrierPlanKind::kNone;
  MTLStages after_stages = static_cast<MTLStages>(0);
  MTLStages before_stages = static_cast<MTLStages>(0);
};

// Pre-compiled flat POD Metal 4 replay structures (built once at capture_end()
// with deduplicated PSO switches and dirty-only slot address binds so replay
// walks contiguous memory with zero heap pointer chases).
struct M4SlotBind {
  uint64_t gpu_address;
  uint32_t index;
};

struct M4TgMemBind {
  NSUInteger length;
  NSUInteger index;
};

struct M4CompiledOp {
  NodeKind kind = NodeKind::kCompute;
  BarrierPlanKind barrier_kind = BarrierPlanKind::kNone;
  DispatchKind dispatch_kind = DispatchKind::kThreadgroups;
  bool change_pso = false;
  MTLStages barrier_after = static_cast<MTLStages>(0);
  MTLStages barrier_before = static_cast<MTLStages>(0);
  id<MTLComputePipelineState> pso = nil;
  uint32_t slot_begin = 0;
  uint32_t slot_end = 0;
  uint32_t tg_begin = 0;
  uint32_t tg_end = 0;
  MTLSize grid_size = {1, 1, 1};
  MTLSize threadgroup_size = {1, 1, 1};
  uint64_t indirect_gpu_address = 0;
  id<MTLBuffer> src_buffer = nil;
  id<MTLBuffer> dst_buffer = nil;
  NSUInteger src_offset = 0;
  NSUInteger dst_offset = 0;
  size_t blit_length = 0;
};

std::atomic<uint64_t> g_next_pool_id{1};
std::atomic<int32_t> g_global_capture_count{0};

// Shared graph-private buffer pool keyed by `pool_id` so graphs sharing a
// memory pool handle (e.g. decode batch-size buckets) reuse transient
// intermediate MTLBuffers without competing with the main caching allocator.
struct GraphPrivatePool {
  std::mutex mu;
  // pool_id -> list of retained MTLBuffers available for reuse across graphs
  // sharing the same pool_id.
  std::unordered_map<uint64_t, std::vector<id<MTLBuffer>>> pool_buffers;
  std::unordered_map<uint64_t, size_t> pool_refcounts;

  static GraphPrivatePool& instance() {
    static auto* inst = new GraphPrivatePool();
    return *inst;
  }

  // Reserves `needed` buffers of the requested sizes from `pool_id`, creating
  // new standalone MTLBuffers when existing pool buffers do not cover them.
  // Returned buffers are retained (+1) for the calling graph. Caller must pair
  // with releasePoolRef(pid) when releasing the graph.
  std::vector<id<MTLBuffer>> acquireBuffers(
      uint64_t pid,
      const std::vector<size_t>& sizes,
      id<MTLDevice> device) {
    std::lock_guard<std::mutex> lock(mu);
    pool_refcounts[pid]++;
    auto& existing = pool_buffers[pid];
    // Sort existing buffers ascending by length for tight best-fit matching.
    std::sort(existing.begin(), existing.end(),
              [](id<MTLBuffer> a, id<MTLBuffer> b) {
                return [a length] < [b length];
              });
    std::vector<bool> used(existing.size(), false);
    std::vector<id<MTLBuffer>> result;
    result.reserve(sizes.size());

    for (size_t req : sizes) {
      const size_t alloc_len = std::max<size_t>(req, 16);
      id<MTLBuffer> chosen = nil;
      for (size_t i = 0; i < existing.size(); ++i) {
        if (!used[i] && [existing[i] length] >= alloc_len &&
            [existing[i] length] <= alloc_len * 2 + 4096) {
          used[i] = true;
          chosen = [existing[i] retain];
          break;
        }
      }
      if (!chosen) {
        chosen = [device newBufferWithLength:alloc_len
                                     options:MTLResourceStorageModeShared];
        if (!chosen) {
          TP_THROW(RuntimeError,
                   "MPSCommandGraph failed to allocate private buffer of ",
                   alloc_len, " bytes");
        }
        // Keep one reference in the shared pool for peer graphs with same pid.
        existing.push_back([chosen retain]);
        used.push_back(true);
      }
      result.push_back(chosen);
    }
    return result;
  }

  void releasePoolRef(uint64_t pid) {
    std::lock_guard<std::mutex> lock(mu);
    auto it = pool_refcounts.find(pid);
    if (it == pool_refcounts.end()) {
      return;
    }
    if (it->second > 1) {
      it->second--;
      return;
    }
    pool_refcounts.erase(it);
    auto bit = pool_buffers.find(pid);
    if (bit != pool_buffers.end()) {
      for (id<MTLBuffer> b : bit->second) {
        if (b) {
          [b release];
        }
      }
      pool_buffers.erase(bit);
    }
  }
};

struct CapturedSlot {
  uint32_t index = 0;
  bool is_buffer = false;
  bool is_bytes = false;
  id<MTLBuffer> buffer = nil;
  NSUInteger offset = 0;
  std::vector<uint8_t> bytes;
  // Populated during capture_end() finalization:
  size_t constant_offset = 0;
  uint64_t gpu_address = 0;
};

struct ThreadgroupSlot {
  uint32_t index = 0;
  NSUInteger length = 0;
};

struct RecordedNode {
  NodeKind kind = NodeKind::kCompute;

  // kCompute fields
  id<MTLComputePipelineState> pso = nil;
  std::vector<CapturedSlot> slots;
  std::vector<ThreadgroupSlot> tg_mem;
  std::vector<std::pair<id<MTLResource>, MTLResourceUsage>> used_resources;
  DispatchKind dispatch_kind = DispatchKind::kThreads;
  MTLSize grid_size = MTLSizeMake(1, 1, 1);
  MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
  id<MTLBuffer> indirect_buffer = nil;
  NSUInteger indirect_offset = 0;
  uint64_t indirect_gpu_address = 0;

  // kBlit fields
  id<MTLBuffer> src_buffer = nil;
  NSUInteger src_offset = 0;
  id<MTLBuffer> dst_buffer = nil;
  NSUInteger dst_offset = 0;
  NSUInteger blit_length = 0;

  // kBarrier fields
  MTLBarrierScope barrier_scope = MTLBarrierScopeBuffers;

  // kMPSGraph fields
  MPSGraph* mps_graph = nil;
  NSDictionary* feeds = nil;
  NSDictionary* results = nil;

  void releaseObjects() {
    if (pso) {
      [pso release];
      pso = nil;
    }
    for (auto& s : slots) {
      if (s.buffer) {
        [s.buffer release];
        s.buffer = nil;
      }
    }
    slots.clear();
    for (auto& r : used_resources) {
      if (r.first) {
        [r.first release];
      }
    }
    used_resources.clear();
    if (indirect_buffer) {
      [indirect_buffer release];
      indirect_buffer = nil;
    }
    if (src_buffer) {
      [src_buffer release];
      src_buffer = nil;
    }
    if (dst_buffer) {
      [dst_buffer release];
      dst_buffer = nil;
    }
    if (mps_graph) {
      [mps_graph release];
      mps_graph = nil;
    }
    if (feeds) {
      [feeds release];
      feeds = nil;
    }
    if (results) {
      [results release];
      results = nil;
    }
  }
};

MPSCaptureErrorMode parseErrorMode(const std::string& mode) {
  if (mode == "global") {
    return MPSCaptureErrorMode::GLOBAL;
  }
  if (mode == "thread_local") {
    return MPSCaptureErrorMode::THREAD_LOCAL;
  }
  if (mode == "relaxed") {
    return MPSCaptureErrorMode::RELAXED;
  }
  TP_THROW(ValueError, "Invalid MPS graph capture_error_mode: '", mode,
           "' (expected 'global', 'thread_local', or 'relaxed')");
}

id<MTLBuffer> extractTensorDataBuffer(MPSGraphTensorData* td) {
  if (!td) {
    return nil;
  }
  MPSNDArray* arr = [td mpsndarray];
  if (arr && [arr respondsToSelector:@selector(userBuffer)]) {
    return [arr userBuffer];
  }
  return nil;
}

NSDictionary* remapTensorDataDict(
    NSDictionary* dict,
    const std::unordered_map<void*, id<MTLBuffer>>& remap) {
  if (!dict) {
    return nil;
  }
  bool any_changed = false;
  for (id key in dict) {
    MPSGraphTensorData* td = dict[key];
    id<MTLBuffer> buf = extractTensorDataBuffer(td);
    if (buf && remap.find((__bridge void*)buf) != remap.end()) {
      any_changed = true;
      break;
    }
  }
  if (!any_changed) {
    return [dict retain];
  }
  NSMutableDictionary* updated =
      [NSMutableDictionary dictionaryWithCapacity:[dict count]];
  for (id key in dict) {
    MPSGraphTensorData* td = dict[key];
    id<MTLBuffer> buf = extractTensorDataBuffer(td);
    auto it = buf ? remap.find((__bridge void*)buf) : remap.end();
    if (it != remap.end()) {
      MPSGraphTensorData* replacement =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:it->second
                                                   shape:[td shape]
                                                dataType:[td dataType]]
              autorelease];
      updated[key] = replacement;
    } else {
      updated[key] = td;
    }
  }
  return [updated copy];
}

} // namespace

//-----------------------------------------------------------------
//  MPSCommandGraph::Impl
//-----------------------------------------------------------------

struct MPSCommandGraph::Impl {
  uint64_t pool_id = 0;
  MPSCaptureErrorMode error_mode = MPSCaptureErrorMode::GLOBAL;
  bool capturing = false;
  bool captured = false;
  bool debug_mode = false;
  bool has_mps_graph_nodes = false;
  bool uses_metal4 = false;
  bool registered_global_guard = false;
  bool has_pool_ref = false;
  MPSStream* capture_stream = nullptr;
  id capture_encoder = nil;

#if defined(__MAC_15_0)
// Process-wide refcounted MTLResidencySet shared by all captured
// MPSCommandGraphs. Metal command queues cap attached residency sets at 32;
// merging every captured graph's allocations into a single shared set allows
// arbitrarily many graph segments (e.g. 49+ segments in TP decode) with one
// queue attachment and zero per-replay residency overhead.
struct SharedGraphResidencyPool {
  std::mutex mu;
  id rset = nil;
  std::unordered_map<void*, uint32_t> refcounts;

  static SharedGraphResidencyPool& instance() {
    static auto* pool = new SharedGraphResidencyPool();
    return *pool;
  }

  void acquire(id<MTLDevice> dev,
               const std::vector<id<MTLAllocation>>& allocs,
               std::vector<id>& out_retained) {
    if (!dev || allocs.empty()) {
      return;
    }
    if (@available(macOS 15.0, *)) {
      std::lock_guard<std::mutex> lock(mu);
      if (!rset) {
        MTLResidencySetDescriptor* rdesc =
            [[MTLResidencySetDescriptor new] autorelease];
        rdesc.initialCapacity = std::max<NSUInteger>(256, allocs.size());
        rdesc.label = @"TensorPlay.MPSGraphCapture.Shared";
        NSError* rerr = nil;
        id<MTLResidencySet> created =
            [dev newResidencySetWithDescriptor:rdesc error:&rerr];
        if (!created) {
          return;
        }
        [created commit];
        [created requestResidency];
        rset = created;
        registerResidencySet((__bridge void*)rset);
      }
      id<MTLResidencySet> rs = (id<MTLResidencySet>)rset;
      bool dirty = false;
      out_retained.reserve(out_retained.size() + allocs.size());
      for (id<MTLAllocation> a : allocs) {
        if (!a) {
          continue;
        }
        void* key = (__bridge void*)a;
        uint32_t& rc = refcounts[key];
        if (rc == 0) {
          [rs addAllocation:a];
          dirty = true;
        }
        ++rc;
        out_retained.push_back([a retain]);
      }
      if (dirty) {
        [rs commit];
      }
    }
  }

  void release(std::vector<id>& retained) {
    if (retained.empty()) {
      return;
    }
    std::vector<id> to_release;
    to_release.swap(retained);
    if (@available(macOS 15.0, *)) {
      std::lock_guard<std::mutex> lock(mu);
      if (rset) {
        id<MTLResidencySet> rs = (id<MTLResidencySet>)rset;
        bool dirty = false;
        for (id a : to_release) {
          if (!a) {
            continue;
          }
          auto it = refcounts.find((__bridge void*)a);
          if (it != refcounts.end()) {
            if (--it->second == 0) {
              [rs removeAllocation:(id<MTLAllocation>)a];
              refcounts.erase(it);
              dirty = true;
            }
          }
        }
        if (dirty) {
          [rs commit];
        }
      }
    }
    for (id a : to_release) {
      if (a) {
        [a release];
      }
    }
  }
};
#endif

  std::vector<RecordedNode> nodes;
  std::vector<id<MTLBuffer>> private_intermediate_buffers;
  id<MTLBuffer> constant_buffer = nil;
  std::vector<id> residency_allocs;

  // Dedicated Metal 4 replay infrastructure (active when uses_metal4 == true):
  // reusable MTL4CommandBuffer + MTL4ArgumentTable + 8-deep
  // MTL4CommandAllocator ring + precomputed data-hazard barrier schedule.
  // Slot 0 is eagerly pre-encoded at capture_end() so replay #0 commits
  // immediately; subsequent replays rotate through the 8-allocator ring with
  // direct IMP encoding into a flat compiled op stream.
  id m4_cmd_buffer = nil;
  id m4_arg_table = nil;
  id m4_allocators[kGraphMTL4AllocatorSlots] = {
      nil, nil, nil, nil, nil, nil, nil, nil};
  uint64_t m4_allocator_fences[kGraphMTL4AllocatorSlots] = {
      0, 0, 0, 0, 0, 0, 0, 0};
  MPSStream* m4_allocator_streams[kGraphMTL4AllocatorSlots] = {
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  size_t m4_cursor = 0;
  bool m4_preencoded = false;
  bool m4_slot0_ready = false;
  uint64_t m4_last_fence = 0;
  MPSStream* m4_last_stream = nullptr;

  // Barrier elision diagnostics & compiled flat Metal 4 stream (capture_end()).
  std::vector<ScheduledBarrier> scheduled_barriers;
  std::vector<uint32_t> node_wave_ids;
  std::vector<M4CompiledOp> m4_ops;
  std::vector<M4SlotBind> m4_slot_binds;
  std::vector<M4TgMemBind> m4_tg_binds;
  size_t barriers_emitted = 0;
  size_t barriers_elided = 0;
  size_t barriers_exec_only = 0;
  size_t barriers_device = 0;

  // Mutex protecting concurrent replay / reset calls on the same graph object.
  std::mutex graph_mutex;

  void buildCompiledM4Stream() {
    m4_ops.clear();
    m4_slot_binds.clear();
    m4_tg_binds.clear();
    const size_t n_nodes = nodes.size();
    m4_ops.reserve(n_nodes);
    m4_slot_binds.reserve(n_nodes * 4u);

    id<MTLComputePipelineState> last_pso = nil;
    uint64_t last_addr[kMaxComputeBufferSlots];
    bool addr_bound[kMaxComputeBufferSlots];
    std::memset(last_addr, 0, sizeof(last_addr));
    std::memset(addr_bound, 0, sizeof(addr_bound));

    for (size_t i = 0; i < n_nodes; ++i) {
      const auto& node = nodes[i];
      M4CompiledOp op{};
      op.kind = node.kind;
      if (i < scheduled_barriers.size()) {
        const auto& sb = scheduled_barriers[i];
        if (sb.after_stages != static_cast<MTLStages>(0) &&
            sb.kind != BarrierPlanKind::kNone) {
          op.barrier_kind = sb.kind;
          op.barrier_after = sb.after_stages;
          op.barrier_before = sb.before_stages;
        }
      }

      if (node.kind == NodeKind::kCompute) {
        if (node.pso != last_pso) {
          op.change_pso = true;
          op.pso = node.pso;
          last_pso = node.pso;
        }
        op.slot_begin = static_cast<uint32_t>(m4_slot_binds.size());
        for (const auto& s : node.slots) {
          if (s.index < kMaxComputeBufferSlots) {
            if (!addr_bound[s.index] || last_addr[s.index] != s.gpu_address) {
              m4_slot_binds.push_back({s.gpu_address, s.index});
              last_addr[s.index] = s.gpu_address;
              addr_bound[s.index] = true;
            }
          } else {
            m4_slot_binds.push_back({s.gpu_address, s.index});
          }
        }
        op.slot_end = static_cast<uint32_t>(m4_slot_binds.size());
        op.tg_begin = static_cast<uint32_t>(m4_tg_binds.size());
        for (const auto& tg : node.tg_mem) {
          m4_tg_binds.push_back({tg.length, tg.index});
        }
        op.tg_end = static_cast<uint32_t>(m4_tg_binds.size());
        op.dispatch_kind = node.dispatch_kind;
        op.grid_size = node.grid_size;
        op.threadgroup_size = node.threadgroup_size;
        op.indirect_gpu_address = node.indirect_gpu_address;
        m4_ops.push_back(op);
      } else if (node.kind == NodeKind::kBlit) {
        op.src_buffer = node.src_buffer;
        op.dst_buffer = node.dst_buffer;
        op.src_offset = node.src_offset;
        op.dst_offset = node.dst_offset;
        op.blit_length = node.blit_length;
        m4_ops.push_back(op);
      } else if (op.barrier_kind != BarrierPlanKind::kNone) {
        m4_ops.push_back(op);
      }
    }
  }

#if defined(__MAC_26_0)
  API_AVAILABLE(macos(26.0))
  void encodeMetal4Locked(id<MTL4CommandBuffer> cb4,
                          id<MTL4CommandAllocator> alloc,
                          id<MTL4ArgumentTable> arg_table) const {
    [alloc reset];
    [cb4 beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
    [enc setArgumentTable:arg_table];

    // Resolve Objective-C IMPs once per call to eliminate ~2,500 dynamic
    // objc_msgSend dispatches per 24-layer LLM token replay.
    using SetAddrFn = void (*)(id, SEL, MTLGPUAddress, NSUInteger);
    using SetPsoFn = void (*)(id, SEL, id<MTLComputePipelineState>);
    using BarrierFn =
        void (*)(id, SEL, MTLStages, MTLStages, MTL4VisibilityOptions);
    using DispatchTgFn = void (*)(id, SEL, MTLSize, MTLSize);
    using DispatchThrFn = void (*)(id, SEL, MTLSize, MTLSize);
    using SetTgMemFn = void (*)(id, SEL, NSUInteger, NSUInteger);

    const SEL sel_set_addr = @selector(setAddress:atIndex:);
    const SEL sel_set_pso = @selector(setComputePipelineState:);
    const SEL sel_barrier =
        @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:);
    const SEL sel_disp_tg =
        @selector(dispatchThreadgroups:threadsPerThreadgroup:);
    const SEL sel_disp_thr = @selector(dispatchThreads:threadsPerThreadgroup:);
    const SEL sel_tg_mem = @selector(setThreadgroupMemoryLength:atIndex:);

    Class arg_cls = object_getClass(arg_table);
    Class enc_cls = object_getClass(enc);
    const auto fn_set_addr = reinterpret_cast<SetAddrFn>(
        class_getMethodImplementation(arg_cls, sel_set_addr));
    const auto fn_set_pso = reinterpret_cast<SetPsoFn>(
        class_getMethodImplementation(enc_cls, sel_set_pso));
    const auto fn_barrier = reinterpret_cast<BarrierFn>(
        class_getMethodImplementation(enc_cls, sel_barrier));
    const auto fn_disp_tg = reinterpret_cast<DispatchTgFn>(
        class_getMethodImplementation(enc_cls, sel_disp_tg));
    const auto fn_disp_thr = reinterpret_cast<DispatchThrFn>(
        class_getMethodImplementation(enc_cls, sel_disp_thr));
    const auto fn_tg_mem = reinterpret_cast<SetTgMemFn>(
        class_getMethodImplementation(enc_cls, sel_tg_mem));

    const M4SlotBind* slot_data = m4_slot_binds.data();
    const M4TgMemBind* tg_data = m4_tg_binds.data();
    const M4CompiledOp* op_data = m4_ops.data();
    const size_t n_ops = m4_ops.size();

    for (size_t i = 0; i < n_ops; ++i) {
      const M4CompiledOp& op = op_data[i];
      if (op.barrier_kind == BarrierPlanKind::kDeviceVisible) {
        fn_barrier(enc, sel_barrier, op.barrier_after, op.barrier_before,
                   MTL4VisibilityOptionDevice);
      } else if (op.barrier_kind == BarrierPlanKind::kExecutionOnly) {
        fn_barrier(enc, sel_barrier, op.barrier_after, op.barrier_before,
                   MTL4VisibilityOptionNone);
      }

      if (op.kind == NodeKind::kCompute) {
        if (op.change_pso) {
          fn_set_pso(enc, sel_set_pso, op.pso);
        }
        for (uint32_t s = op.slot_begin; s < op.slot_end; ++s) {
          fn_set_addr(arg_table, sel_set_addr, slot_data[s].gpu_address,
                      slot_data[s].index);
        }
        for (uint32_t t = op.tg_begin; t < op.tg_end; ++t) {
          fn_tg_mem(enc, sel_tg_mem, tg_data[t].length, tg_data[t].index);
        }
        switch (op.dispatch_kind) {
          case DispatchKind::kThreadgroups:
            fn_disp_tg(enc, sel_disp_tg, op.grid_size, op.threadgroup_size);
            break;
          case DispatchKind::kThreads:
            fn_disp_thr(enc, sel_disp_thr, op.grid_size, op.threadgroup_size);
            break;
          case DispatchKind::kIndirect:
            [enc dispatchThreadgroupsWithIndirectBuffer:op.indirect_gpu_address
                                 threadsPerThreadgroup:op.threadgroup_size];
            break;
        }
      } else if (op.kind == NodeKind::kBlit) {
        constexpr size_t max_copy_size = 0x80000000;
        size_t copied = 0;
        size_t rem = op.blit_length;
        while (rem > 0) {
          const NSUInteger chunk = std::min(max_copy_size, rem);
          [enc copyFromBuffer:op.src_buffer
                 sourceOffset:op.src_offset + copied
                     toBuffer:op.dst_buffer
            destinationOffset:op.dst_offset + copied
                         size:chunk];
          copied += chunk;
          rem -= chunk;
        }
      }
    }

    [enc endEncoding];
    [cb4 endCommandBuffer];
  }
#endif

  void releaseAllResources() {
    // Wait for any in-flight Metal 4 replays using our allocator ring before
    // releasing allocators, constant buffer, residency set, or private buffers.
    for (size_t i = 0; i < kGraphMTL4AllocatorSlots; ++i) {
      if (m4_allocator_streams[i] &&
          m4_allocator_fences[i] >
              m4_allocator_streams[i]->completedFenceValue()) {
        m4_allocator_streams[i]->waitForFenceValue(m4_allocator_fences[i]);
      }
      m4_allocator_fences[i] = 0;
      m4_allocator_streams[i] = nullptr;
    }
    if (m4_last_stream &&
        m4_last_fence > m4_last_stream->completedFenceValue()) {
      m4_last_stream->waitForFenceValue(m4_last_fence);
    }
    m4_last_fence = 0;
    m4_last_stream = nullptr;
#if defined(__MAC_15_0)
    SharedGraphResidencyPool::instance().release(residency_allocs);
#else
    for (id a : residency_allocs) {
      if (a) [a release];
    }
    residency_allocs.clear();
#endif
    for (size_t i = 0; i < kGraphMTL4AllocatorSlots; ++i) {
      if (m4_allocators[i]) {
        [m4_allocators[i] release];
        m4_allocators[i] = nil;
      }
    }
    m4_cursor = 0;
    if (m4_arg_table) {
      [m4_arg_table release];
      m4_arg_table = nil;
    }
    if (m4_cmd_buffer) {
      [m4_cmd_buffer release];
      m4_cmd_buffer = nil;
    }
    m4_preencoded = false;
    m4_slot0_ready = false;
    if (constant_buffer) {
      [constant_buffer release];
      constant_buffer = nil;
    }
    for (id<MTLBuffer> b : private_intermediate_buffers) {
      if (b) {
        [b release];
      }
    }
    private_intermediate_buffers.clear();
    if (has_pool_ref) {
      GraphPrivatePool::instance().releasePoolRef(pool_id);
      has_pool_ref = false;
    }
    for (auto& n : nodes) {
      n.releaseObjects();
    }
    nodes.clear();
    scheduled_barriers.clear();
    node_wave_ids.clear();
    m4_ops.clear();
    m4_slot_binds.clear();
    m4_tg_binds.clear();
    barriers_emitted = 0;
    barriers_elided = 0;
    barriers_exec_only = 0;
    barriers_device = 0;
    has_mps_graph_nodes = false;
    uses_metal4 = false;
    captured = false;
  }

  ~Impl() {
    if (capturing && capture_stream) {
      std::lock_guard<std::mutex> lock(capture_stream->mutex());
      capture_stream->endGraphCapture();
      capturing = false;
      capture_stream = nullptr;
    }
    if (registered_global_guard) {
      g_global_capture_count.fetch_sub(1, std::memory_order_acq_rel);
      registered_global_guard = false;
    }
    if (capture_encoder) {
      [capture_encoder release];
      capture_encoder = nil;
    }
    releaseAllResources();
  }
};

} // namespace mps
} // namespace tensorplay

//-----------------------------------------------------------------
//  TPMetalCaptureComputeEncoder
//
// Lightweight Objective-C proxy implementing MTLComputeCommandEncoder so
// every existing native Metal compute kernel calling MPSStream::commandEncoder()
// records directly into MPSCommandGraph::Impl without modifying kernel files.
//-----------------------------------------------------------------

@interface TPMetalCaptureComputeEncoder : NSObject <MTLComputeCommandEncoder> {
 @public
  tensorplay::mps::MPSCommandGraph::Impl* _impl;
  id<MTLDevice> _device;
  NSString* _label;
  id<MTLComputePipelineState> _pso;
  struct SlotState {
    bool is_buffer = false;
    bool is_bytes = false;
    id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0;
    std::vector<uint8_t> bytes;
  };
  std::array<SlotState, tensorplay::mps::kMaxComputeBufferSlots> _slots;
  std::array<NSUInteger, tensorplay::mps::kMaxThreadgroupSlots> _tgMem;
  std::array<bool, tensorplay::mps::kMaxThreadgroupSlots> _tgMemSet;
  std::vector<std::pair<id<MTLResource>, MTLResourceUsage>> _usedResources;
}
- (instancetype)initWithImpl:(tensorplay::mps::MPSCommandGraph::Impl*)impl
                      device:(id<MTLDevice>)device;
- (void)resetEncoderState;
@end

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
@implementation TPMetalCaptureComputeEncoder

- (instancetype)initWithImpl:(tensorplay::mps::MPSCommandGraph::Impl*)impl
                      device:(id<MTLDevice>)device {
  self = [super init];
  if (self) {
    _impl = impl;
    _device = [device retain];
    _label = nil;
    _pso = nil;
    _tgMem.fill(0);
    _tgMemSet.fill(false);
  }
  return self;
}

- (void)dealloc {
  [self resetEncoderState];
  [_label release];
  [_device release];
  [super dealloc];
}

- (id<MTLDevice>)device {
  return _device;
}

- (NSString*)label {
  return _label;
}

- (void)setLabel:(NSString*)label {
  if (_label != label) {
    [_label release];
    _label = [label copy];
  }
}

- (MTLDispatchType)dispatchType {
  return MTLDispatchTypeSerial;
}

- (void)resetEncoderState {
  if (_pso) {
    [_pso release];
    _pso = nil;
  }
  for (auto& s : _slots) {
    if (s.buffer) {
      [s.buffer release];
      s.buffer = nil;
    }
    s.is_buffer = false;
    s.is_bytes = false;
    s.offset = 0;
    s.bytes.clear();
  }
  _tgMem.fill(0);
  _tgMemSet.fill(false);
  for (auto& r : _usedResources) {
    if (r.first) {
      [r.first release];
    }
  }
  _usedResources.clear();
}

- (void)endEncoding {
  [self resetEncoderState];
}

- (void)insertDebugSignpost:(NSString*)string {
  (void)string;
}

- (void)pushDebugGroup:(NSString*)string {
  (void)string;
}

- (void)popDebugGroup {
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
  if (_pso != state) {
    [_pso release];
    _pso = [state retain];
  }
}

- (void)setBuffer:(id<MTLBuffer>)buffer
           offset:(NSUInteger)offset
          atIndex:(NSUInteger)index {
  if (index >= tensorplay::mps::kMaxComputeBufferSlots) {
    return;
  }
  auto& s = _slots[index];
  if (s.buffer != buffer) {
    [s.buffer release];
    s.buffer = [buffer retain];
  }
  s.is_buffer = (buffer != nil);
  s.is_bytes = false;
  s.offset = offset;
  s.bytes.clear();
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
  if (index >= tensorplay::mps::kMaxComputeBufferSlots) {
    return;
  }
  _slots[index].offset = offset;
}

- (void)setBuffers:(const id<MTLBuffer>*)buffers
           offsets:(const NSUInteger*)offsets
         withRange:(NSRange)range {
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
  }
}

- (void)setBytes:(const void*)bytes
          length:(NSUInteger)length
         atIndex:(NSUInteger)index {
  if (index >= tensorplay::mps::kMaxComputeBufferSlots) {
    return;
  }
  auto& s = _slots[index];
  if (s.buffer) {
    [s.buffer release];
    s.buffer = nil;
  }
  s.is_buffer = false;
  s.is_bytes = (bytes != nullptr && length > 0);
  s.offset = 0;
  if (s.is_bytes) {
    const auto* p = static_cast<const uint8_t*>(bytes);
    s.bytes.assign(p, p + length);
  } else {
    s.bytes.clear();
  }
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length
                           atIndex:(NSUInteger)index {
  if (index >= tensorplay::mps::kMaxThreadgroupSlots) {
    return;
  }
  _tgMem[index] = length;
  _tgMemSet[index] = true;
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
  if (!resource) {
    return;
  }
  _usedResources.emplace_back([resource retain], usage);
}

- (void)useResources:(const id<MTLResource>*)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
  for (NSUInteger i = 0; i < count; ++i) {
    if (resources[i]) {
      _usedResources.emplace_back([resources[i] retain], usage);
    }
  }
}

- (void)useHeap:(id<MTLHeap>)heap {
  (void)heap;
}

- (void)useHeaps:(const id<MTLHeap>*)heaps
           count:(NSUInteger)count {
  (void)heaps;
  (void)count;
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
  if (!_impl) {
    return;
  }
  tensorplay::mps::RecordedNode node;
  node.kind = tensorplay::mps::NodeKind::kBarrier;
  node.barrier_scope = scope;
  _impl->nodes.push_back(std::move(node));
}

- (void)memoryBarrierWithResources:(const id<MTLResource>*)resources
                             count:(NSUInteger)count {
  (void)resources;
  (void)count;
  [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

- (void)snapshotDispatchWithKind:(tensorplay::mps::DispatchKind)kind
                        gridSize:(MTLSize)gridSize
           threadsPerThreadgroup:(MTLSize)tgSize
                  indirectBuffer:(id<MTLBuffer>)indirectBuf
                  indirectOffset:(NSUInteger)indirectOff {
  if (!_impl) {
    return;
  }
  if (!_pso) {
    TP_THROW(RuntimeError,
             "MPSCommandGraph captured a compute dispatch without a pipeline state");
  }
  tensorplay::mps::RecordedNode node;
  node.kind = tensorplay::mps::NodeKind::kCompute;
  node.pso = [_pso retain];
  node.dispatch_kind = kind;
  node.grid_size = gridSize;
  node.threadgroup_size = tgSize;
  if (indirectBuf) {
    node.indirect_buffer = [indirectBuf retain];
    node.indirect_offset = indirectOff;
  }

  for (uint32_t i = 0; i < tensorplay::mps::kMaxComputeBufferSlots; ++i) {
    const auto& s = _slots[i];
    if (!s.is_buffer && !s.is_bytes) {
      continue;
    }
    tensorplay::mps::CapturedSlot cs;
    cs.index = i;
    cs.is_buffer = s.is_buffer;
    cs.is_bytes = s.is_bytes;
    cs.offset = s.offset;
    if (s.is_buffer && s.buffer) {
      cs.buffer = [s.buffer retain];
    } else if (s.is_bytes) {
      cs.bytes = s.bytes;
    }
    node.slots.push_back(std::move(cs));
  }

  for (uint32_t i = 0; i < tensorplay::mps::kMaxThreadgroupSlots; ++i) {
    if (_tgMemSet[i]) {
      node.tg_mem.push_back({i, _tgMem[i]});
    }
  }

  node.used_resources.reserve(_usedResources.size());
  for (const auto& r : _usedResources) {
    node.used_resources.emplace_back([r.first retain], r.second);
  }

  _impl->nodes.push_back(std::move(node));
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid
    threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
  [self snapshotDispatchWithKind:tensorplay::mps::DispatchKind::kThreads
                        gridSize:threadsPerGrid
           threadsPerThreadgroup:threadsPerThreadgroup
                  indirectBuffer:nil
                  indirectOffset:0];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
  [self snapshotDispatchWithKind:tensorplay::mps::DispatchKind::kThreadgroups
                        gridSize:threadgroupsPerGrid
           threadsPerThreadgroup:threadsPerThreadgroup
                  indirectBuffer:nil
                  indirectOffset:0];
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
  [self snapshotDispatchWithKind:tensorplay::mps::DispatchKind::kIndirect
                        gridSize:MTLSizeMake(0, 0, 0)
           threadsPerThreadgroup:threadsPerThreadgroup
                  indirectBuffer:indirectBuffer
                  indirectOffset:indirectBufferOffset];
}

- (void)doesNotRecognizeSelector:(SEL)aSelector {
  TP_THROW(RuntimeError,
           "Unsupported MTLComputeCommandEncoder operation during MPS graph "
           "capture: ",
           sel_getName(aSelector));
}

@end
#pragma clang diagnostic pop

namespace tensorplay {
namespace mps {

//-----------------------------------------------------------------
//  Stream Capture Hooks
//-----------------------------------------------------------------

void mpsCaptureGuardHostSync(void* capture_impl, const char* op_name) {
  if (!capture_impl) {
    return;
  }
  auto* impl = static_cast<MPSCommandGraph::Impl*>(capture_impl);
  if (impl->error_mode == MPSCaptureErrorMode::RELAXED) {
    return;
  }
  TP_THROW(RuntimeError, "Unsafe host synchronization (", op_name,
           ") is forbidden while MPS graph capture is active. Remove CPU "
           "fallbacks, .item(), or host reads from the captured region.");
}

void mpsCaptureCheckGlobalHostSync(const char* op_name) {
  if (g_global_capture_count.load(std::memory_order_acquire) > 0) {
    TP_THROW(RuntimeError, "Unsafe host synchronization (", op_name,
             ") is forbidden while a global-mode MPS graph capture is active.");
  }
}

void mpsCaptureResetEncoderState(void* capture_impl) {
  if (!capture_impl) {
    return;
  }
  auto* impl = static_cast<MPSCommandGraph::Impl*>(capture_impl);
  if (impl->capture_encoder) {
    [(TPMetalCaptureComputeEncoder*)impl->capture_encoder resetEncoderState];
  }
}

void mpsCaptureRecordBlit(void* capture_impl,
                          void* src_buffer,
                          size_t src_offset,
                          void* dst_buffer,
                          size_t dst_offset,
                          size_t length) {
  if (!capture_impl || length == 0) {
    return;
  }
  auto* impl = static_cast<MPSCommandGraph::Impl*>(capture_impl);
  RecordedNode node;
  node.kind = NodeKind::kBlit;
  node.src_buffer = [(__bridge id<MTLBuffer>)src_buffer retain];
  node.src_offset = static_cast<NSUInteger>(src_offset);
  node.dst_buffer = [(__bridge id<MTLBuffer>)dst_buffer retain];
  node.dst_offset = static_cast<NSUInteger>(dst_offset);
  node.blit_length = static_cast<NSUInteger>(length);
  impl->nodes.push_back(std::move(node));
}

void mpsCaptureRecordMPSGraph(void* capture_impl,
                              void* mps_graph,
                              void* feeds,
                              void* results) {
  if (!capture_impl || !mps_graph) {
    return;
  }
  auto* impl = static_cast<MPSCommandGraph::Impl*>(capture_impl);
  RecordedNode node;
  node.kind = NodeKind::kMPSGraph;
  node.mps_graph = [(__bridge MPSGraph*)mps_graph retain];
  node.feeds = [(__bridge NSDictionary*)feeds copy];
  node.results = [(__bridge NSDictionary*)results copy];
  impl->has_mps_graph_nodes = true;
  impl->nodes.push_back(std::move(node));
}

//-----------------------------------------------------------------
//  Free Functions
//-----------------------------------------------------------------

uint64_t graph_pool_handle() {
  return g_next_pool_id.fetch_add(1, std::memory_order_relaxed);
}

bool is_current_stream_capturing() {
  if (!is_available()) {
    return false;
  }
  MPSStream* s = getCurrentMPSStream();
  return s ? s->isCapturing() : false;
}

bool is_stream_capturing(const MPSStream* stream) {
  return stream ? stream->isCapturing() : false;
}

//-----------------------------------------------------------------
//  MPSCommandGraph
//-----------------------------------------------------------------

MPSCommandGraph::MPSCommandGraph() : impl_(std::make_unique<Impl>()) {}

MPSCommandGraph::~MPSCommandGraph() = default;

void MPSCommandGraph::capture_begin(uint64_t pool_id,
                                    const std::string& capture_error_mode,
                                    int32_t stream_id) {
  if (!is_available()) {
    TP_THROW(RuntimeError, "MPS device is not available for graph capture");
  }
  std::lock_guard<std::mutex> glock(impl_->graph_mutex);
  if (impl_->capturing) {
    TP_THROW(RuntimeError, "MPSCommandGraph is already capturing");
  }

  // Release any previous captured graph before starting a fresh capture.
  if (impl_->captured) {
    impl_->releaseAllResources();
  }

  MPSStream* target = (stream_id >= 0)
      ? getStreamFromStream(
            Stream(Stream::UNSAFE, Device(DeviceType::MPS, 0), stream_id))
      : getCurrentMPSStream();
  if (!target) {
    TP_THROW(RuntimeError, "Failed to resolve MPS stream for graph capture");
  }
  if (target->isCapturing()) {
    TP_THROW(RuntimeError,
             "Target MPS stream is already capturing another graph");
  }

  impl_->pool_id = (pool_id != 0) ? pool_id : graph_pool_handle();
  impl_->error_mode = parseErrorMode(capture_error_mode);

  @autoreleasepool {
    // Drain prior work on the capture stream so the graph starts from a clean
    // boundary and static inputs are coherent.
    std::lock_guard<std::mutex> slock(target->mutex());
    target->synchronize(SyncType::COMMIT_AND_WAIT);

    TPMetalCaptureComputeEncoder* enc = [[TPMetalCaptureComputeEncoder alloc]
        initWithImpl:impl_.get()
              device:target->device()];
    impl_->capture_encoder = enc;
    impl_->capture_stream = target;
    impl_->capturing = true;
    if (impl_->error_mode == MPSCaptureErrorMode::GLOBAL) {
      g_global_capture_count.fetch_add(1, std::memory_order_acq_rel);
      impl_->registered_global_guard = true;
    }
    target->beginGraphCapture(impl_.get(), enc);
  }
}

void MPSCommandGraph::capture_end() {
  std::lock_guard<std::mutex> glock(impl_->graph_mutex);
  if (!impl_->capturing) {
    return;
  }

  MPSStream* stream = impl_->capture_stream;
  id<MTLDevice> dev = stream ? stream->device()
                             : MPSDevice::getInstance()->device();
  id<MTLBuffer> stream_error_buf = stream ? stream->errorBuffer() : nil;

  if (stream) {
    std::lock_guard<std::mutex> slock(stream->mutex());
    stream->endGraphCapture();
  }
  if (impl_->registered_global_guard) {
    g_global_capture_count.fetch_sub(1, std::memory_order_acq_rel);
    impl_->registered_global_guard = false;
  }
  if (impl_->capture_encoder) {
    [impl_->capture_encoder release];
    impl_->capture_encoder = nil;
  }
  impl_->capturing = false;
  impl_->capture_stream = nullptr;

  @autoreleasepool {
    // 1. Remap transient intermediate buffers freed during capture into
    //    graph-private MTLBuffers (shared per pool_id) across compute, blit,
    //    and MPSGraph nodes so post-capture allocations or heap-offset reuse
    //    during capture can never alias graph intermediates.
    if (dev) {
      std::vector<id<MTLBuffer>> dead_buffers;
      std::unordered_set<void*> seen_dead;

      auto check_buffer = [&](id<MTLBuffer> buf) {
        if (!buf || buf == stream_error_buf) {
          return;
        }
        if ([buf storageMode] != MTLStorageModeShared) {
          return;
        }
        void* raw = (__bridge void*)buf;
        if (seen_dead.count(raw)) {
          return;
        }
        void* contents = [buf contents];
        // Live tensors remain registered in MPSAllocator's m_ptr_to_block;
        // buffers whose pointer is no longer mapped to this MTLBuffer were
        // freed during capture (or allocated outside MPSAllocator as transient
        // argument buffers).
        if (!contents || getMTLBufferFromPointer(contents) != raw) {
          seen_dead.insert(raw);
          dead_buffers.push_back(buf);
        }
      };

      bool all_mpsgraph_buffers_resolved = true;
      auto check_tensor_dict = [&](NSDictionary* dict) {
        if (!dict) return;
        for (id key in dict) {
          id<MTLBuffer> buf = extractTensorDataBuffer(dict[key]);
          if (!buf) {
            all_mpsgraph_buffers_resolved = false;
          } else {
            check_buffer(buf);
          }
        }
      };

      for (const auto& node : impl_->nodes) {
        if (node.kind == NodeKind::kCompute) {
          for (const auto& s : node.slots) {
            if (s.is_buffer) {
              check_buffer(s.buffer);
            }
          }
          check_buffer(node.indirect_buffer);
        } else if (node.kind == NodeKind::kBlit) {
          check_buffer(node.src_buffer);
          check_buffer(node.dst_buffer);
        } else if (node.kind == NodeKind::kMPSGraph) {
          check_tensor_dict(node.feeds);
          check_tensor_dict(node.results);
        }
      }

      // Only remap dead intermediate buffers when every node in the graph can
      // be updated consistently (all pure Metal compute/blit graphs, or mixed
      // graphs where every MPSGraphTensorData exposed its underlying buffer).
      if (!dead_buffers.empty() &&
          (!impl_->has_mps_graph_nodes || all_mpsgraph_buffers_resolved)) {
        std::vector<size_t> sizes;
        sizes.reserve(dead_buffers.size());
        for (id<MTLBuffer> b : dead_buffers) {
          sizes.push_back(static_cast<size_t>([b length]));
        }
        std::vector<id<MTLBuffer>> replacements =
            GraphPrivatePool::instance().acquireBuffers(
                impl_->pool_id, sizes, dev);
        impl_->has_pool_ref = true;

        std::unordered_map<void*, id<MTLBuffer>> remap;
        remap.reserve(dead_buffers.size());
        for (size_t i = 0; i < dead_buffers.size(); ++i) {
          id<MTLBuffer> orig = dead_buffers[i];
          id<MTLBuffer> clone = replacements[i];
          // Preserve initial contents for any static non-allocator argument
          // buffers (e.g. ForeachArguments gpuAddress tables).
          if ([orig contents] && [clone contents]) {
            std::memcpy([clone contents], [orig contents],
                        std::min<size_t>([orig length], [clone length]));
          }
          remap[(__bridge void*)orig] = clone;
          impl_->private_intermediate_buffers.push_back(clone);
        }

        auto replace_buf = [&](id<MTLBuffer>& buf) {
          if (!buf) return;
          auto it = remap.find((__bridge void*)buf);
          if (it != remap.end()) {
            id<MTLBuffer> new_buf = [it->second retain];
            [buf release];
            buf = new_buf;
          }
        };

        for (auto& node : impl_->nodes) {
          if (node.kind == NodeKind::kCompute) {
            for (auto& s : node.slots) {
              if (s.is_buffer) {
                replace_buf(s.buffer);
              }
            }
            replace_buf(node.indirect_buffer);
            for (auto& r : node.used_resources) {
              auto it = remap.find((__bridge void*)r.first);
              if (it != remap.end()) {
                id<MTLResource> new_res = [it->second retain];
                [r.first release];
                r.first = new_res;
              }
            }
          } else if (node.kind == NodeKind::kBlit) {
            replace_buf(node.src_buffer);
            replace_buf(node.dst_buffer);
          } else if (node.kind == NodeKind::kMPSGraph) {
            NSDictionary* new_feeds = remapTensorDataDict(node.feeds, remap);
            [node.feeds release];
            node.feeds = new_feeds;
            NSDictionary* new_results =
                remapTensorDataDict(node.results, remap);
            [node.results release];
            node.results = new_results;
          }
        }
      }
    }

    // 2. Pack all inline setBytes: payloads into one contiguous GPU constant
    //    MTLBuffer (16-byte aligned per slot) so Metal 4 replay binds them via
    //    zero-copy MTLGPUAddress without per-replay byte staging.
    size_t total_const_bytes = 0;
    for (auto& node : impl_->nodes) {
      if (node.kind != NodeKind::kCompute) continue;
      for (auto& s : node.slots) {
        if (s.is_bytes && !s.bytes.empty()) {
          total_const_bytes = (total_const_bytes + 15u) & ~size_t(15u);
          s.constant_offset = total_const_bytes;
          total_const_bytes += s.bytes.size();
        }
      }
    }
    if (total_const_bytes > 0 && dev) {
      const size_t alloc_len = (total_const_bytes + 15u) & ~size_t(15u);
      impl_->constant_buffer = [dev newBufferWithLength:alloc_len
                                                options:MTLResourceStorageModeShared];
      if (!impl_->constant_buffer) {
        TP_THROW(RuntimeError,
                 "MPSCommandGraph failed to allocate constant buffer (",
                 alloc_len, " bytes)");
      }
      auto* dst = static_cast<uint8_t*>([impl_->constant_buffer contents]);
      for (const auto& node : impl_->nodes) {
        if (node.kind != NodeKind::kCompute) continue;
        for (const auto& s : node.slots) {
          if (s.is_bytes && !s.bytes.empty()) {
            std::memcpy(dst + s.constant_offset, s.bytes.data(),
                        s.bytes.size());
          }
        }
      }
    }

    // 3. Precompute static MTLGPUAddress for every compute slot & indirect buf.
    const uint64_t const_base_addr =
        impl_->constant_buffer ? [impl_->constant_buffer gpuAddress] : 0;
    for (auto& node : impl_->nodes) {
      if (node.kind != NodeKind::kCompute) continue;
      for (auto& s : node.slots) {
        if (s.is_buffer && s.buffer) {
          s.gpu_address = [s.buffer gpuAddress] + s.offset;
        } else if (s.is_bytes && impl_->constant_buffer) {
          s.gpu_address = const_base_addr + s.constant_offset;
        }
      }
      if (node.indirect_buffer) {
        node.indirect_gpu_address =
            [node.indirect_buffer gpuAddress] + node.indirect_offset;
      }
    }

    // 4. Build graph-private MTLResidencySet (macOS 15+ / Metal 3.2+ & 4)
    //    covering the constant buffer, private intermediate buffers, and any
    //    referenced allocations/heaps so Metal 4 replay has zero per-dispatch
    //    residency overhead.
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
      if (dev && MPSDevice::getInstance()->caps().hasResidencySet &&
          !impl_->nodes.empty()) {
        std::vector<id<MTLAllocation>> allocs;
        std::unordered_set<void*> seen_allocs;
        auto add_buf_alloc = [&](id<MTLBuffer> buf) {
          if (!buf) return;
          id<MTLAllocation> alloc = [buf heap] ? (id<MTLAllocation>)[buf heap]
                                               : (id<MTLAllocation>)buf;
          void* key = (__bridge void*)alloc;
          if (seen_allocs.insert(key).second) {
            allocs.push_back(alloc);
          }
        };
        add_buf_alloc(impl_->constant_buffer);
        for (const auto& node : impl_->nodes) {
          if (node.kind == NodeKind::kCompute) {
            for (const auto& s : node.slots) {
              if (s.is_buffer) add_buf_alloc(s.buffer);
            }
            add_buf_alloc(node.indirect_buffer);
            for (const auto& r : node.used_resources) {
              if ([r.first conformsToProtocol:@protocol(MTLBuffer)]) {
                add_buf_alloc((id<MTLBuffer>)r.first);
              }
            }
          } else if (node.kind == NodeKind::kBlit) {
            add_buf_alloc(node.src_buffer);
            add_buf_alloc(node.dst_buffer);
          } else if (node.kind == NodeKind::kMPSGraph) {
            for (id key in node.feeds) {
              add_buf_alloc(extractTensorDataBuffer(node.feeds[key]));
            }
            for (id key in node.results) {
              add_buf_alloc(extractTensorDataBuffer(node.results[key]));
            }
          }
        }
        if (!allocs.empty()) {
          MPSCommandGraph::Impl::SharedGraphResidencyPool::instance().acquire(
              dev, allocs, impl_->residency_allocs);
        }
      }
    }
#endif

    // 5. Compute sound data-hazard barrier schedule (enabling concurrent GPU
    //    execution across independent projections such as Q/K/V, gate/up,
    //    Q/K norm, and Q/K RoPE) and pre-encode ONE immutable MTL4CommandBuffer
    //    into a dedicated retained MTL4CommandAllocator so every replay() is a
    //    single zero-encoding queue commit.
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if (dev && !impl_->has_mps_graph_nodes && !impl_->nodes.empty() &&
          MPSDevice::getInstance()->caps().hasMetal4) {
        const size_t n_nodes = impl_->nodes.size();
        impl_->scheduled_barriers.assign(n_nodes, ScheduledBarrier{});
        impl_->node_wave_ids.assign(n_nodes, 0u);
        impl_->barriers_emitted = 0;
        impl_->barriers_elided = 0;
        impl_->barriers_exec_only = 0;
        impl_->barriers_device = 0;

        // Determine which non-constant, non-error buffers appear in >1 node so
        // pipeline reflection is only queried for PSOs that actually share a
        // buffer with another node.
        std::unordered_map<void*, uint32_t> buf_ref_counts;
        auto count_buf = [&](id<MTLBuffer> b) {
          if (!b || b == stream_error_buf) return;
          buf_ref_counts[(__bridge void*)b]++;
        };
        for (const auto& node : impl_->nodes) {
          if (node.kind == NodeKind::kCompute) {
            std::unordered_set<void*> local_seen;
            for (const auto& s : node.slots) {
              if (s.is_buffer && s.buffer && s.buffer != stream_error_buf) {
                if (local_seen.insert((__bridge void*)s.buffer).second) {
                  buf_ref_counts[(__bridge void*)s.buffer]++;
                }
              }
            }
            if (node.indirect_buffer &&
                node.indirect_buffer != stream_error_buf &&
                local_seen.insert((__bridge void*)node.indirect_buffer).second) {
              buf_ref_counts[(__bridge void*)node.indirect_buffer]++;
            }
          } else if (node.kind == NodeKind::kBlit) {
            count_buf(node.src_buffer);
            if (node.dst_buffer != node.src_buffer) {
              count_buf(node.dst_buffer);
            }
          }
        }

        // Formal weak-coherency GPU hazard tracker:
        //  - wave_reads / wave_writes: buffers touched in the active concurrent
        //    wave since the last execution or device barrier.
        //  - unflushed_writes: buffers written since the last
        //    MTL4VisibilityOptionDevice barrier (retained across execution-only
        //    WAR barriers so a subsequent RAW/WAW always flushes device L1/L2).
        std::unordered_set<void*> wave_reads;
        std::unordered_set<void*> wave_writes;
        std::unordered_set<void*> unflushed_writes;
        MTLStages wave_stages = static_cast<MTLStages>(0);
        MTLStages unflushed_stages = static_cast<MTLStages>(0);
        uint32_t current_wave = 0;

        for (size_t i = 0; i < n_nodes; ++i) {
          const auto& node = impl_->nodes[i];
          if (node.kind == NodeKind::kBarrier) {
            const MTLStages all_stages =
                static_cast<MTLStages>(MTLStageDispatch | MTLStageBlit);
            impl_->scheduled_barriers[i] = {
                BarrierPlanKind::kDeviceVisible, all_stages, all_stages};
            impl_->node_wave_ids[i] = current_wave;
            wave_reads.clear();
            wave_writes.clear();
            unflushed_writes.clear();
            wave_stages = static_cast<MTLStages>(0);
            unflushed_stages = static_cast<MTLStages>(0);
            ++current_wave;
            ++impl_->barriers_emitted;
            ++impl_->barriers_device;
            continue;
          }

          std::vector<void*> reads;
          std::vector<void*> writes;
          MTLStages cur_stage = MTLStageDispatch;

          if (node.kind == NodeKind::kCompute) {
            cur_stage = MTLStageDispatch;
            bool shares_any_buf = false;
            uint32_t bytes_mask = 0;
            for (const auto& s : node.slots) {
              if (s.is_bytes && s.index < kMaxComputeBufferSlots) {
                bytes_mask |= (1u << s.index);
              } else if (s.is_buffer && s.buffer &&
                         s.buffer != stream_error_buf) {
                auto it = buf_ref_counts.find((__bridge void*)s.buffer);
                if (it != buf_ref_counts.end() && it->second > 1u) {
                  shares_any_buf = true;
                }
              }
            }

            SlotAccessMask access;
            if (shares_any_buf && node.pso) {
              const uint32_t tg_w = static_cast<uint32_t>(
                  node.threadgroup_size.width * node.threadgroup_size.height *
                  node.threadgroup_size.depth);
              access = PsoAccessCache::instance().lookupOrResolve(
                  dev, node.pso, static_cast<uint8_t>(node.dispatch_kind), tg_w,
                  static_cast<uint32_t>(node.slots.size()), bytes_mask);
            }

            // Build lookup from explicit useResource:usage: annotations if any.
            std::unordered_map<void*, NSUInteger> explicit_usage;
            for (const auto& r : node.used_resources) {
              if (r.first &&
                  (__bridge void*)r.first != (__bridge void*)stream_error_buf) {
                explicit_usage[(__bridge void*)r.first] |=
                    static_cast<NSUInteger>(r.second);
              }
            }

            for (const auto& s : node.slots) {
              if (!s.is_buffer || !s.buffer || s.buffer == stream_error_buf) {
                continue;
              }
              void* bkey = (__bridge void*)s.buffer;
              const uint32_t bit =
                  (s.index < kMaxComputeBufferSlots) ? (1u << s.index) : 0u;
              if (access.known && bit != 0u) {
                if ((access.read_mask & bit) != 0u) {
                  reads.push_back(bkey);
                }
                if ((access.write_mask & bit) != 0u) {
                  writes.push_back(bkey);
                }
                // If reflection didn't list this slot at all, be conservative.
                if (((access.read_mask | access.write_mask) & bit) == 0u) {
                  reads.push_back(bkey);
                  writes.push_back(bkey);
                }
              } else {
                auto uit = explicit_usage.find(bkey);
                if (uit != explicit_usage.end() &&
                    uit->second == MTLResourceUsageRead) {
                  reads.push_back(bkey);
                } else {
                  reads.push_back(bkey);
                  writes.push_back(bkey);
                }
              }
            }
            if (node.indirect_buffer &&
                node.indirect_buffer != stream_error_buf) {
              reads.push_back((__bridge void*)node.indirect_buffer);
            }
            for (const auto& kv : explicit_usage) {
              if (kv.second == 0) {
                reads.push_back(kv.first);
                writes.push_back(kv.first);
              } else {
                if (kv.second & MTLResourceUsageRead) {
                  reads.push_back(kv.first);
                }
                if (kv.second & MTLResourceUsageWrite) {
                  writes.push_back(kv.first);
                }
              }
            }
          } else if (node.kind == NodeKind::kBlit) {
            cur_stage = MTLStageBlit;
            if (node.src_buffer && node.src_buffer != stream_error_buf) {
              reads.push_back((__bridge void*)node.src_buffer);
            }
            if (node.dst_buffer && node.dst_buffer != stream_error_buf) {
              writes.push_back((__bridge void*)node.dst_buffer);
            }
          }

          bool has_raw = false;
          bool has_waw = false;
          bool has_war = false;
          for (void* b : reads) {
            if (unflushed_writes.count(b)) {
              has_raw = true;
              break;
            }
          }
          for (void* b : writes) {
            if (unflushed_writes.count(b)) {
              has_waw = true;
            }
            if (wave_reads.count(b)) {
              has_war = true;
            }
          }

          if (has_raw || has_waw) {
            const MTLStages after =
                static_cast<MTLStages>(unflushed_stages | wave_stages);
            if (after != static_cast<MTLStages>(0)) {
              impl_->scheduled_barriers[i] = {
                  BarrierPlanKind::kDeviceVisible, after, cur_stage};
              ++impl_->barriers_emitted;
              ++impl_->barriers_device;
              ++current_wave;
            }
            wave_reads.clear();
            wave_writes.clear();
            unflushed_writes.clear();
            wave_stages = static_cast<MTLStages>(0);
            unflushed_stages = static_cast<MTLStages>(0);
          } else if (has_war) {
            if (wave_stages != static_cast<MTLStages>(0)) {
              impl_->scheduled_barriers[i] = {
                  BarrierPlanKind::kExecutionOnly, wave_stages, cur_stage};
              ++impl_->barriers_emitted;
              ++impl_->barriers_exec_only;
              ++current_wave;
            }
            wave_reads.clear();
            wave_writes.clear();
            wave_stages = static_cast<MTLStages>(0);
            // Keep unflushed_writes & unflushed_stages intact!
          } else if (wave_stages != static_cast<MTLStages>(0)) {
            ++impl_->barriers_elided;
          }

          impl_->node_wave_ids[i] = current_wave;
          for (void* b : reads) {
            wave_reads.insert(b);
          }
          for (void* b : writes) {
            wave_writes.insert(b);
            unflushed_writes.insert(b);
          }
          wave_stages = static_cast<MTLStages>(wave_stages | cur_stage);
          if (!writes.empty()) {
            unflushed_stages =
                static_cast<MTLStages>(unflushed_stages | cur_stage);
          }
        }

        // Allocate reusable MTL4CommandBuffer + MTL4ArgumentTable + 8-deep
        // MTL4CommandAllocator ring, and eagerly pre-encode slot 0 so replay #0
        // commits immediately.
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4ArgumentTable> arg_table = nil;
        if (cb4) {
          MTL4ArgumentTableDescriptor* adesc =
              [[MTL4ArgumentTableDescriptor new] autorelease];
          adesc.maxBufferBindCount = kMaxComputeBufferSlots;
          NSError* aerr = nil;
          arg_table = [dev newArgumentTableWithDescriptor:adesc error:&aerr];
        }
        bool allocs_ok = (cb4 != nil && arg_table != nil);
        if (allocs_ok) {
          for (size_t i = 0; i < kGraphMTL4AllocatorSlots; ++i) {
            impl_->m4_allocators[i] = [dev newCommandAllocator];
            if (!impl_->m4_allocators[i]) {
              allocs_ok = false;
              break;
            }
          }
        }
        if (allocs_ok) {
          impl_->buildCompiledM4Stream();
          impl_->encodeMetal4Locked(
              cb4, (id<MTL4CommandAllocator>)impl_->m4_allocators[0], arg_table);
          impl_->m4_cmd_buffer = cb4;
          impl_->m4_arg_table = arg_table;
          impl_->m4_cursor = 0;
          impl_->m4_preencoded = true;
          impl_->m4_slot0_ready = true;
          impl_->uses_metal4 = true;
        } else {
          for (size_t i = 0; i < kGraphMTL4AllocatorSlots; ++i) {
            if (impl_->m4_allocators[i]) {
              [impl_->m4_allocators[i] release];
              impl_->m4_allocators[i] = nil;
            }
          }
          [arg_table release];
          [cb4 release];
        }
      }
    }
#endif

    impl_->captured = true;
  }
}

void MPSCommandGraph::instantiate() {
  // Graph executable, constant buffer, residency set, and Metal 4 command
  // allocator ring are eagerly finalized in capture_end().
}

void MPSCommandGraph::replay(int32_t stream_id) {
  std::lock_guard<std::mutex> glock(impl_->graph_mutex);
  if (impl_->capturing) {
    TP_THROW(RuntimeError,
             "Cannot replay an MPSCommandGraph while it is still capturing");
  }
  if (!impl_->captured) {
    TP_THROW(RuntimeError,
             "Cannot replay an MPSCommandGraph before capture_end()");
  }
  if (impl_->nodes.empty()) {
    return;
  }

  MPSStream* target = (stream_id >= 0)
      ? getStreamFromStream(
            Stream(Stream::UNSAFE, Device(DeviceType::MPS, 0), stream_id))
      : getCurrentMPSStream();
  if (!target) {
    TP_THROW(RuntimeError, "Failed to resolve MPS stream for graph replay");
  }
  if (target->isCapturing()) {
    TP_THROW(RuntimeError,
             "Cannot replay an MPSCommandGraph onto a stream that is "
             "currently capturing");
  }

  @autoreleasepool {
    // Primary fast path: Metal 4 unified single-encoder replay with
    // precomputed data-hazard barrier elision (concurrent GPU dispatch) and
    // 8-deep allocator ring. Wait on any in-flight allocator fence and encode
    // graph-private Metal 4 command storage BEFORE acquiring target->mutex()
    // so fence waits never re-enter target->mutex() and stream lock hold time
    // is minimized to the final queue commit.
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if (impl_->uses_metal4 && impl_->m4_cmd_buffer && target->hasMetal4()) {
        // Guard cross-stream replay of the same graph so two streams cannot
        // concurrently mutate graph-private intermediate buffers.
        if (impl_->m4_last_stream && impl_->m4_last_stream != target &&
            impl_->m4_last_fence >
                impl_->m4_last_stream->completedFenceValue()) {
          impl_->m4_last_stream->waitForFenceValue(impl_->m4_last_fence);
        }

        const size_t slot = impl_->m4_cursor % kGraphMTL4AllocatorSlots;
        id<MTL4CommandBuffer> cb4 =
            (id<MTL4CommandBuffer>)impl_->m4_cmd_buffer;

        if (impl_->m4_slot0_ready && slot == 0) {
          impl_->m4_slot0_ready = false;
        } else {
          if (impl_->m4_allocator_streams[slot] &&
              impl_->m4_allocator_fences[slot] >
                  impl_->m4_allocator_streams[slot]->completedFenceValue()) {
            impl_->m4_allocator_streams[slot]->waitForFenceValue(
                impl_->m4_allocator_fences[slot]);
          }
          impl_->encodeMetal4Locked(
              cb4,
              (id<MTL4CommandAllocator>)impl_->m4_allocators[slot],
              (id<MTL4ArgumentTable>)impl_->m4_arg_table);
        }

        uint64_t fence = 0;
        {
          std::lock_guard<std::mutex> slock(target->mutex());
          fence = target->commitExternalMTL4CommandBuffer(cb4);
        }
        impl_->m4_allocator_fences[slot] = fence;
        impl_->m4_allocator_streams[slot] = target;
        impl_->m4_last_fence = fence;
        impl_->m4_last_stream = target;
        impl_->m4_cursor++;
        return;
      }
    }
#endif

    // Metal 3.2 fallback (and mixed graphs with MPSGraph nodes): replay all
    // consecutive compute dispatches inside one coalesced encoder, with zero
    // Python, dispatcher, or graph-cache overhead.
    std::lock_guard<std::mutex> slock(target->mutex());
    id<MTLComputePipelineState> last_pso = nil;
    for (const auto& node : impl_->nodes) {
      if (node.kind == NodeKind::kCompute) {
        id<MTLComputeCommandEncoder> enc = target->commandEncoder();
        if (node.pso != last_pso) {
          [enc setComputePipelineState:node.pso];
          last_pso = node.pso;
        }
        for (const auto& s : node.slots) {
          if (s.is_buffer && s.buffer) {
            [enc setBuffer:s.buffer offset:s.offset atIndex:s.index];
          } else if (s.is_bytes && impl_->constant_buffer) {
            [enc setBuffer:impl_->constant_buffer
                    offset:s.constant_offset
                   atIndex:s.index];
          }
        }
        for (const auto& tg : node.tg_mem) {
          [enc setThreadgroupMemoryLength:tg.length atIndex:tg.index];
        }
        for (const auto& r : node.used_resources) {
          [enc useResource:r.first usage:r.second];
        }
        switch (node.dispatch_kind) {
          case DispatchKind::kThreads:
            [enc dispatchThreads:node.grid_size
           threadsPerThreadgroup:node.threadgroup_size];
            break;
          case DispatchKind::kThreadgroups:
            [enc dispatchThreadgroups:node.grid_size
                threadsPerThreadgroup:node.threadgroup_size];
            break;
          case DispatchKind::kIndirect:
            [enc dispatchThreadgroupsWithIndirectBuffer:node.indirect_buffer
                                   indirectBufferOffset:node.indirect_offset
                                  threadsPerThreadgroup:node.threadgroup_size];
            break;
        }
      } else if (node.kind == NodeKind::kBlit) {
        last_pso = nil;
        target->copyMTL4(node.src_buffer, node.dst_buffer, node.blit_length,
                         node.src_offset, node.dst_offset);
      } else if (node.kind == NodeKind::kBarrier) {
        id<MTLComputeCommandEncoder> enc = target->commandEncoder();
        [enc memoryBarrierWithScope:node.barrier_scope];
      } else if (node.kind == NodeKind::kMPSGraph) {
        target->endKernelCoalescing();
        last_pso = nil;
        target->encodeMPSGraphLocked(node.mps_graph, node.feeds, node.results);
      }
    }
    target->synchronize(SyncType::COMMIT);
  }
}

void MPSCommandGraph::stage_and_launch(const std::vector<Tensor>& static_inputs,
                                       const std::vector<Tensor>& inputs,
                                       int32_t stream_id) {
  if (static_inputs.size() != inputs.size()) {
    TP_THROW(ValueError, "stage_and_launch expected ", static_inputs.size(),
             " inputs, got ", inputs.size());
  }
  MPSStream* target = (stream_id >= 0)
      ? getStreamFromStream(
            Stream(Stream::UNSAFE, Device(DeviceType::MPS, 0), stream_id))
      : getCurrentMPSStream();
  bool use_m4_staging = false;
  {
    std::lock_guard<std::mutex> glock(impl_->graph_mutex);
    use_m4_staging =
        impl_->uses_metal4 && impl_->m4_preencoded && target && target->hasMetal4();
  }
  for (size_t i = 0; i < static_inputs.size(); ++i) {
    const Tensor& dst = static_inputs[i];
    const Tensor& src = inputs[i];
    const size_t nbytes =
        static_cast<size_t>(dst.numel()) * static_cast<size_t>(dst.itemsize());
    if (nbytes == 0) {
      continue;
    }
    if (dst.device().is_mps() && src.device().is_mps() &&
        dst.dtype() == src.dtype() && dst.numel() == src.numel() &&
        dst.is_contiguous() && src.is_contiguous() &&
        dst.storage_offset() == 0 && src.storage_offset() == 0) {
      void* src_buf = getMTLBufferFromPointer(src.data_ptr());
      void* dst_buf = getMTLBufferFromPointer(dst.data_ptr());
      if (src_buf && dst_buf && target) {
        if (use_m4_staging) {
          // Stage directly on the Metal 4 command lane so the immediately
          // following Metal 4 graph replay avoids a Metal 3 -> Metal 4 bridge.
          std::lock_guard<std::mutex> slock(target->mutex());
          @autoreleasepool {
            target->copyMTL4((__bridge id<MTLBuffer>)src_buf,
                             (__bridge id<MTLBuffer>)dst_buf,
                             nbytes, 0, 0);
          }
        } else {
          target->copy((__bridge id<MTLBuffer>)src_buf,
                       (__bridge id<MTLBuffer>)dst_buf,
                       nbytes, 0, 0, SyncType::NONE);
        }
        continue;
      }
    }
    const_cast<Tensor&>(dst).copy_(src);
  }
  replay(stream_id);
}

void MPSCommandGraph::reset() {
  std::lock_guard<std::mutex> glock(impl_->graph_mutex);
  if (impl_->capturing && impl_->capture_stream) {
    std::lock_guard<std::mutex> slock(impl_->capture_stream->mutex());
    impl_->capture_stream->endGraphCapture();
    impl_->capturing = false;
    impl_->capture_stream = nullptr;
  }
  if (impl_->registered_global_guard) {
    g_global_capture_count.fetch_sub(1, std::memory_order_acq_rel);
    impl_->registered_global_guard = false;
  }
  if (impl_->capture_encoder) {
    [impl_->capture_encoder release];
    impl_->capture_encoder = nil;
  }
  impl_->releaseAllResources();
}

uint64_t MPSCommandGraph::pool_id() const {
  return impl_->pool_id;
}

bool MPSCommandGraph::is_captured() const {
  return impl_->captured;
}

bool MPSCommandGraph::is_capturing() const {
  return impl_->capturing;
}

size_t MPSCommandGraph::num_nodes() const {
  return impl_->nodes.size();
}

bool MPSCommandGraph::uses_metal4_replay() const {
  return impl_->uses_metal4;
}

bool MPSCommandGraph::uses_preencoded_metal4() const {
  return impl_->m4_preencoded;
}

size_t MPSCommandGraph::num_barriers_emitted() const {
  return impl_->barriers_emitted;
}

size_t MPSCommandGraph::num_barriers_elided() const {
  return impl_->barriers_elided;
}

void MPSCommandGraph::enable_debug_mode() {
  impl_->debug_mode = true;
}

void MPSCommandGraph::debug_dump(const std::string& path) const {
  std::lock_guard<std::mutex> glock(impl_->graph_mutex);
  std::ofstream out(path);
  if (!out) {
    TP_THROW(RuntimeError, "Failed to open graph debug dump path: ", path);
  }
  out << "digraph MPSCommandGraph {\n";
  out << "  label=\"MPSCommandGraph (nodes=" << impl_->nodes.size()
      << ", metal4=" << (impl_->uses_metal4 ? "true" : "false")
      << ", preencoded=" << (impl_->m4_preencoded ? "true" : "false")
      << ", barriers_emitted=" << impl_->barriers_emitted
      << " [dev=" << impl_->barriers_device
      << ", exec=" << impl_->barriers_exec_only << "]"
      << ", barriers_elided=" << impl_->barriers_elided
      << ", pool=" << impl_->pool_id << ")\";\n";
  for (size_t i = 0; i < impl_->nodes.size(); ++i) {
    const auto& n = impl_->nodes[i];
    const uint32_t wave =
        (i < impl_->node_wave_ids.size()) ? impl_->node_wave_ids[i] : 0u;
    out << "  n" << i << " [label=\"#" << i << " [W" << wave << "] ";
    switch (n.kind) {
      case NodeKind::kCompute:
        out << "Compute (slots=" << n.slots.size() << ", grid="
            << n.grid_size.width << "x" << n.grid_size.height << "x"
            << n.grid_size.depth << ")";
        break;
      case NodeKind::kBlit:
        out << "Blit (" << n.blit_length << " B)";
        break;
      case NodeKind::kBarrier:
        out << "Barrier";
        break;
      case NodeKind::kMPSGraph:
        out << "MPSGraph";
        break;
    }
    out << "\"];\n";
    if (i > 0) {
      out << "  n" << (i - 1) << " -> n" << i << ";\n";
    }
  }
  out << "}\n";
}

void mpsRegisterPsoAccessMask(void* pso,
                              uint32_t read_mask,
                              uint32_t write_mask) {
  if (!pso) {
    return;
  }
  PsoAccessCache::instance().registerMask(
      (__bridge id<MTLComputePipelineState>)pso, read_mask, write_mask);
}

MPSSlotAccessMask mpsLookupPsoAccessMask(void* device,
                                         void* pso,
                                         uint8_t dispatch_kind,
                                         uint32_t tg_width,
                                         uint32_t slot_count,
                                         uint32_t bytes_mask,
                                         bool allow_probe) {
  MPSSlotAccessMask out;
  if (!pso) {
    return out;
  }
  const SlotAccessMask m =
      allow_probe && device
          ? PsoAccessCache::instance().lookupOrResolve(
                (__bridge id<MTLDevice>)device,
                (__bridge id<MTLComputePipelineState>)pso,
                dispatch_kind,
                tg_width,
                slot_count,
                bytes_mask)
          : PsoAccessCache::instance().lookupCached(
                (__bridge id<MTLComputePipelineState>)pso);
  out.read_mask = m.read_mask;
  out.write_mask = m.write_mask;
  out.known = m.known;
  return out;
}

} // namespace mps
} // namespace tensorplay
