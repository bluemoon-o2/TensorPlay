#pragma once

#include <Metal/Metal.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "Macros.h"

namespace tensorplay {
namespace mps {

typedef id<MTLLibrary> MTLLibrary_t;
typedef id<MTLFunction> MTLFunction_t;
typedef id<MTLComputePipelineState> MTLComputePipelineState_t;

// Lightweight C++ builder for Metal function-constant specialization.
// Computes a deterministic pipeline cache key and materializes an
// MTLFunctionConstantValues object only on cache misses.
class P10_API FunctionConstantSpec {
 public:
  FunctionConstantSpec() = default;

  FunctionConstantSpec& setBool(uint32_t index, bool value);
  FunctionConstantSpec& setInt32(uint32_t index, int32_t value);
  FunctionConstantSpec& setUInt32(uint32_t index, uint32_t value);
  FunctionConstantSpec& setInt64(uint32_t index, int64_t value);
  FunctionConstantSpec& setUInt64(uint32_t index, uint64_t value);
  FunctionConstantSpec& setFloat(uint32_t index, float value);

  bool empty() const {
    return entries_.empty();
  }

  // Deterministic cache key combining `fname` with all (index, type, bits)
  // constants in sorted index order.
  std::string cacheKey(const std::string& fname) const;

  // Allocates and populates a new (retained) MTLFunctionConstantValues; caller
  // must release it.
  MTLFunctionConstantValues* build() const;

 private:
  enum class Kind : uint8_t {
    Bool = 0,
    Int32 = 1,
    UInt32 = 2,
    Int64 = 3,
    UInt64 = 4,
    Float = 5,
  };

  struct Entry {
    uint32_t index = 0;
    Kind kind = Kind::UInt32;
    uint64_t bits = 0;
  };

  FunctionConstantSpec& setEntry(uint32_t index, Kind kind, uint64_t bits);

  std::vector<Entry> entries_;
};

// Loads a precompiled Metal shader library (sidecar mps_shaders.metallib plus
// optional Metal 4.0 overlay mps_shaders_m4.metallib, or embedded byte arrays)
// or a staged runtime shader source bundle (mps_shaders_src/manifest.txt),
// caches compute pipeline states in memory, and optionally persists compiled
// binaries to disk via Metal 4 MTL4Compiler / MTL4Archive or Metal 3.2
// MTLBinaryArchive.
class P10_API MetalShaderLibrary {
 public:
  explicit MetalShaderLibrary(const std::string& path);
  explicit MetalShaderLibrary(const unsigned char* data, unsigned long size);
  ~MetalShaderLibrary();

  MetalShaderLibrary(const MetalShaderLibrary&) = delete;
  MetalShaderLibrary& operator=(const MetalShaderLibrary&) = delete;

  // Returns (and caches) the compute pipeline state for `fname`.
  MTLComputePipelineState_t getPipelineStateForFunc(const std::string& fname);

  // Returns (and caches under `cache_key`) a function-constant-specialized
  // compute pipeline state for `fname`.
  MTLComputePipelineState_t getPipelineStateForFunc(
      const std::string& fname,
      MTLFunctionConstantValues* constants,
      const std::string& cache_key);

  // Convenience overload accepting a FunctionConstantSpec; checks the cache
  // before allocating MTLFunctionConstantValues.
  MTLComputePipelineState_t getPipelineStateForFunc(
      const std::string& fname,
      const FunctionConstantSpec& constants);

  // Whether `fname` exists in the bundled or registered libraries.
  bool hasFunction(const std::string& fname);

  // Returns a new (retained) function for `fname`; caller must release it.
  MTLFunction_t getFunction(const std::string& fname);

  // Registers an additional runtime-compiled MTLLibrary (retained by this
  // registry) so kernels and compiler codegen can dispatch through the same
  // pipeline cache.
  void registerLibrary(MTLLibrary_t library);

  // Releases all registered runtime libraries and evicts pipelines cached from
  // them. Bundled library pipelines are preserved.
  void clearRegisteredLibraries();

  // Initializes persistent disk pipeline caching for this library unless
  // disabled by TP_MPS_PIPELINE_CACHE=0. When `cache_path_override` is empty,
  // uses TP_MPS_PIPELINE_CACHE or defaults to
  // ~/.cache/tensorplay/metal_pipelines.metallib.
  void enablePipelineCache(const std::string& cache_path_override = "");

  // Flushes newly compiled bundled pipelines to the disk archive if dirty.
  // Safe to call at any time; failures are non-fatal.
  void flushPipelineCache();

  bool isPipelineCacheEnabled() const;
  std::string pipelineCachePath() const;

  // Whether the live runtime macOS & Metal device support Metal 4.0 shaders.
  static bool supportsMetal4();

  // Whether a companion Metal 4.0 overlay library (e.g. mps_shaders_m4.metallib)
  // is currently loaded alongside the base Metal 3.2 library.
  bool hasMetal4Library() const;

  // Loads an optional companion Metal 4.0 overlay metallib when live runtime
  // supportsMetal4() is true. Non-fatal on failure so callers fall back cleanly
  // to the Metal 3.2 base library.
  bool loadMetal4Overlay(const std::string& m4_path);
  bool loadMetal4OverlayData(const unsigned char* data, unsigned long size);

  // The process-lifetime bundled shader library.
  static MetalShaderLibrary& getBundledLibrary();

 private:
  struct CachedPipeline {
    MTLComputePipelineState_t pso = nil;
    bool from_registered = false;
  };

  void loadFromSourceBundle(const std::string& manifest_path);
  void indexBundledLibrary(MTLLibrary_t lib, bool overwrite = false);
  void attachMetal4OverlayLocked(MTLLibrary_t lib,
                                 const std::string& m4_fingerprint);

  MTLFunction_t findFunctionLocked(
      const std::string& fname,
      MTLFunctionConstantValues* constants,
      NSError** error_out,
      bool* from_registered_out = nullptr,
      MTLLibrary_t* owner_lib_out = nullptr) const;

  MTLComputePipelineState_t compilePipelineLocked(
      const std::string& fname,
      MTLFunction_t func,
      MTLLibrary_t owner_lib,
      MTLFunctionConstantValues* constants,
      bool from_registered,
      NSError** error_out);

  void initPipelineCacheLocked(const std::string& cache_path_override);
  void flushPipelineCacheLocked();
  void releaseArchiveHandlesLocked();

  // Offline dual-standard libraries: base_library_ (Metal 3.2, loaded
  // unconditionally) and optional m4_library_ (Metal 4.0 overlay, loaded only
  // when live runtime supportsMetal4() is true and checked before
  // base_library_). Runtime source-bundle units live in bundled_libraries_.
  MTLLibrary_t base_library_ = nil;
  MTLLibrary_t m4_library_ = nil;
  std::vector<MTLLibrary_t> bundled_libraries_;
  std::unordered_map<std::string, MTLLibrary_t> func_to_bundled_lib_;
  std::string source_fingerprint_;

  mutable std::mutex mutex_;
  std::vector<MTLLibrary_t> registered_libraries_;
  std::unordered_map<std::string, CachedPipeline> pipeline_cache_;

  // Persistent disk pipeline cache state (protected by mutex_).
  bool disk_cache_enabled_ = false;
  bool use_mtl4_cache_ = false;
  bool archive_dirty_ = false;
  std::string archive_path_;
  std::string delta_archive_path_;
  std::string stamp_path_;
  std::string expected_stamp_prefix_;
  size_t prev_archived_count_ = 0;
  size_t mtl4_compiled_count_ = 0;

  // Retained Objective-C archive/compiler handles (opaque `id` for Metal 4
  // types so this header compiles cleanly across macOS 15+ and macOS 26+/27+).
  id mtl4_compiler_ = nil;
  id mtl4_serializer_ = nil;
  id mtl4_archive_ = nil;
  id mtl4_delta_archive_ = nil;
  id<MTLBinaryArchive> binary_archive_ = nil;
};

} // namespace mps
} // namespace tensorplay
