#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "Macros.h"
#include "Stream.h"
#include "Tensor.h"

namespace tensorplay {
namespace mps {

// Compilation options for runtime Metal shader source compilation.
struct ShaderCompileOptions {
  // Target Metal Shading Language version: "3.2" (default) or "4.0" (when
  // supported by the active SDK/device; falls back to "3.2" if unavailable).
  std::string language_version = "3.2";
  // Enables fast floating-point math optimizations (MTLMathModeFast).
  bool fast_math = true;
};

// Tensor buffer binding at an explicit Metal [[buffer(index)]] slot.
struct ShaderBufferArg {
  uint32_t index = 0;
  Tensor tensor;
};

// Raw scalar byte payload bound at an explicit Metal [[buffer(index)]] slot.
struct ShaderScalarArg {
  uint32_t index = 0;
  std::vector<uint8_t> bytes;

  template <typename T>
  static ShaderScalarArg from(uint32_t slot, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>,
                  "ShaderScalarArg value must be trivially copyable");
    ShaderScalarArg arg;
    arg.index = slot;
    arg.bytes.resize(sizeof(T));
    std::memcpy(arg.bytes.data(), &value, sizeof(T));
    return arg;
  }
};

// Optional threadgroup memory allocation at [[threadgroup(index)]].
struct ShaderThreadgroupMemoryArg {
  uint32_t index = 0;
  size_t length = 0;
};

// Compiles Metal source with modern defaults (MSL 3.2, fast math enabled) and
// registers the resulting library in MetalShaderLibrary::getBundledLibrary()
// so all defined kernels are immediately dispatchable. Returns the function
// names defined by the library; throws with Metal's diagnostic on failure.
P10_API std::vector<std::string> compileShaderSource(const std::string& source);

// Compiles Metal source with explicit ShaderCompileOptions and registers the
// resulting library in MetalShaderLibrary::getBundledLibrary().
P10_API std::vector<std::string> compileShaderSource(
    const std::string& source,
    const ShaderCompileOptions& options);

// Loads a precompiled .metallib from `path` and registers it in
// MetalShaderLibrary::getBundledLibrary(). Returns the function names defined
// by the library.
P10_API std::vector<std::string> loadMetallib(const std::string& path);

// Whether `name` resolves to a function in the bundled library or in any
// runtime-compiled/loaded library.
P10_API bool hasShaderFunction(const std::string& name);

// Releases every library added by compileShaderSource()/loadMetallib() and
// evicts their cached pipelines. The bundled kernel library is unaffected.
P10_API void emptyShaderCache();

// Dispatches a compiled Metal compute kernel (from either the bundled library
// or a runtime-registered library) on the target MPS stream (or the calling
// thread's current MPS stream when `stream` is empty).
//
// - `grid`: total thread counts in {x, y, z} when `dispatch_threadgroups` is
//   false, or threadgroup counts when `dispatch_threadgroups` is true.
// - `threadgroup`: threads per threadgroup in {x, y, z}; passing {0, 0, 0}
//   chooses a pipeline-bounded threadgroup shape automatically.
P10_API void launchCompiledShader(
    const std::string& function_name,
    const std::vector<ShaderBufferArg>& buffers,
    const std::vector<ShaderScalarArg>& scalars,
    std::array<uint64_t, 3> grid,
    std::array<uint64_t, 3> threadgroup = {0, 0, 0},
    std::optional<Stream> stream = std::nullopt,
    bool dispatch_threadgroups = false,
    const std::vector<ShaderThreadgroupMemoryArg>& threadgroup_memory = {});

// Convenience overload binding `buffers` sequentially at slots
// [0 .. buffers.size()-1] and `scalars` at
// [buffers.size() .. buffers.size()+scalars.size()-1].
P10_API void launchCompiledShader(
    const std::string& function_name,
    const std::vector<Tensor>& buffers,
    const std::vector<std::vector<uint8_t>>& scalars,
    std::array<uint64_t, 3> grid,
    std::array<uint64_t, 3> threadgroup = {0, 0, 0},
    std::optional<Stream> stream = std::nullopt,
    bool dispatch_threadgroups = false);

} // namespace mps
} // namespace tensorplay
