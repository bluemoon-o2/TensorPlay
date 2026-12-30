#include "backend/mps/MPSShaderCompiler.h"

#include "Exception.h"

#ifdef USE_MPS

#include <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"

namespace tensorplay {
namespace mps {

namespace {

std::vector<std::string> function_names(MTLLibrary_t library) {
  std::vector<std::string> names;
  for (NSString* name in [library functionNames]) {
    names.emplace_back([name UTF8String]);
  }
  return names;
}

MTLLanguageVersion resolve_language_version(const std::string& version) {
  if (version == "4.0" || version == "4" || version == "metal4.0") {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      return MTLLanguageVersion4_0;
    }
#endif
    return MTLLanguageVersion3_2;
  }
  if (version.empty() || version == "3.2" || version == "metal3.2") {
    return MTLLanguageVersion3_2;
  }
  TP_THROW(ValueError,
           "Unsupported Metal shading language version: '",
           version,
           "' (supported: '3.2', '4.0')");
}

struct BoundMetalBuffer {
  id<MTLBuffer> buffer = nil;
  NSUInteger byte_offset = 0;
};

BoundMetalBuffer resolve_tensor_buffer(const Tensor& t,
                                       const char* op_name,
                                       uint32_t slot) {
  if (!t.defined() || !t.device().is_mps()) {
    TP_THROW(RuntimeError,
             op_name,
             ": buffer argument at slot ",
             slot,
             " must be a defined MPS tensor");
  }
  if (!t.is_contiguous()) {
    TP_THROW(RuntimeError,
             op_name,
             ": buffer argument at slot ",
             slot,
             " must be contiguous");
  }
  const size_t byte_offset =
      static_cast<size_t>(t.storage_offset()) * t.itemsize();
  const auto* data_bytes = static_cast<const uint8_t*>(t.data_ptr());
  const void* base_ptr =
      (data_bytes != nullptr) ? static_cast<const void*>(data_bytes - byte_offset)
                              : nullptr;
  void* raw_buf = getMTLBufferFromPointer(base_ptr);
  if (!raw_buf && byte_offset == 0) {
    raw_buf = getMTLBufferFromPointer(t.data_ptr());
  }
  if (!raw_buf) {
    TP_THROW(RuntimeError,
             op_name,
             ": MPS tensor at slot ",
             slot,
             " is not backed by the MPS allocator");
  }
  return BoundMetalBuffer{(__bridge id<MTLBuffer>)raw_buf,
                          static_cast<NSUInteger>(byte_offset)};
}

MTLSize compute_auto_threadgroup(id<MTLComputePipelineState> pso,
                                 std::array<uint64_t, 3> grid) {
  const NSUInteger max_threads =
      std::max<NSUInteger>(1, [pso maxTotalThreadsPerThreadgroup]);
  const NSUInteger gx = static_cast<NSUInteger>(std::max<uint64_t>(grid[0], 1));
  const NSUInteger gy = static_cast<NSUInteger>(std::max<uint64_t>(grid[1], 1));
  const NSUInteger gz = static_cast<NSUInteger>(std::max<uint64_t>(grid[2], 1));
  const NSUInteger tgx = std::min<NSUInteger>(gx, max_threads);
  const NSUInteger tgy =
      std::min<NSUInteger>(gy, std::max<NSUInteger>(1, max_threads / tgx));
  const NSUInteger tgz = std::min<NSUInteger>(
      gz, std::max<NSUInteger>(1, max_threads / (tgx * tgy)));
  return MTLSizeMake(tgx, tgy, tgz);
}

} // namespace

std::vector<std::string> compileShaderSource(const std::string& source) {
  return compileShaderSource(source, ShaderCompileOptions{});
}

std::vector<std::string> compileShaderSource(
    const std::string& source,
    const ShaderCompileOptions& compile_options) {
  @autoreleasepool {
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    options.languageVersion =
        resolve_language_version(compile_options.language_version);
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
      options.mathMode =
          compile_options.fast_math ? MTLMathModeFast : MTLMathModeSafe;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      options.fastMathEnabled = compile_options.fast_math ? YES : NO;
#pragma clang diagnostic pop
    }

    NSError* error = nil;
    NSString* text = [NSString stringWithUTF8String:source.c_str()];
    MTLLibrary_t library = [MPSDevice::getInstance()->device()
        newLibraryWithSource:text
                     options:options
                       error:&error];
    [options release];
    if (error && !library) {
      checkMPS(error, "compile Metal shader source");
    }
    if (!library) {
      TP_THROW(RuntimeError,
               "Metal returned no library for the compiled shader source");
    }

    std::vector<std::string> names = function_names(library);
    MetalShaderLibrary::getBundledLibrary().registerLibrary(library);
    [library release];
    return names;
  }
}

std::vector<std::string> loadMetallib(const std::string& path) {
  @autoreleasepool {
    NSError* error = nil;
    NSString* file = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:file];
    MTLLibrary_t library = [MPSDevice::getInstance()->device()
        newLibraryWithURL:url
                    error:&error];
    if (error) {
      checkMPS(error, "load Metal library");
    }
    if (!library) {
      TP_THROW(RuntimeError, "Metal returned no library for ", path);
    }

    std::vector<std::string> names = function_names(library);
    MetalShaderLibrary::getBundledLibrary().registerLibrary(library);
    [library release];
    return names;
  }
}

bool hasShaderFunction(const std::string& name) {
  return MetalShaderLibrary::getBundledLibrary().hasFunction(name);
}

void emptyShaderCache() {
  MetalShaderLibrary::getBundledLibrary().clearRegisteredLibraries();
}

void launchCompiledShader(
    const std::string& function_name,
    const std::vector<ShaderBufferArg>& buffers,
    const std::vector<ShaderScalarArg>& scalars,
    std::array<uint64_t, 3> grid,
    std::array<uint64_t, 3> threadgroup,
    std::optional<Stream> stream,
    bool dispatch_threadgroups,
    const std::vector<ShaderThreadgroupMemoryArg>& threadgroup_memory) {
  if (grid[0] == 0 || grid[1] == 0 || grid[2] == 0) {
    return;
  }

  std::vector<std::pair<uint32_t, BoundMetalBuffer>> bound_buffers;
  bound_buffers.reserve(buffers.size());
  for (const auto& arg : buffers) {
    bound_buffers.emplace_back(
        arg.index,
        resolve_tensor_buffer(arg.tensor, "launchCompiledShader", arg.index));
  }

  MPSStream* mps_stream =
      stream.has_value() ? getStreamFromStream(*stream) : getCurrentMPSStream();
  id<MTLDevice> device = MPSDevice::getInstance()->device();
  id<MTLComputePipelineState> pso = [MetalShaderLibrary::getBundledLibrary()
      .getPipelineStateForFunc(function_name) retain];

  @try {
    const MTLSize grid_size = MTLSizeMake(
        static_cast<NSUInteger>(grid[0]),
        static_cast<NSUInteger>(grid[1]),
        static_cast<NSUInteger>(grid[2]));
    const bool auto_tg =
        (threadgroup[0] == 0 && threadgroup[1] == 0 && threadgroup[2] == 0);
    const NSUInteger max_tg_threads =
        std::max<NSUInteger>(1, [pso maxTotalThreadsPerThreadgroup]);
    const MTLSize tg_size =
        auto_tg
            ? (dispatch_threadgroups
                   ? MTLSizeMake(std::min<NSUInteger>(256, max_tg_threads), 1, 1)
                   : compute_auto_threadgroup(pso, grid))
            : MTLSizeMake(
                  static_cast<NSUInteger>(std::max<uint64_t>(threadgroup[0], 1)),
                  static_cast<NSUInteger>(std::max<uint64_t>(threadgroup[1], 1)),
                  static_cast<NSUInteger>(std::max<uint64_t>(threadgroup[2], 1)));

    const NSUInteger total_tg_threads =
        tg_size.width * tg_size.height * tg_size.depth;
    if (total_tg_threads > max_tg_threads) {
      TP_THROW(ValueError,
               "launchCompiledShader: threadgroup size (",
               tg_size.width,
               ", ",
               tg_size.height,
               ", ",
               tg_size.depth,
               ") exceeds pipeline maxTotalThreadsPerThreadgroup (",
               static_cast<unsigned long>(max_tg_threads),
               ") for ",
               function_name);
    }

    run_serialized(mps_stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mps_stream->commandEncoder();
        [encoder setComputePipelineState:pso];

        for (const auto& [slot, bound] : bound_buffers) {
          [encoder setBuffer:bound.buffer offset:bound.byte_offset atIndex:slot];
        }

        for (const auto& scalar : scalars) {
          if (scalar.bytes.empty()) {
            continue;
          }
          if (scalar.bytes.size() <= 4096) {
            [encoder setBytes:scalar.bytes.data()
                       length:scalar.bytes.size()
                      atIndex:scalar.index];
          } else {
            id<MTLBuffer> tmp =
                [[device newBufferWithBytes:scalar.bytes.data()
                                     length:scalar.bytes.size()
                                    options:MTLResourceStorageModeShared]
                    autorelease];
            if (!tmp) {
              TP_THROW(RuntimeError,
                       "launchCompiledShader: failed to allocate scalar buffer "
                       "at slot ",
                       scalar.index);
            }
            [encoder setBuffer:tmp offset:0 atIndex:scalar.index];
          }
        }

        for (const auto& tg_mem : threadgroup_memory) {
          if (tg_mem.length > 0) {
            [encoder setThreadgroupMemoryLength:tg_mem.length
                                        atIndex:tg_mem.index];
          }
        }

        if (dispatch_threadgroups) {
          [encoder dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
        } else {
          [encoder dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
        }
      }
    });
  } @finally {
    [pso release];
  }
}

void launchCompiledShader(
    const std::string& function_name,
    const std::vector<Tensor>& buffers,
    const std::vector<std::vector<uint8_t>>& scalars,
    std::array<uint64_t, 3> grid,
    std::array<uint64_t, 3> threadgroup,
    std::optional<Stream> stream,
    bool dispatch_threadgroups) {
  std::vector<ShaderBufferArg> buffer_args;
  buffer_args.reserve(buffers.size());
  uint32_t slot = 0;
  for (const Tensor& t : buffers) {
    buffer_args.push_back(ShaderBufferArg{slot++, t});
  }

  std::vector<ShaderScalarArg> scalar_args;
  scalar_args.reserve(scalars.size());
  for (const auto& bytes : scalars) {
    scalar_args.push_back(ShaderScalarArg{slot++, bytes});
  }

  launchCompiledShader(function_name,
                       buffer_args,
                       scalar_args,
                       grid,
                       threadgroup,
                       stream,
                       dispatch_threadgroups,
                       {});
}

} // namespace mps
} // namespace tensorplay

#endif // USE_MPS
