#pragma once

#include "Allocator.h"
#include "Device.h"
#include "Macros.h"

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef __OBJC__
// Metal.h pulls in Foundation.h, which transitively includes CarbonCore
// headers that emit -Wdeprecated-declarations on recent macOS SDKs; scope the
// suppression strictly to the system include.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <Metal/Metal.h>
#pragma clang diagnostic pop
typedef id<MTLDevice> MTLDevice_t;
#else
typedef void* MTLDevice_t;
#endif

namespace tensorplay {
namespace mps {

// Modern macOS 15+ baseline version checks for SDK-gated features.
enum class MacOSVersion : uint32_t {
  MACOS_15_0 = 1500,
  MACOS_26_0 = 2600,
  MACOS_26_2 = 2602,
  MACOS_27_0 = 2700,
};

// Apple Silicon GPU family identifiers (matching MTLGPUFamilyApple*).
enum class AppleGPUFamily : uint32_t {
  APPLE_7_PLUS = 1007,   // M1
  APPLE_8_PLUS = 1008,   // M2
  APPLE_9_PLUS = 1009,   // M3 / M4
  APPLE_10_PLUS = 1010,  // M5
};

// Hardware and Metal runtime capabilities probed once at device initialization.
struct P10_API MPSDeviceCaps {
  uint32_t gpuFamily = 0;                // 7..10 for Apple7..Apple10
  uint32_t coreCount = 0;                // GPU core count from IOKit
  bool hasMetal4 = false;                // MTL4CommandQueue support
  bool hasMPP = false;                   // MetalPerformancePrimitives support
  bool hasResidencySet = false;          // MTLResidencySet support
  bool hasCounterSampling = false;       // Timestamp counter set support
  size_t maxThreadgroupMemory = 0;       // bytes per threadgroup
  size_t recommendedWorkingSetSize = 0;  // bytes
  size_t maxBufferLength = 0;            // bytes
};

//-----------------------------------------------------------------
//  MPSDevice
//
// Process-wide singleton managing the Apple Silicon Metal device and its
// cached capability profile.
//-----------------------------------------------------------------
class P10_API MPSDevice {
 public:
  MPSDevice(const MPSDevice&) = delete;
  MPSDevice& operator=(const MPSDevice&) = delete;

  // Returns the process-wide singleton instance.
  static MPSDevice* getInstance();

  // Returns the underlying MTLDevice handle (nil if unavailable).
  MTLDevice_t device() const {
    return _mtl_device;
  }

  // Returns the cached capability snapshot for this device.
  const MPSDeviceCaps& caps() const {
    return _caps;
  }

  // Returns the device marketing name (empty if unavailable).
  std::string getName() const;

  // Returns the GPU core count reported by AGXAccelerator.
  unsigned getCoreCount() const;

  ~MPSDevice();

 private:
  MTLDevice_t _mtl_device = nullptr;
  MPSDeviceCaps _caps{};
  MPSDevice();
};

// Whether an Apple Silicon Metal device (Apple7+) is available.
P10_API bool is_available();
P10_API bool is_macos_at_least(MacOSVersion version);
P10_API bool is_apple_family_or_newer(AppleGPUFamily family);
// Whether MetalPerformancePrimitives (cooperative tensors) is usable.
P10_API bool has_mpp();
// Whether Metal 4 command queues and encoders are usable on this device.
P10_API bool has_metal4();
// Returns the cached device capability snapshot.
P10_API const MPSDeviceCaps& getDeviceCaps();
P10_API Allocator* GetMPSAllocator();

} // namespace mps
} // namespace tensorplay
