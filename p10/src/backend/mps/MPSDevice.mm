#include "backend/mps/MPSDevice.h"

#include "backend/mps/MPSAllocator.h"
#include "Exception.h"

#include <IOKit/IOKitLib.h>
#include <string>

namespace tensorplay {
namespace mps {

namespace {

bool isOSVersionAtLeast(NSInteger major, NSInteger minor) {
  @autoreleasepool {
    NSOperatingSystemVersion ver = {major, minor, 0};
    return [[NSProcessInfo processInfo] isOperatingSystemAtLeastVersion:ver];
  }
}

unsigned queryAGXCoreCount() {
  io_iterator_t iterator = 0;
  io_registry_entry_t entry = 0;
  int core_count = 0;
  CFMutableDictionaryRef matching_dict = IOServiceMatching("AGXAccelerator");
  if (!matching_dict) {
    return 0;
  }
  const kern_return_t status =
      IOServiceGetMatchingServices(kIOMainPortDefault, matching_dict, &iterator);
  if (status != KERN_SUCCESS) {
    return 0;
  }
  while ((entry = IOIteratorNext(iterator)) != 0) {
    CFTypeRef property = IORegistryEntryCreateCFProperty(
        entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    bool found = false;
    if (property) {
      found = CFNumberGetValue(static_cast<CFNumberRef>(property),
                               kCFNumberIntType, &core_count);
      CFRelease(property);
    }
    IOObjectRelease(entry);
    if (found) {
      break;
    }
  }
  IOObjectRelease(iterator);
  return core_count > 0 ? static_cast<unsigned>(core_count) : 0;
}

uint32_t detectAppleGPUFamily(id<MTLDevice> dev) {
  if ([dev supportsFamily:static_cast<MTLGPUFamily>(AppleGPUFamily::APPLE_10_PLUS)]) {
    return 10;
  }
  if ([dev supportsFamily:static_cast<MTLGPUFamily>(AppleGPUFamily::APPLE_9_PLUS)]) {
    return 9;
  }
  if ([dev supportsFamily:static_cast<MTLGPUFamily>(AppleGPUFamily::APPLE_8_PLUS)]) {
    return 8;
  }
  if ([dev supportsFamily:static_cast<MTLGPUFamily>(AppleGPUFamily::APPLE_7_PLUS)]) {
    return 7;
  }
  return 0;
}

bool detectTimestampCounterSampling(id<MTLDevice> dev) {
  if (![dev respondsToSelector:@selector(newCounterSampleBufferWithDescriptor:error:)]) {
    return false;
  }
  NSArray<id<MTLCounterSet>>* sets = [dev counterSets];
  if (!sets) {
    return false;
  }
  for (id<MTLCounterSet> cs in sets) {
    if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) {
      return true;
    }
  }
  return false;
}

} // namespace

MPSDevice* MPSDevice::getInstance() {
  static MPSDevice mps_device;
  return &mps_device;
}

MPSDevice::~MPSDevice() {
  if (_mtl_device) {
    [_mtl_device release];
    _mtl_device = nil;
  }
}

MPSDevice::MPSDevice() : _mtl_device(nil), _caps{} {
  @autoreleasepool {
    // MTLCreateSystemDefaultDevice returns a +1 retained object under MRC.
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      return;
    }
    // Accept Apple Silicon (MTLGPUFamilyApple7+, M1 and newer) as well as
    // Metal 2+ paravirtualized Apple Silicon GPUs (MTLGPUFamilyMac2 on macOS
    // VMs such as GitHub-hosted macos-26 runners). Gate Metal 4 and MPP
    // cooperative-tensor fast paths on Apple7+ hardware.
    const bool is_apple7 = [dev supportsFamily:MTLGPUFamilyApple7];
    const bool is_mac2 = [dev supportsFamily:MTLGPUFamilyMac2];
    if (!is_apple7 && !is_mac2) {
      [dev release];
      return;
    }

    _mtl_device = dev;

    _caps.gpuFamily = detectAppleGPUFamily(_mtl_device);
    _caps.coreCount = queryAGXCoreCount();
    _caps.hasMetal4 =
        is_apple7 && [_mtl_device respondsToSelector:@selector(newMTL4CommandQueue)];
    _caps.hasMPP = is_apple7 && is_macos_at_least(MacOSVersion::MACOS_26_2);
    _caps.hasResidencySet =
        [_mtl_device respondsToSelector:@selector(newResidencySetWithDescriptor:error:)];
    _caps.hasCounterSampling = detectTimestampCounterSampling(_mtl_device);
    _caps.maxThreadgroupMemory =
        static_cast<size_t>([_mtl_device maxThreadgroupMemoryLength]);
    _caps.recommendedWorkingSetSize =
        static_cast<size_t>([_mtl_device recommendedMaxWorkingSetSize]);
    _caps.maxBufferLength =
        static_cast<size_t>([_mtl_device maxBufferLength]);
  }
}

std::string MPSDevice::getName() const {
  if (!_mtl_device) {
    return {};
  }
  @autoreleasepool {
    NSString* name = [_mtl_device name];
    return name ? std::string([name UTF8String]) : std::string{};
  }
}

unsigned MPSDevice::getCoreCount() const {
  if (_caps.coreCount > 0) {
    return _caps.coreCount;
  }
  return queryAGXCoreCount();
}

Allocator* GetMPSAllocator() {
  return getMPSAllocator();
}

bool is_available() {
  return MPSDevice::getInstance()->device() != nil;
}

bool is_macos_at_least(MacOSVersion version) {
  static const bool macos_15_0 = isOSVersionAtLeast(15, 0);
  static const bool macos_26_0 = isOSVersionAtLeast(26, 0);
  static const bool macos_26_2 = isOSVersionAtLeast(26, 2);
  static const bool macos_27_0 = isOSVersionAtLeast(27, 0);

  switch (version) {
    case MacOSVersion::MACOS_15_0:
      return macos_15_0;
    case MacOSVersion::MACOS_26_0:
      return macos_26_0;
    case MacOSVersion::MACOS_26_2:
      return macos_26_2;
    case MacOSVersion::MACOS_27_0:
      return macos_27_0;
    default:
      return false;
  }
}

bool is_apple_family_or_newer(AppleGPUFamily family) {
  id<MTLDevice> dev = MPSDevice::getInstance()->device();
  if (!dev) {
    return false;
  }
  return [dev supportsFamily:static_cast<MTLGPUFamily>(family)];
}

bool has_mpp() {
  return MPSDevice::getInstance()->caps().hasMPP;
}

bool has_metal4() {
  return MPSDevice::getInstance()->caps().hasMetal4;
}

const MPSDeviceCaps& getDeviceCaps() {
  return MPSDevice::getInstance()->caps();
}

} // namespace mps
} // namespace tensorplay
