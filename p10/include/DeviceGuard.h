#pragma once

#include "Device.h"
#include "Macros.h"

namespace tensorplay {

// Lightweight RAII device guard usable from device-agnostic headers such as
// generated dispatch wrappers compiled without CUDA include paths. Non-CUDA
// devices take a single inline branch with zero out-of-line calls and zero
// heap allocation.
class P10_API OptionalDeviceGuard {
public:
    explicit OptionalDeviceGuard(const Device& device) {
        if (device.is_cuda()) {
            enterCuda(static_cast<int>(device.index()));
        }
    }

    ~OptionalDeviceGuard() noexcept {
        if (changed_) {
            leaveCuda();
        }
    }

    OptionalDeviceGuard(const OptionalDeviceGuard&) = delete;
    OptionalDeviceGuard& operator=(const OptionalDeviceGuard&) = delete;

private:
    void enterCuda(int device_index);
    void leaveCuda() noexcept;

    int original_device_ = -1;
    bool changed_ = false;
};

}  // namespace tensorplay
