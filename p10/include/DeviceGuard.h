#pragma once

#include "Device.h"
#include "Macros.h"

#include <cstdint>

namespace tensorplay {

// Lightweight RAII device guard usable from device-agnostic headers such as
// generated dispatch wrappers compiled without CUDA include paths. CPU
// devices take a single inline branch with zero out-of-line calls and zero
// heap allocation.
class P10_API OptionalDeviceGuard {
public:
    explicit OptionalDeviceGuard(const Device& device) {
        if (device.is_cpu()) {
            return;
        }
        if (device.is_cuda()) {
            enterCuda(static_cast<int>(device.index()));
        } else if (device.is_privateuse1()) {
            enterPrivateUse1(device.index());
        }
    }

    ~OptionalDeviceGuard() noexcept {
        if (changed_) {
            if (is_privateuse1_) {
                leavePrivateUse1();
            } else {
                leaveCuda();
            }
        }
    }

    OptionalDeviceGuard(const OptionalDeviceGuard&) = delete;
    OptionalDeviceGuard& operator=(const OptionalDeviceGuard&) = delete;

private:
    void enterCuda(int device_index);
    void leaveCuda() noexcept;
    void enterPrivateUse1(int64_t device_index);
    void leavePrivateUse1() noexcept;

    int original_device_ = -1;
    int64_t original_privateuse1_device_ = -1;
    bool changed_ = false;
    bool is_privateuse1_ = false;
};

}  // namespace tensorplay
