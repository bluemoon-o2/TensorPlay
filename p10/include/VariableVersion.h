#pragma once

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include "IntrusivePtr.h"
#include "Macros.h"

namespace tensorplay {

// The actual counter, shared by every tensor that aliases the same memory
// (base + views). Atomic so that bumps from one alias are visible to readers
// holding another. Intrusive refcounting avoids a separate control block.
struct P10_API VersionCounter : public IntrusivePtrTarget {
    std::atomic<uint32_t> version_{0};

    VersionCounter() noexcept = default;
    explicit VersionCounter(uint32_t initial) noexcept : version_(initial) {}

    void bump() noexcept { version_.fetch_add(1, std::memory_order_relaxed); }
    uint32_t current_version() const noexcept {
        return version_.load(std::memory_order_relaxed);
    }
    void set_version(uint32_t version) noexcept {
        version_.store(version, std::memory_order_relaxed);
    }
};

// Handle to a VersionCounter: the counter is allocated eagerly so that views
// created before ANY mutation share the same counter object as their base
// (lazy allocation would let each alias grow its own counter, silently
// breaking mutation tracking). A null counter denotes disabled tracking
// (inference tensors).
class P10_API VariableVersion {
private:
    intrusive_ptr<VersionCounter> counter_;

public:
    VariableVersion() : counter_(make_intrusive<VersionCounter>()) {}

    explicit VariableVersion(bool enabled)
        : counter_(enabled ? make_intrusive<VersionCounter>() : nullptr) {}

    // Get current version
    uint32_t current_version() const noexcept {
        return counter_ ? counter_->current_version() : 0;
    }

    // Check if version tracking is enabled
    bool is_enabled() const noexcept { return static_cast<bool>(counter_); }

    bool unique() const noexcept {
        return counter_ ? counter_.unique() : true;
    }

    // Increment version.
    void bump() noexcept {
        if (!counter_) return;
        counter_->bump();
    }

    // Reset version
    void reset() noexcept {
        if (counter_) counter_->version_.store(0, std::memory_order_relaxed);
    }

    // Force the counter to a given value. Internal escape hatch for memory
    // recycling (a tensor's storage is freed and later re-populated with the
    // same values right before autograd needs it): restoring the saved value
    // hides the re-population from saved-tensor mutation checks.
    void set_version(uint32_t version) {
        if (!counter_) {
            throw std::runtime_error(
                "Cannot set the version counter of an inference tensor.");
        }
        counter_->set_version(version);
    }

    // Whether this handle and `other` track the same counter (i.e. the two
    // tensors alias each other's mutation state).
    bool shares_counter(const VariableVersion& other) const noexcept {
        return counter_ && counter_ == other.counter_;
    }

    // Equality operator
    bool operator==(const VariableVersion& other) const noexcept {
        return is_enabled() == other.is_enabled() &&
               current_version() == other.current_version();
    }

    bool operator!=(const VariableVersion& other) const noexcept {
        return !(*this == other);
    }
};

static_assert(sizeof(VariableVersion) == sizeof(void*),
              "VariableVersion must stay a single pointer word");

} // namespace tensorplay
