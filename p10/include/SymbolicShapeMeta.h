#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "ArrayRef.h"
#include "Macros.h"
#include "MemoryFormat.h"
#include "SymBool.h"
#include "SymInt.h"
#include "SymIntArrayRef.h"

namespace tensorplay {

class TensorImpl;

// Stores symbolic sizes, strides, and storage offset for tensors carrying
// symbolic dimensions, with thread-safe lazy caches for derived quantities.
class P10_API SymbolicShapeMeta {
public:
    std::vector<SymInt> sizes_;
    std::vector<SymInt> strides_;
    SymInt storage_offset_{0};
    bool strides_valid_ = true;

    mutable std::vector<int64_t> materialized_sizes_;
    mutable std::vector<int64_t> materialized_strides_;

    SymbolicShapeMeta() = default;
    ~SymbolicShapeMeta() = default;
    SymbolicShapeMeta(const SymbolicShapeMeta& other);
    SymbolicShapeMeta(SymbolicShapeMeta&& other) = delete;
    SymbolicShapeMeta& operator=(const SymbolicShapeMeta& other) = delete;
    SymbolicShapeMeta& operator=(SymbolicShapeMeta&& other) = delete;

    void refresh_numel() {
        available_.fetch_and(~kNumelAvail, std::memory_order_acq_rel);
        numel_ = SymInt(1);
    }

    void refresh_contiguous() {
        available_.fetch_and(kNumelAvail, std::memory_order_acq_rel);
        is_contiguous_ = SymBool(false);
        is_channels_last_contiguous_ = SymBool(false);
        is_channels_last_3d_contiguous_ = SymBool(false);
    }

    int64_t dim() const noexcept {
        return static_cast<int64_t>(sizes_.size());
    }

    bool has_numel() const noexcept {
        return (available_.load(std::memory_order_acquire) & kNumelAvail) != 0;
    }
    bool has_is_contiguous() const noexcept {
        return (available_.load(std::memory_order_acquire) & kIsContiguousAvail) != 0;
    }
    bool has_is_channels_last_contiguous() const noexcept {
        return (available_.load(std::memory_order_acquire) &
                kIsChannelsLastContiguousAvail) != 0;
    }
    bool has_is_channels_last_3d_contiguous() const noexcept {
        return (available_.load(std::memory_order_acquire) &
                kIsChannelsLast3dContiguousAvail) != 0;
    }
    bool has_materialized_sizes() const noexcept {
        return (available_.load(std::memory_order_acquire) &
                kSizesMaterializedAvail) != 0;
    }
    bool has_materialized_strides() const noexcept {
        return (available_.load(std::memory_order_acquire) &
                kStridesMaterializedAvail) != 0;
    }

    const SymInt& numel() const {
        if (!has_numel()) {
            init_numel();
        }
        return numel_;
    }

    const SymBool& is_contiguous(MemoryFormat format = MemoryFormat::Contiguous) const {
        if (format == MemoryFormat::ChannelsLast) {
            return is_channels_last_contiguous();
        }
        if (format == MemoryFormat::ChannelsLast3d) {
            return is_channels_last_3d_contiguous();
        }
        return is_contiguous_default();
    }

    const SymBool& is_contiguous_default() const {
        if (!has_is_contiguous()) {
            init_is_contiguous();
        }
        return is_contiguous_;
    }

    const SymBool& is_channels_last_contiguous() const {
        if (!has_is_channels_last_contiguous()) {
            init_is_channels_last_contiguous();
        }
        return is_channels_last_contiguous_;
    }

    const SymBool& is_channels_last_3d_contiguous() const {
        if (!has_is_channels_last_3d_contiguous()) {
            init_is_channels_last_3d_contiguous();
        }
        return is_channels_last_3d_contiguous_;
    }

    IntArrayRef materialized_sizes() const {
        if (!has_materialized_sizes()) {
            init_materialized_sizes();
        }
        return IntArrayRef(materialized_sizes_);
    }

    IntArrayRef materialized_strides() const {
        if (!has_materialized_strides()) {
            init_materialized_strides();
        }
        return IntArrayRef(materialized_strides_);
    }

    void assume_contiguous(SymBool val = SymBool(true)) {
        is_contiguous_ = std::move(val);
        available_.fetch_or(kIsContiguousAvail, std::memory_order_release);
    }

private:
    SymBool compute_contiguous() const;
    SymBool compute_channels_last_contiguous_2d() const;
    SymBool compute_channels_last_contiguous_3d() const;

    void init_numel() const;
    void init_is_contiguous() const;
    void init_is_channels_last_contiguous() const;
    void init_is_channels_last_3d_contiguous() const;
    void init_materialized_sizes() const;
    void init_materialized_strides() const;

    enum AvailBits : int {
        kNumelAvail = 1 << 0,
        kIsContiguousAvail = 1 << 1,
        kIsChannelsLastContiguousAvail = 1 << 2,
        kIsChannelsLast3dContiguousAvail = 1 << 3,
        kSizesMaterializedAvail = 1 << 4,
        kStridesMaterializedAvail = 1 << 5,
    };

    mutable std::atomic<int> available_{0};
    mutable std::mutex mutables_;
    mutable SymInt numel_{1};
    mutable SymBool is_contiguous_{true};
    mutable SymBool is_channels_last_contiguous_{false};
    mutable SymBool is_channels_last_3d_contiguous_{false};
};

// Computes row-major contiguous symbolic strides for `sizes`.
P10_API std::vector<SymInt> compute_sym_contiguous_strides(SymIntArrayRef sizes);

namespace detail {
P10_API std::shared_ptr<SymbolicShapeMeta> get_symbolic_shape_meta(const TensorImpl* impl);
P10_API void set_symbolic_shape_meta(const TensorImpl* impl,
                                     std::shared_ptr<SymbolicShapeMeta> meta);
P10_API void erase_symbolic_shape_meta(const TensorImpl* impl) noexcept;
} // namespace detail

} // namespace tensorplay
