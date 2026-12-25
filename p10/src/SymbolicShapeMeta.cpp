#include "SymbolicShapeMeta.h"

#include <array>
#include <cstdint>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

namespace tensorplay {

namespace {

SymBool compute_contiguous_sym(SymIntArrayRef sizes,
                               SymIntArrayRef strides,
                               const SymInt& numel) {
    auto is_definitely_contiguous = [&]() -> bool {
        if (TP_GUARD_OR_FALSE(sym_eq(numel, SymInt(0)))) {
            return true;
        }
        SymInt expected(1);
        SymInt expected_max(1);
        for (int64_t d = static_cast<int64_t>(sizes.size()) - 1; d >= 0; --d) {
            const SymInt& size_d = sizes[static_cast<size_t>(d)];
            if (TP_GUARD_OR_FALSE(sym_eq(size_d, SymInt(1)))) {
                continue;
            }
            const SymInt& stride_d = strides[static_cast<size_t>(d)];
            if (TP_GUARD_OR_TRUE(sym_ne(stride_d, expected)) &&
                TP_GUARD_OR_TRUE(sym_ne(stride_d, expected_max))) {
                return false;
            }
            expected_max = expected_max * size_d.max(SymInt(1));
            expected = expected * size_d;
        }
        return true;
    };

    if (is_definitely_contiguous()) {
        return SymBool(true);
    }

    SymBool is_empty = sym_eq(numel, SymInt(0));
    SymBool cond(true);
    SymInt expected(1);
    for (int64_t d = static_cast<int64_t>(sizes.size()) - 1; d >= 0; --d) {
        const SymInt& size_d = sizes[static_cast<size_t>(d)];
        const SymInt& stride_d = strides[static_cast<size_t>(d)];
        cond = cond.sym_and(size_d.sym_eq(SymInt(1)).sym_or(sym_eq(stride_d, expected)));
        expected = expected * size_d;
    }
    return cond.sym_or(is_empty);
}

SymBool compute_channels_last_sym(SymIntArrayRef sizes,
                                  SymIntArrayRef strides,
                                  const std::vector<size_t>& order) {
    if (sizes.size() != order.size()) {
        return SymBool(false);
    }
    SymInt expected(1);
    SymBool cond(true);
    for (size_t d : order) {
        const SymInt& size_d = sizes[d];
        const SymInt& stride_d = strides[d];
        cond = cond.sym_and(size_d.sym_eq(SymInt(1)).sym_or(sym_eq(stride_d, expected)));
        expected = expected * size_d;
    }
    return cond;
}

constexpr size_t kNumSymMetaShards = 64;

struct alignas(64) SymMetaShard {
    std::shared_mutex mutex;
    std::unordered_map<const TensorImpl*, std::shared_ptr<SymbolicShapeMeta>> entries;
};

struct SymMetaRegistry {
    std::array<SymMetaShard, kNumSymMetaShards> shards;

    static SymMetaRegistry& instance() {
        // Intentionally leaked so late-destructed static tensors never touch a
        // destroyed registry during process shutdown.
        static auto* reg = new SymMetaRegistry();
        return *reg;
    }

    SymMetaShard& shard_for(const TensorImpl* impl) noexcept {
        const uintptr_t h = reinterpret_cast<uintptr_t>(impl);
        return shards[(h >> 6) & (kNumSymMetaShards - 1)];
    }
};

} // namespace

SymbolicShapeMeta::SymbolicShapeMeta(const SymbolicShapeMeta& other)
    : sizes_(other.sizes_),
      strides_(other.strides_),
      storage_offset_(other.storage_offset_),
      strides_valid_(other.strides_valid_) {
    std::lock_guard<std::mutex> lock(other.mutables_);
    numel_ = other.numel_;
    is_contiguous_ = other.is_contiguous_;
    is_channels_last_contiguous_ = other.is_channels_last_contiguous_;
    is_channels_last_3d_contiguous_ = other.is_channels_last_3d_contiguous_;
    available_.store(
        other.available_.load(std::memory_order_acquire) &
            ~(kSizesMaterializedAvail | kStridesMaterializedAvail),
        std::memory_order_release);
}

SymBool SymbolicShapeMeta::compute_contiguous() const {
    if (!strides_valid_) {
        return SymBool(false);
    }
    return compute_contiguous_sym(SymIntArrayRef(sizes_),
                                  SymIntArrayRef(strides_),
                                  numel());
}

SymBool SymbolicShapeMeta::compute_channels_last_contiguous_2d() const {
    if (!strides_valid_ || sizes_.size() != 4) {
        return SymBool(false);
    }
    return compute_channels_last_sym(
        SymIntArrayRef(sizes_), SymIntArrayRef(strides_), {1, 3, 2, 0});
}

SymBool SymbolicShapeMeta::compute_channels_last_contiguous_3d() const {
    if (!strides_valid_ || sizes_.size() != 5) {
        return SymBool(false);
    }
    return compute_channels_last_sym(
        SymIntArrayRef(sizes_), SymIntArrayRef(strides_), {1, 4, 3, 2, 0});
}

void SymbolicShapeMeta::init_numel() const {
    SymInt val = multiply_integers(sizes_);
    std::lock_guard<std::mutex> lock(mutables_);
    if (has_numel()) return;
    numel_ = std::move(val);
    available_.fetch_or(kNumelAvail, std::memory_order_release);
}

void SymbolicShapeMeta::init_is_contiguous() const {
    SymBool val = compute_contiguous();
    std::lock_guard<std::mutex> lock(mutables_);
    if (has_is_contiguous()) return;
    is_contiguous_ = std::move(val);
    available_.fetch_or(kIsContiguousAvail, std::memory_order_release);
}

void SymbolicShapeMeta::init_is_channels_last_contiguous() const {
    SymBool val = compute_channels_last_contiguous_2d();
    std::lock_guard<std::mutex> lock(mutables_);
    if (has_is_channels_last_contiguous()) return;
    is_channels_last_contiguous_ = std::move(val);
    available_.fetch_or(kIsChannelsLastContiguousAvail, std::memory_order_release);
}

void SymbolicShapeMeta::init_is_channels_last_3d_contiguous() const {
    SymBool val = compute_channels_last_contiguous_3d();
    std::lock_guard<std::mutex> lock(mutables_);
    if (has_is_channels_last_3d_contiguous()) return;
    is_channels_last_3d_contiguous_ = std::move(val);
    available_.fetch_or(kIsChannelsLast3dContiguousAvail, std::memory_order_release);
}

void SymbolicShapeMeta::init_materialized_sizes() const {
    if (has_materialized_sizes()) return;
    std::vector<int64_t> materialized(sizes_.size());
    for (size_t i = 0; i < sizes_.size(); ++i) {
        materialized[i] = sizes_[i].guard_int(__FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lock(mutables_);
    if (has_materialized_sizes()) return;
    materialized_sizes_ = std::move(materialized);
    available_.fetch_or(kSizesMaterializedAvail, std::memory_order_release);
}

void SymbolicShapeMeta::init_materialized_strides() const {
    if (has_materialized_strides()) return;
    std::vector<int64_t> materialized(strides_.size());
    for (size_t i = 0; i < strides_.size(); ++i) {
        materialized[i] = strides_[i].guard_int(__FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lock(mutables_);
    if (has_materialized_strides()) return;
    materialized_strides_ = std::move(materialized);
    available_.fetch_or(kStridesMaterializedAvail, std::memory_order_release);
}

std::vector<SymInt> compute_sym_contiguous_strides(SymIntArrayRef sizes) {
    const size_t ndim = sizes.size();
    std::vector<SymInt> strides(ndim, SymInt(1));
    SymInt stride(1);
    for (int64_t d = static_cast<int64_t>(ndim) - 1; d >= 0; --d) {
        const size_t idx = static_cast<size_t>(d);
        strides[idx] = stride;
        stride = stride * sizes[idx].max(SymInt(1));
    }
    return strides;
}

namespace detail {

std::shared_ptr<SymbolicShapeMeta> get_symbolic_shape_meta(const TensorImpl* impl) {
    auto& shard = SymMetaRegistry::instance().shard_for(impl);
    std::shared_lock<std::shared_mutex> lock(shard.mutex);
    auto it = shard.entries.find(impl);
    return it == shard.entries.end() ? nullptr : it->second;
}

void set_symbolic_shape_meta(const TensorImpl* impl,
                             std::shared_ptr<SymbolicShapeMeta> meta) {
    auto& shard = SymMetaRegistry::instance().shard_for(impl);
    std::unique_lock<std::shared_mutex> lock(shard.mutex);
    if (!meta) {
        shard.entries.erase(impl);
    } else {
        shard.entries[impl] = std::move(meta);
    }
}

void erase_symbolic_shape_meta(const TensorImpl* impl) noexcept {
    auto& shard = SymMetaRegistry::instance().shard_for(impl);
    std::unique_lock<std::shared_mutex> lock(shard.mutex);
    shard.entries.erase(impl);
}

} // namespace detail

} // namespace tensorplay
