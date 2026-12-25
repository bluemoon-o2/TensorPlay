#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include "Allocator.h"
#include "DataPtr.h"
#include "Exception.h"
#include "IntrusivePtr.h"
#include "Macros.h"
#include "PyObjectHooks.h"

namespace tensorplay {

struct StorageImpl;

namespace detail {
template <>
struct TargetTraits<StorageImpl> {
    static constexpr bool can_have_pyobject = true;
};
} // namespace detail

// StorageImpl owns a raw byte allocation and optionally preserves an associated
// Python wrapper object across C++ <-> Python crossings via pyobj_slot_.
//
// Copy-on-write sharing embeds a refcounted deleter context directly inside
// data_ptr's (ctx, deleter) pair instead of holding an auxiliary shared_ptr.
// Ordinary reads (data(), bytes(), device(), ptr()) execute without any COW
// branch or extra indirection; materialization runs only on write/detach.
struct P10_API StorageImpl : public IntrusivePtrTarget {
    DataPtr data_ptr;
    size_t nbytes;
    Allocator* allocator;
    mutable std::atomic<void*> pyobj_slot_{nullptr};
    bool resizable : 1;
    // Set while logical values are the negation of the stored bytes.
    mutable bool negated_ : 1;
    // Set while data_ptr carries a COW deleter context.
    mutable bool cow_ : 1;

    StorageImpl(size_t size, Allocator* alloc, bool resizable_ = true)
        : nbytes(size),
          allocator(alloc),
          resizable(resizable_),
          negated_(false),
          cow_(false) {
        if (allocator) {
            data_ptr = allocator->allocate(nbytes);
        }
    }

    StorageImpl(size_t size, Allocator* alloc, const Device& device, bool resizable_ = true)
        : nbytes(size),
          allocator(alloc),
          resizable(resizable_),
          negated_(false),
          cow_(false) {
        if (allocator) {
            data_ptr = allocator->allocate(nbytes, device);
        }
    }

    StorageImpl(DataPtr&& ptr, size_t size, Allocator* alloc, bool resizable_ = false,
                bool cow = false)
        : data_ptr(std::move(ptr)),
          nbytes(size),
          allocator(alloc),
          resizable(resizable_),
          negated_(false),
          cow_(cow) {}

    // Branchless hot-path accessors: data_ptr, nbytes, allocator, and
    // resizable always hold the active values directly even while COW-shared.
    void* data() { return data_ptr.get(); }
    const void* data() const { return data_ptr.get(); }
    Device device() const { return data_ptr.device_; }
    size_t bytes() const { return nbytes; }
    Allocator* allocator_of() const { return allocator; }
    bool resizable_p() const { return resizable; }

    // Byte handle, for backends that need the deleter context.
    const DataPtr& ptr() const { return data_ptr; }

    bool has_shared() const noexcept { return cow_; }

    // True while another storage still observes the same bytes.
    bool is_shared() const noexcept { return cow_ && cow_use_count() > 1; }

    int64_t cow_use_count() const noexcept;

    // Sign carried by the bytes: while set, reading a value must apply a
    // negation, and the flag is cleared once the bytes hold the final values.
    bool is_negated() const noexcept { return negated_; }

    void mark_negated() noexcept { negated_ = true; }

    // Clear the pending sign, reporting whether it was there.
    bool take_negation() const noexcept {
        const bool had = negated_;
        negated_ = false;
        return had;
    }

    // Create a second StorageImpl sharing the same bytes via COW DataPtr.
    intrusive_ptr<StorageImpl> share_bytes();

    // Materialize a private copy of the bytes if still shared with another
    // storage; if this storage is the last remaining holder, reclaim the
    // original DataPtr deleter with zero copy.
    void detach_bytes() const;

    void set_nbytes(size_t new_nbytes) {
        if (cow_) detach_bytes();
        if (nbytes == new_nbytes) return;
        if (!resizable || !allocator) {
            TP_THROW(RuntimeError, "Storage is not resizable");
        }

        DataPtr new_data = allocator->allocate(new_nbytes, data_ptr.device_);

        size_t copy_size = std::min(nbytes, new_nbytes);
        if (data_ptr.get() && new_data.get()) {
            copyAllocationBytes(new_data.get(), new_data.device_,
                                data_ptr.get(), data_ptr.device_, copy_size);
        }

        data_ptr = std::move(new_data);
        nbytes = new_nbytes;
    }

    // Embedded PyObject* slot for bidirectional wrapper preservation.
    void* pyobj_slot() const noexcept {
        return pyobj_slot_.load(std::memory_order_acquire);
    }
    void set_pyobj_slot(void* pyobj) const noexcept {
        pyobj_slot_.store(pyobj, std::memory_order_release);
    }
    void set_pyobj_slot_relaxed(void* pyobj) const noexcept {
        pyobj_slot_.store(pyobj, std::memory_order_relaxed);
    }
    bool cas_pyobj_slot(void*& expected, void* desired) const noexcept {
        return pyobj_slot_.compare_exchange_strong(
            expected, desired,
            std::memory_order_acq_rel, std::memory_order_acquire);
    }
    bool clear_pyobj_slot_if(void* expected) const noexcept {
        void* cur = expected;
        return pyobj_slot_.compare_exchange_strong(
            cur, nullptr,
            std::memory_order_acq_rel, std::memory_order_relaxed);
    }

    void incref_pyobject() const noexcept override {
        void* obj = pyobj_slot_.load(std::memory_order_acquire);
        if (obj != nullptr) {
            const auto& hooks = get_pyobject_hooks();
            if (hooks.incref != nullptr) hooks.incref(obj);
        }
    }

    void decref_pyobject() const noexcept override {
        void* obj = pyobj_slot_.load(std::memory_order_acquire);
        if (obj != nullptr) {
            const auto& hooks = get_pyobject_hooks();
            if (hooks.decref != nullptr) hooks.decref(obj);
        }
    }

    bool try_incref_pyobject() const noexcept override {
        const auto& hooks = get_pyobject_hooks();
        return hooks.try_incref != nullptr && hooks.try_incref(&pyobj_slot_);
    }

    size_t pyobject_refcnt() const noexcept {
        void* obj = pyobj_slot_.load(std::memory_order_acquire);
        if (obj == nullptr) return 0;
        const auto& hooks = get_pyobject_hooks();
        return hooks.refcnt != nullptr ? hooks.refcnt(obj) : 0;
    }

protected:
    // Weak observers keep the header alive after the last strong reference;
    // release the backing byte buffer here rather than waiting for destruction.
    void release_resources() override {
        data_ptr.clear();
        nbytes = 0;
        cow_ = false;
    }
};

static_assert(sizeof(StorageImpl) <= 96,
              "StorageImpl exceeded compact size budget");

} // namespace tensorplay
