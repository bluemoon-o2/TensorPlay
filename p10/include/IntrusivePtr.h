#pragma once

// Intrusive reference counting.
//
// The count lives inside the managed object itself, so a handle copy is a
// single relaxed atomic increment and a handle is one machine word instead
// of two.  Strong and weak counts share one 64-bit atomic word:
//   - bits  0..31: strong reference count
//   - bits 32..62: weak reference count
//   - bit      63: wrapper preservation flag (kHasPyObj)
//
// Invariant: strong > 0  =>  weak > 0, because every live strong reference
// contributes one to the weak count.  When the strong count reaches zero
// the object calls release_resources() and leaves only its weak-count
// bookkeeping alive; the object itself is destroyed when the weak count
// also reaches zero.
//
// Wrapper preservation invariant (when kHasPyObj is set):
//   - The wrapper object itself holds one strong reference to the target.
//   - When strong transitions 1 -> 2, the target invokes incref_pyobject()
//     so C++ references keep the wrapper alive.
//   - When strong transitions 2 -> 1, the target invokes decref_pyobject()
//     so no cycle keeps the wrapper alive once only the wrapper owns it.
//   - Promoting a weak reference while strong == 1 invokes
//     try_incref_pyobject() before raising strong to 2.
//
// Objects must be heap-allocated (use make_intrusive).  Adopting a raw
// pointer whose counts are still zero is rejected in debug builds, which
// catches stack-allocated or already-owned objects being double-counted.

#include <atomic>
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace tensorplay {

class IntrusivePtrTarget;

namespace detail {

template <typename T, typename = void>
struct TargetTraits {
    static constexpr bool can_have_pyobject = false;
};

template <>
struct TargetTraits<IntrusivePtrTarget> {
    // A generic handle to the base class may point at a target that carries a
    // preserved wrapper object, so keep the wrapper-refcount hooks enabled.
    static constexpr bool can_have_pyobject = true;
};

} // namespace detail

template <typename T>
class intrusive_ptr;

template <typename T>
class weak_intrusive_ptr;

class IntrusivePtrTarget {
public:
    IntrusivePtrTarget(const IntrusivePtrTarget&) noexcept : IntrusivePtrTarget() {}
    IntrusivePtrTarget& operator=(const IntrusivePtrTarget&) noexcept { return *this; }
    IntrusivePtrTarget(IntrusivePtrTarget&&) noexcept : IntrusivePtrTarget() {}
    IntrusivePtrTarget& operator=(IntrusivePtrTarget&&) noexcept { return *this; }

    bool has_pyobject_preserved(
        std::memory_order order = std::memory_order_relaxed) const noexcept {
        return has_pyobj_of(combined_.load(order));
    }

    // Fast path when the caller holds the sole strong and weak reference:
    // mark the object as having a preserved wrapper without a CAS loop.
    bool try_mark_pyobject_sole_owner() const noexcept {
        if (combined_.load(std::memory_order_relaxed) == kSoleOwner) {
            combined_.store(kHasPyObj | kSoleOwner, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    // Atomically set kHasPyObj while preserving the invariant that whenever
    // strong > 1 and kHasPyObj is set, C++ holds +1 reference to the wrapper.
    template <typename IncrefFn, typename DecrefFn>
    void mark_pyobject_preserved(IncrefFn&& on_incref,
                                 DecrefFn&& on_decref) const noexcept {
        uint64_t combined = combined_.load(std::memory_order_relaxed);
        bool increfed = false;
        do {
            if (has_pyobj_of(combined)) {
                if (increfed) {
                    on_decref();
                }
                return;
            }
            if (strong_count_of(combined) > 1 && !increfed) {
                on_incref();
                increfed = true;
            }
        } while (!combined_.compare_exchange_weak(
            combined,
            combined | kHasPyObj,
            std::memory_order_acq_rel,
            std::memory_order_relaxed));

        if (increfed && strong_count_of(combined) == 1) {
            on_decref();
        }
    }

protected:
    constexpr IntrusivePtrTarget() noexcept : combined_(0) {}

    // The count reaching zero is what triggers destruction, so the base is
    // never destroyed through a pointer that still carries live references.
    virtual ~IntrusivePtrTarget() {
        assert(strong_count() == 0 &&
               "destroyed while intrusive_ptr references remain");
    }

    // Hook for releasing expensive resources when the strong count reaches
    // zero while weak references still observe the object.  The object body
    // is not destroyed at that point, so members must be left in a state
    // where the eventual destructor is still safe.
    virtual void release_resources() {}

    // Wrapper refcount hooks invoked on 1 <-> 2 transitions and weak-lock
    // promotion when kHasPyObj is set.
    virtual void incref_pyobject() const noexcept {}
    virtual void decref_pyobject() const noexcept {}
    virtual bool try_incref_pyobject() const noexcept { return false; }

    uint32_t strong_count(std::memory_order order = std::memory_order_relaxed) const noexcept {
        return strong_count_of(combined_.load(order));
    }

    uint32_t weak_count(std::memory_order order = std::memory_order_relaxed) const noexcept {
        return weak_count_of(combined_.load(order));
    }

private:
    static constexpr uint64_t kStrongOne  = 1;
    static constexpr uint64_t kWeakOne    = uint64_t(1) << 32;
    static constexpr uint64_t kHasPyObj   = uint64_t(1) << 63;
    static constexpr uint64_t kStrongMask = 0xFFFFFFFFULL;
    static constexpr uint64_t kWeakMask   = uint64_t(0x7FFFFFFF) << 32;
    // strong == 1 and weak == 1: the releasing thread holds the only strong
    // reference and no weak observer exists, so the object can be deleted
    // without a decrement round trip.
    static constexpr uint64_t kSoleOwner = kStrongOne | kWeakOne;

    static constexpr uint32_t strong_count_of(uint64_t v) noexcept {
        return static_cast<uint32_t>(v & kStrongMask);
    }

    static constexpr uint32_t weak_count_of(uint64_t v) noexcept {
        return static_cast<uint32_t>((v & kWeakMask) >> 32);
    }

    static constexpr bool has_pyobj_of(uint64_t v) noexcept {
        return (v & kHasPyObj) != 0;
    }

    static constexpr bool is_uniquely_owned_of(uint64_t v) noexcept {
        return (v & ~kHasPyObj) == kSoleOwner;
    }

    template <typename T>
    friend class intrusive_ptr;

    template <typename T>
    friend class weak_intrusive_ptr;

    template <typename T, typename... Args>
    friend intrusive_ptr<T> make_intrusive(Args&&... args);

    // Increment the strong count.  Only the ordering against the final
    // decrement matters, so a relaxed increment is sufficient.
    template <bool CanHavePyObj>
    void strong_retain_() noexcept {
        const uint64_t combined =
            combined_.fetch_add(kStrongOne, std::memory_order_relaxed) + kStrongOne;
        assert(strong_count_of(combined) != 1 &&
               "intrusive_ptr: cannot retain after strong count reached zero");
        if constexpr (CanHavePyObj) {
            if (has_pyobj_of(combined) && strong_count_of(combined) == 2) {
                incref_pyobject();
            }
        } else {
            assert(!has_pyobj_of(combined) &&
                   "non-PyObject target unexpectedly carries kHasPyObj");
        }
    }

    // Decrement the strong count; destroy the object when it was the last
    // one.  Must be heap-allocated and end with no members touched after
    // the final delete.
    template <bool CanHavePyObj>
    void strong_release_() noexcept {
        if (is_uniquely_owned_of(combined_.load(std::memory_order_acquire))) {
            // Sole owner and no weak observers: nothing can observe this
            // destruction, so skip the decrement and delete directly.  When
            // kHasPyObj is set, strong is transitioning 1 -> 0 (the wrapper
            // itself is tearing down its reference), so no decref_pyobject().
            combined_.store(0, std::memory_order_relaxed);
            delete this;
            return;
        }
        const uint64_t after =
            combined_.fetch_sub(kStrongOne, std::memory_order_acq_rel) - kStrongOne;
        const uint32_t new_strong = strong_count_of(after);
        if (new_strong == 0) {
            // This was the last strong reference.  If weak observers remain,
            // hand the object over to them after releasing heavy resources;
            // otherwise destroy it here.
            if (weak_count_of(after) == 1) {
                delete this;
            } else {
                release_resources();
                const uint64_t weak_after =
                    combined_.fetch_sub(kWeakOne, std::memory_order_acq_rel) - kWeakOne;
                if (weak_count_of(weak_after) == 0) {
                    delete this;
                }
            }
        } else if constexpr (CanHavePyObj) {
            if (has_pyobj_of(after) && new_strong == 1) {
                decref_pyobject();
            }
        } else {
            assert(!has_pyobj_of(after) &&
                   "non-PyObject target unexpectedly carries kHasPyObj");
        }
    }

    // Raise the strong count from a weak reference.  Fails (and leaves the
    // counts untouched) if the strong count has already reached zero or if a
    // preserved wrapper has begun deallocation; the CAS loop guards the
    // strong > 0 window against a racing release.
    template <bool CanHavePyObj>
    bool weak_try_retain_() noexcept {
        bool increfed = false;
        uint64_t cur = combined_.load(std::memory_order_relaxed);
        do {
            if (strong_count_of(cur) == 0) {
                return false;
            }
            if constexpr (CanHavePyObj) {
                if (has_pyobj_of(cur) && strong_count_of(cur) == 1 && !increfed) {
                    if (!try_incref_pyobject()) {
                        return false;
                    }
                    increfed = true;
                }
            }
        } while (!combined_.compare_exchange_weak(
            cur, cur + kStrongOne,
            std::memory_order_acquire, std::memory_order_relaxed));

        if constexpr (CanHavePyObj) {
            if (increfed && strong_count_of(cur) != 1) {
                decref_pyobject();
            }
        }
        return true;
    }

    void weak_retain_() noexcept {
        combined_.fetch_add(kWeakOne, std::memory_order_relaxed);
    }

    void weak_release_() noexcept {
        const uint64_t after =
            combined_.fetch_sub(kWeakOne, std::memory_order_acq_rel) - kWeakOne;
        if (weak_count_of(after) == 0) {
            delete this;
        }
    }

    mutable std::atomic<uint64_t> combined_;
};

template <typename T>
class weak_intrusive_ptr;

template <typename T>
class intrusive_ptr {
public:
    using element_type = T;

    intrusive_ptr() noexcept : target_(nullptr) {}
    intrusive_ptr(std::nullptr_t) noexcept : target_(nullptr) {}

    intrusive_ptr(const intrusive_ptr& rhs) noexcept : target_(rhs.target_) {
        retain();
    }

    intrusive_ptr(intrusive_ptr&& rhs) noexcept : target_(rhs.target_) {
        rhs.target_ = nullptr;
    }

    template <typename U,
              typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    intrusive_ptr(const intrusive_ptr<U>& rhs) noexcept
        : target_(rhs.target_) {
        retain();
    }

    template <typename U,
              typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    intrusive_ptr(intrusive_ptr<U>&& rhs) noexcept : target_(rhs.target_) {
        rhs.target_ = nullptr;
    }

    ~intrusive_ptr() noexcept {
        release();
    }

    intrusive_ptr& operator=(const intrusive_ptr& rhs) noexcept {
        intrusive_ptr tmp(rhs);
        swap(tmp);
        return *this;
    }

    intrusive_ptr& operator=(intrusive_ptr&& rhs) noexcept {
        intrusive_ptr tmp(std::move(rhs));
        swap(tmp);
        return *this;
    }

    explicit operator bool() const noexcept { return target_ != nullptr; }

    T* get() const noexcept { return target_; }
    T& operator*() const noexcept { return *target_; }
    T* operator->() const noexcept { return target_; }

    bool defined() const noexcept { return target_ != nullptr; }

    void reset() noexcept {
        release();
        target_ = nullptr;
    }

    void swap(intrusive_ptr& rhs) noexcept { std::swap(target_, rhs.target_); }

    // Yield the raw pointer without releasing ownership.  The caller becomes
    // responsible for reclaiming or destroying the reference.
    T* release_raw() noexcept {
        T* result = target_;
        target_ = nullptr;
        return result;
    }

    // Adopt a raw pointer without incrementing its reference count.
    static intrusive_ptr reclaim(T* raw) noexcept {
        return intrusive_ptr(raw, adopt_ref);
    }

    // Destroy an exclusively owned target (strong == 1, weak == 1, no
    // preserved wrapper) directly without an atomic decrement round trip.
    static void destroy_exclusively_owned(T* raw) noexcept {
        if (!raw) return;
        assert(raw->combined_.load(std::memory_order_acquire) ==
                   IntrusivePtrTarget::kSoleOwner &&
               "exclusively owned target must have strong == 1, weak == 1, and no wrapper");
        raw->combined_.store(0, std::memory_order_relaxed);
        delete raw;
    }

    uint32_t use_count() const noexcept {
        return target_ ? target_->strong_count() : 0;
    }

    uint32_t weak_use_count() const noexcept {
        return target_ ? target_->weak_count() : 0;
    }

    bool unique() const noexcept { return use_count() == 1; }

    bool is_uniquely_owned() const noexcept {
        return target_ != nullptr &&
               IntrusivePtrTarget::is_uniquely_owned_of(
                   target_->combined_.load(std::memory_order_acquire));
    }

    // Identity comparisons; two handles alias the same object when their
    // raw pointers match.
    friend bool operator==(const intrusive_ptr& lhs, const intrusive_ptr& rhs) noexcept {
        return lhs.target_ == rhs.target_;
    }
    friend bool operator!=(const intrusive_ptr& lhs, const intrusive_ptr& rhs) noexcept {
        return lhs.target_ != rhs.target_;
    }
    friend bool operator==(const intrusive_ptr& lhs, std::nullptr_t) noexcept {
        return lhs.target_ == nullptr;
    }
    friend bool operator!=(const intrusive_ptr& lhs, std::nullptr_t) noexcept {
        return lhs.target_ != nullptr;
    }
    friend bool operator==(std::nullptr_t, const intrusive_ptr& rhs) noexcept {
        return rhs.target_ == nullptr;
    }
    friend bool operator!=(std::nullptr_t, const intrusive_ptr& rhs) noexcept {
        return rhs.target_ != nullptr;
    }
    friend bool operator<(const intrusive_ptr& lhs, const intrusive_ptr& rhs) noexcept {
        return lhs.target_ < rhs.target_;
    }

private:
    template <typename U>
    friend class intrusive_ptr;
    friend class weak_intrusive_ptr<T>;

    template <typename U, typename... Args>
    friend intrusive_ptr<U> make_intrusive(Args&&... args);

    enum class adopt_ref_t { adopt };
    static constexpr adopt_ref_t adopt_ref = adopt_ref_t::adopt;

    // Take over an already-retained reference (count is >= 1).
    intrusive_ptr(T* target, adopt_ref_t) noexcept : target_(target) {}

    // Take ownership of a freshly constructed object whose counts are zero.
    explicit intrusive_ptr(T* target) noexcept : target_(target) {
        assert(target->combined_.load(std::memory_order_relaxed) == 0 &&
               "adopting an object that is already owned or not heap allocated");
        target->combined_.store(IntrusivePtrTarget::kSoleOwner,
                                std::memory_order_relaxed);
    }

    void retain() noexcept {
        if (target_) {
            target_->template strong_retain_<detail::TargetTraits<T>::can_have_pyobject>();
        }
    }

    void release() noexcept {
        if (target_) {
            T* target = target_;
            target_ = nullptr;
            target->template strong_release_<detail::TargetTraits<T>::can_have_pyobject>();
        }
    }

    T* target_;
};

template <typename T>
class weak_intrusive_ptr {
public:
    using element_type = T;

    weak_intrusive_ptr() noexcept : target_(nullptr) {}
    weak_intrusive_ptr(std::nullptr_t) noexcept : target_(nullptr) {}

    weak_intrusive_ptr(const intrusive_ptr<T>& rhs) noexcept
        : target_(rhs.target_) {
        retain();
    }

    weak_intrusive_ptr(const weak_intrusive_ptr& rhs) noexcept
        : target_(rhs.target_) {
        retain();
    }

    weak_intrusive_ptr(weak_intrusive_ptr&& rhs) noexcept
        : target_(rhs.target_) {
        rhs.target_ = nullptr;
    }

    ~weak_intrusive_ptr() noexcept {
        release();
    }

    weak_intrusive_ptr& operator=(const weak_intrusive_ptr& rhs) noexcept {
        weak_intrusive_ptr tmp(rhs);
        swap(tmp);
        return *this;
    }

    weak_intrusive_ptr& operator=(weak_intrusive_ptr&& rhs) noexcept {
        weak_intrusive_ptr tmp(std::move(rhs));
        swap(tmp);
        return *this;
    }

    void reset() noexcept {
        release();
        target_ = nullptr;
    }

    void swap(weak_intrusive_ptr& rhs) noexcept {
        std::swap(target_, rhs.target_);
    }

    // True when the strong count has reached zero; the object body may
    // still be kept alive by other weak references.
    bool expired() const noexcept {
        return !target_ || target_->strong_count() == 0;
    }

    uint32_t use_count() const noexcept {
        return target_ ? target_->strong_count() : 0;
    }

    uint32_t weak_use_count() const noexcept {
        return target_ ? target_->weak_count() : 0;
    }

    // Promote to a strong reference, or return null if the object is gone.
    intrusive_ptr<T> lock() const {
        if (target_ &&
            target_->template weak_try_retain_<detail::TargetTraits<T>::can_have_pyobject>()) {
            return intrusive_ptr<T>(target_, intrusive_ptr<T>::adopt_ref);
        }
        return intrusive_ptr<T>();
    }

private:
    explicit weak_intrusive_ptr(T* target) noexcept : target_(target) {}

    void retain() noexcept {
        if (target_) {
            target_->weak_retain_();
        }
    }

    void release() noexcept {
        if (target_) {
            T* target = target_;
            target_ = nullptr;
            target->weak_release_();
        }
    }

    T* target_;
};

// Allocate a new T on the heap and wrap it with a single owning handle.
template <typename T, typename... Args>
intrusive_ptr<T> make_intrusive(Args&&... args) {
    return intrusive_ptr<T>(new T(std::forward<Args>(args)...));
}

} // namespace tensorplay
