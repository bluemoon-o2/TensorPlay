#pragma once

#include "Macros.h"
#include "Tensor.h"

#include <cassert>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

namespace tensorplay {

// Default borrowing traits storing a raw const pointer to the borrowed object.
template <typename T>
struct MaybeOwnedTraitsGenericImpl {
    using owned_type = T;
    using borrow_type = const T*;

    static borrow_type createBorrow(const owned_type& from) noexcept {
        return &from;
    }

    static void assignBorrow(borrow_type& lhs, borrow_type rhs) noexcept {
        lhs = rhs;
    }

    static void destroyBorrow(borrow_type& /*toDestroy*/) noexcept {}

    static const owned_type& referenceFromBorrow(const borrow_type& borrow) noexcept {
        return *borrow;
    }

    static const owned_type* pointerFromBorrow(const borrow_type& borrow) noexcept {
        return borrow;
    }

    static bool debugBorrowIsValid(const borrow_type& borrow) noexcept {
        return borrow != nullptr;
    }
};

template <typename T>
struct MaybeOwnedTraits;

template <typename T>
struct MaybeOwnedTraits<std::shared_ptr<T>>
    : public MaybeOwnedTraitsGenericImpl<std::shared_ptr<T>> {};

// Discriminated union holding either a non-owning borrow or an owned value of T.
// Borrowed handles avoid atomic reference-count traffic and wrapper refcount
// transitions, requiring the borrowed source to outlive the MaybeOwned object.
template <typename T>
class MaybeOwned final {
    using borrow_type = typename MaybeOwnedTraits<T>::borrow_type;
    using owned_type = typename MaybeOwnedTraits<T>::owned_type;

    bool isBorrowed_;
    union {
        borrow_type borrow_;
        owned_type own_;
    };

    explicit MaybeOwned(const owned_type& t) noexcept(
        noexcept(MaybeOwnedTraits<T>::createBorrow(t)))
        : isBorrowed_(true), borrow_(MaybeOwnedTraits<T>::createBorrow(t)) {}

    explicit MaybeOwned(T&& t) noexcept(std::is_nothrow_move_constructible_v<T>)
        : isBorrowed_(false), own_(std::move(t)) {}

    template <class... Args>
    explicit MaybeOwned(std::in_place_t /*unused*/, Args&&... args)
        : isBorrowed_(false), own_(std::forward<Args>(args)...) {}

public:
    explicit MaybeOwned() : isBorrowed_(true), borrow_() {}

    // Copying a borrow yields another borrow; copying an owned value yields
    // an independent owned copy so ownership never chains through borrows.
    MaybeOwned(const MaybeOwned& rhs) : isBorrowed_(rhs.isBorrowed_) {
        if (TP_LIKELY(rhs.isBorrowed_)) {
            new (&borrow_) borrow_type();
            MaybeOwnedTraits<T>::assignBorrow(borrow_, rhs.borrow_);
        } else {
            new (&own_) T(rhs.own_);
        }
    }

    MaybeOwned& operator=(const MaybeOwned& rhs) {
        if (this == &rhs) {
            return *this;
        }
        if (TP_UNLIKELY(!isBorrowed_)) {
            if (rhs.isBorrowed_) {
                own_.~T();
                new (&borrow_) borrow_type();
                MaybeOwnedTraits<T>::assignBorrow(borrow_, rhs.borrow_);
                isBorrowed_ = true;
            } else {
                own_ = rhs.own_;
            }
        } else {
            if (TP_LIKELY(rhs.isBorrowed_)) {
                MaybeOwnedTraits<T>::assignBorrow(borrow_, rhs.borrow_);
            } else {
                MaybeOwnedTraits<T>::destroyBorrow(borrow_);
                borrow_.~borrow_type();
                new (&own_) T(rhs.own_);
                isBorrowed_ = false;
            }
        }
        return *this;
    }

    MaybeOwned(MaybeOwned&& rhs) noexcept(
        std::is_nothrow_move_constructible_v<T> &&
        std::is_nothrow_default_constructible_v<borrow_type>)
        : isBorrowed_(rhs.isBorrowed_) {
        if (TP_LIKELY(rhs.isBorrowed_)) {
            new (&borrow_) borrow_type();
            MaybeOwnedTraits<T>::assignBorrow(borrow_, rhs.borrow_);
        } else {
            new (&own_) T(std::move(rhs.own_));
        }
    }

    MaybeOwned& operator=(MaybeOwned&& rhs) noexcept(
        std::is_nothrow_move_assignable_v<T> &&
        std::is_nothrow_move_constructible_v<T> &&
        std::is_nothrow_destructible_v<T> &&
        std::is_nothrow_default_constructible_v<borrow_type> &&
        std::is_nothrow_destructible_v<borrow_type>) {
        if (this == &rhs) {
            return *this;
        }
        if (TP_UNLIKELY(!isBorrowed_)) {
            if (rhs.isBorrowed_) {
                own_.~T();
                new (&borrow_) borrow_type();
                MaybeOwnedTraits<T>::assignBorrow(borrow_, rhs.borrow_);
                isBorrowed_ = true;
            } else {
                own_ = std::move(rhs.own_);
            }
        } else {
            if (TP_LIKELY(rhs.isBorrowed_)) {
                MaybeOwnedTraits<T>::assignBorrow(borrow_, rhs.borrow_);
            } else {
                MaybeOwnedTraits<T>::destroyBorrow(borrow_);
                borrow_.~borrow_type();
                new (&own_) T(std::move(rhs.own_));
                isBorrowed_ = false;
            }
        }
        return *this;
    }

    static MaybeOwned borrowed(const T& t) noexcept(
        noexcept(MaybeOwnedTraits<T>::createBorrow(t))) {
        return MaybeOwned(t);
    }

    static MaybeOwned borrowed(T&&) = delete;

    static MaybeOwned owned(T&& t) noexcept(
        std::is_nothrow_move_constructible_v<T>) {
        return MaybeOwned(std::move(t));
    }

    template <class... Args>
    static MaybeOwned owned(std::in_place_t /*unused*/, Args&&... args) {
        return MaybeOwned(std::in_place, std::forward<Args>(args)...);
    }

    ~MaybeOwned() noexcept(
        std::is_nothrow_destructible_v<T> &&
        std::is_nothrow_destructible_v<borrow_type>) {
        if (TP_UNLIKELY(!isBorrowed_)) {
            own_.~T();
        } else {
            MaybeOwnedTraits<T>::destroyBorrow(borrow_);
            borrow_.~borrow_type();
        }
    }

    bool unsafeIsBorrowed() const noexcept {
        return isBorrowed_;
    }

    const T& operator*() const& noexcept {
        if (isBorrowed_) {
            assert(MaybeOwnedTraits<T>::debugBorrowIsValid(borrow_));
        }
        return TP_LIKELY(isBorrowed_)
            ? MaybeOwnedTraits<T>::referenceFromBorrow(borrow_)
            : own_;
    }

    const T* operator->() const noexcept {
        if (isBorrowed_) {
            assert(MaybeOwnedTraits<T>::debugBorrowIsValid(borrow_));
        }
        return TP_LIKELY(isBorrowed_)
            ? MaybeOwnedTraits<T>::pointerFromBorrow(borrow_)
            : &own_;
    }

    // Materialize an owning T: copies when borrowed, moves when already owned.
    T operator*() && {
        if (isBorrowed_) {
            assert(MaybeOwnedTraits<T>::debugBorrowIsValid(borrow_));
            return MaybeOwnedTraits<T>::referenceFromBorrow(borrow_);
        }
        return std::move(own_);
    }
};

// Zero-indirection borrowing traits for Tensor: stores a +0 Tensor handle
// directly inside MaybeOwned<Tensor> without touching TensorImpl refcounts.
template <>
struct MaybeOwnedTraits<Tensor> {
    using owned_type = Tensor;
    using borrow_type = Tensor;

    static borrow_type createBorrow(const owned_type& from) noexcept {
        return borrow_type(Tensor::unsafe_borrow_t{}, from);
    }

    static void assignBorrow(borrow_type& lhs, const borrow_type& rhs) noexcept {
        lhs.unsafeReleaseTensorImpl();
        lhs = borrow_type(Tensor::unsafe_borrow_t{}, rhs);
    }

    static void destroyBorrow(borrow_type& toDestroy) noexcept {
        toDestroy.unsafeReleaseTensorImpl();
    }

    static const owned_type& referenceFromBorrow(const borrow_type& borrow) noexcept {
        return borrow;
    }

    static const owned_type* pointerFromBorrow(const borrow_type& borrow) noexcept {
        return &borrow;
    }

    static bool debugBorrowIsValid(const borrow_type& /*borrow*/) noexcept {
        return true;
    }
};

// Smart wrapper for an object known to be uniquely owned (strong == 1,
// weak == 1) until destruction, avoiding an atomic refcount decrement when it
// leaves scope without escaping.
template <typename T>
class ExclusivelyOwned {
    using EOT = ExclusivelyOwnedTraits<T>;
    typename EOT::repr_type repr_;

public:
    ExclusivelyOwned() noexcept : repr_(EOT::nullRepr()) {}

    explicit ExclusivelyOwned(T&& t) noexcept
        : repr_(EOT::moveToRepr(std::move(t))) {}

    template <class... Args>
    explicit ExclusivelyOwned(std::in_place_t /*unused*/, Args&&... args)
        : repr_(EOT::createInPlace(std::forward<Args>(args)...)) {}

    ExclusivelyOwned(const ExclusivelyOwned&) = delete;
    ExclusivelyOwned& operator=(const ExclusivelyOwned&) = delete;

    ExclusivelyOwned(ExclusivelyOwned&& rhs) noexcept
        : repr_(std::move(rhs.repr_)) {
        rhs.repr_ = EOT::nullRepr();
    }

    ExclusivelyOwned& operator=(ExclusivelyOwned&& rhs) noexcept {
        if (this != &rhs) {
            EOT::destroyOwned(repr_);
            repr_ = std::move(rhs.repr_);
            rhs.repr_ = EOT::nullRepr();
        }
        return *this;
    }

    ExclusivelyOwned& operator=(T&& rhs) noexcept {
        EOT::destroyOwned(repr_);
        repr_ = EOT::moveToRepr(std::move(rhs));
        return *this;
    }

    ~ExclusivelyOwned() noexcept {
        EOT::destroyOwned(repr_);
    }

    explicit operator bool() const noexcept = delete;

    [[nodiscard]] operator T() && noexcept {
        return std::move(*this).take();
    }

    [[nodiscard]] T take() && noexcept {
        return EOT::take(repr_);
    }

    [[nodiscard]] typename EOT::pointer_type get() noexcept {
        return EOT::getImpl(repr_);
    }

    [[nodiscard]] typename EOT::const_pointer_type get() const noexcept {
        return EOT::getImpl(repr_);
    }

    [[nodiscard]] typename EOT::pointer_type operator->() noexcept {
        return get();
    }

    [[nodiscard]] typename EOT::const_pointer_type operator->() const noexcept {
        return get();
    }

    [[nodiscard]] T& operator*() & noexcept {
        return *get();
    }

    [[nodiscard]] const T& operator*() const& noexcept {
        return *get();
    }
};

template <>
struct ExclusivelyOwnedTraits<Tensor> {
    using repr_type = Tensor;
    using pointer_type = Tensor*;
    using const_pointer_type = const Tensor*;

    static repr_type nullRepr() noexcept {
        return Tensor();
    }

    template <class... Args>
    static repr_type createInPlace(Args&&... args) {
        return Tensor(std::forward<Args>(args)...);
    }

    static repr_type moveToRepr(Tensor&& x) noexcept {
        return std::move(x);
    }

    static void destroyOwned(Tensor& x) noexcept {
        TensorImpl* const raw = x.unsafeReleaseTensorImpl();
        if (!raw) return;
        intrusive_ptr<TensorImpl>::destroy_exclusively_owned(raw);
    }

    static Tensor take(Tensor& x) noexcept {
        return std::move(x);
    }

    static pointer_type getImpl(repr_type& x) noexcept {
        return &x;
    }

    static const_pointer_type getImpl(const repr_type& x) noexcept {
        return &x;
    }
};

// Non-owning 8-byte reference to a Tensor (which may be undefined), avoiding
// atomic reference-count modifications.
class P10_API TensorRef {
public:
    TensorRef() noexcept = default;

    explicit TensorRef(const Tensor& src) noexcept
        : ref_(Tensor::unsafe_borrow_t{}, src) {}

    TensorRef(Tensor&&) = delete;

    TensorRef(const TensorRef& rhs) noexcept
        : ref_(Tensor::unsafe_borrow_t{}, rhs.ref_) {}

    TensorRef(TensorRef&& rhs) noexcept
        : ref_(Tensor::unsafe_borrow_t{}, rhs.ref_) {
        rhs.ref_.unsafeReleaseTensorImpl();
    }

    TensorRef& operator=(TensorRef rhs) noexcept {
        ref_.swap_impl(rhs.ref_);
        return *this;
    }

    ~TensorRef() noexcept {
        ref_.unsafeReleaseTensorImpl();
    }

    const Tensor& operator*() const& noexcept { return ref_; }
    const Tensor* operator->() const& noexcept { return &ref_; }
    const Tensor& get() const& noexcept { return ref_; }

private:
    Tensor ref_;
};

// Non-owning 8-byte optional reference to a Tensor.  An undefined Tensor
// represents the disengaged state, matching std::optional<Tensor> without
// bumping refcounts or copying wrappers.
class P10_API OptionalTensorRef {
public:
    OptionalTensorRef() noexcept = default;
    OptionalTensorRef(std::nullopt_t) noexcept {}

    OptionalTensorRef(const Tensor& src) noexcept
        : ref_(Tensor::unsafe_borrow_t{}, src) {}

    OptionalTensorRef(const std::optional<Tensor>& opt) noexcept {
        if (opt.has_value()) {
            ref_ = Tensor(Tensor::unsafe_borrow_t{}, *opt);
        }
    }

    OptionalTensorRef(Tensor&&) = delete;

    OptionalTensorRef(const OptionalTensorRef& rhs) noexcept
        : ref_(Tensor::unsafe_borrow_t{}, rhs.ref_) {}

    OptionalTensorRef(OptionalTensorRef&& rhs) noexcept
        : ref_(Tensor::unsafe_borrow_t{}, rhs.ref_) {
        rhs.ref_.unsafeReleaseTensorImpl();
    }

    OptionalTensorRef& operator=(OptionalTensorRef rhs) noexcept {
        ref_.swap_impl(rhs.ref_);
        return *this;
    }

    ~OptionalTensorRef() noexcept {
        ref_.unsafeReleaseTensorImpl();
    }

    bool has_value() const noexcept { return ref_.defined(); }
    explicit operator bool() const noexcept { return ref_.defined(); }
    const Tensor& getTensorRef() const& noexcept { return ref_; }
    const Tensor& operator*() const& noexcept { return ref_; }
    const Tensor* operator->() const& noexcept { return &ref_; }

private:
    Tensor ref_;
};

inline MaybeOwned<Tensor> borrow_from_optional_tensor(
    const std::optional<Tensor>& opt) noexcept {
    return opt.has_value()
        ? MaybeOwned<Tensor>::borrowed(*opt)
        : MaybeOwned<Tensor>::owned(std::in_place);
}

inline MaybeOwned<Tensor> Tensor::expect_contiguous(
    MemoryFormat memory_format) const & {
    if (!defined() || is_contiguous(memory_format)) {
        return MaybeOwned<Tensor>::borrowed(*this);
    }
    return MaybeOwned<Tensor>::owned(
        contiguous(static_cast<int64_t>(memory_format)));
}

} // namespace tensorplay
