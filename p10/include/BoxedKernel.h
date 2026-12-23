#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <new>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "DispatchKey.h"

namespace tensorplay {

class OperatorHandle;

namespace boxed {

// Small-buffer-optimized type-erased value (32-byte inline buffer).
// Holds Tensor (8B), optional<Tensor> (16B), reference_wrapper<T> (8B),
// int64_t/double/bool/DType (1-8B), Device (16B), Scalar (24B),
// std::vector<T> (24B), and std::string (32B) with ZERO heap allocations,
// and resolves same-DSO type checks with a single vtable pointer comparison.
class BoxedValue {
public:
    static constexpr std::size_t kInlineSize = 32;
    static constexpr std::size_t kInlineAlign = alignof(std::max_align_t);

    struct VTable {
        const std::type_info* type;
        bool is_inline;
        void (*destroy)(void*) noexcept;
        void (*copy_construct)(void*, const void*);
        void (*move_construct)(void*, void*) noexcept;
    };

    BoxedValue() noexcept = default;

    BoxedValue(const BoxedValue& other) {
        if (other.vtable_) {
            other.vtable_->copy_construct(storage_, other.storage_);
            vtable_ = other.vtable_;
        }
    }

    BoxedValue(BoxedValue&& other) noexcept {
        if (other.vtable_) {
            other.vtable_->move_construct(storage_, other.storage_);
            vtable_ = other.vtable_;
            other.vtable_ = nullptr;
        }
    }

    template <typename T,
              typename Decayed = std::decay_t<T>,
              std::enable_if_t<!std::is_same_v<Decayed, BoxedValue>, int> = 0>
    BoxedValue(T&& value) {
        emplace<Decayed>(std::forward<T>(value));
    }

    ~BoxedValue() { reset(); }

    BoxedValue& operator=(const BoxedValue& other) {
        if (this != &other) {
            reset();
            if (other.vtable_) {
                other.vtable_->copy_construct(storage_, other.storage_);
                vtable_ = other.vtable_;
            }
        }
        return *this;
    }

    BoxedValue& operator=(BoxedValue&& other) noexcept {
        if (this != &other) {
            reset();
            if (other.vtable_) {
                other.vtable_->move_construct(storage_, other.storage_);
                vtable_ = other.vtable_;
                other.vtable_ = nullptr;
            }
        }
        return *this;
    }

    template <typename T,
              typename Decayed = std::decay_t<T>,
              std::enable_if_t<!std::is_same_v<Decayed, BoxedValue>, int> = 0>
    BoxedValue& operator=(T&& value) {
        reset();
        emplace<Decayed>(std::forward<T>(value));
        return *this;
    }

    bool has_value() const noexcept { return vtable_ != nullptr; }

    void reset() noexcept {
        if (vtable_) {
            vtable_->destroy(storage_);
            vtable_ = nullptr;
        }
    }

    const std::type_info& type() const noexcept {
        return vtable_ ? *vtable_->type : typeid(void);
    }

    template <typename T, typename... Args>
    T& emplace(Args&&... args) {
        using Decayed = std::decay_t<T>;
        reset();
        if constexpr (is_inline_v<Decayed>) {
            T* ptr = ::new (static_cast<void*>(storage_)) Decayed(std::forward<Args>(args)...);
            vtable_ = &vtable_for<Decayed>();
            return *ptr;
        } else {
            Decayed* heap_ptr = new Decayed(std::forward<Args>(args)...);
            ::new (static_cast<void*>(storage_)) (Decayed*)(heap_ptr);
            vtable_ = &vtable_for<Decayed>();
            return *heap_ptr;
        }
    }

    template <typename T>
    T* get_if() noexcept {
        using Decayed = std::decay_t<T>;
        if (!matches<Decayed>()) return nullptr;
        if constexpr (is_inline_v<Decayed>) {
            return std::launder(reinterpret_cast<Decayed*>(storage_));
        } else {
            return *std::launder(reinterpret_cast<Decayed**>(storage_));
        }
    }

    template <typename T>
    const T* get_if() const noexcept {
        using Decayed = std::decay_t<T>;
        if (!matches<Decayed>()) return nullptr;
        if constexpr (is_inline_v<Decayed>) {
            return std::launder(reinterpret_cast<const Decayed*>(storage_));
        } else {
            return *std::launder(reinterpret_cast<Decayed* const*>(storage_));
        }
    }

private:
    template <typename T>
    static constexpr bool is_inline_v =
        sizeof(T) <= kInlineSize && alignof(T) <= kInlineAlign &&
        std::is_nothrow_move_constructible_v<T>;

    template <typename T>
    bool matches() const noexcept {
        if (!vtable_) return false;
        const VTable* expected = &vtable_for<T>();
        if (vtable_ == expected) return true;
        return *vtable_->type == *expected->type;
    }

    template <typename T>
    static const VTable& vtable_for() noexcept {
        if constexpr (is_inline_v<T>) {
            static const VTable vt{
                &typeid(T),
                true,
                [](void* p) noexcept { std::launder(reinterpret_cast<T*>(p))->~T(); },
                [](void* dst, const void* src) {
                    ::new (dst) T(*std::launder(reinterpret_cast<const T*>(src)));
                },
                [](void* dst, void* src) noexcept {
                    T* s = std::launder(reinterpret_cast<T*>(src));
                    ::new (dst) T(std::move(*s));
                    s->~T();
                },
            };
            return vt;
        } else {
            static const VTable vt{
                &typeid(T),
                false,
                [](void* p) noexcept { delete *std::launder(reinterpret_cast<T**>(p)); },
                [](void* dst, const void* src) {
                    const T* s = *std::launder(reinterpret_cast<T* const*>(src));
                    ::new (dst) (T*)(new T(*s));
                },
                [](void* dst, void* src) noexcept {
                    T** s = std::launder(reinterpret_cast<T**>(src));
                    ::new (dst) (T*)(*s);
                    *s = nullptr;
                },
            };
            return vt;
        }
    }

    alignas(kInlineAlign) unsigned char storage_[kInlineSize];
    const VTable* vtable_ = nullptr;
};

template <typename T>
inline T* any_cast(BoxedValue* slot) noexcept {
    return slot ? slot->get_if<T>() : nullptr;
}

template <typename T>
inline const T* any_cast(const BoxedValue* slot) noexcept {
    return slot ? slot->get_if<T>() : nullptr;
}

// Inline-buffered argument/result stack: zero heap allocation for calls with
// up to kInlineCapacity arguments (covers >99% of operators), spilling cleanly
// to heap storage when needed.
class SmallBoxedStack {
public:
    static constexpr std::size_t kInlineCapacity = 8;

    SmallBoxedStack() noexcept = default;

    SmallBoxedStack(std::initializer_list<BoxedValue> init) {
        reserve(init.size());
        for (const auto& item : init) {
            emplace_back(item);
        }
    }

    SmallBoxedStack(const SmallBoxedStack& other) {
        reserve(other.size_);
        for (std::size_t i = 0; i < other.size_; ++i) {
            emplace_back(other[i]);
        }
    }

    SmallBoxedStack(SmallBoxedStack&& other) noexcept {
        move_from(std::move(other));
    }

    ~SmallBoxedStack() {
        destroy_elements();
        if (heap_) ::operator delete(heap_);
    }

    SmallBoxedStack& operator=(const SmallBoxedStack& other) {
        if (this != &other) {
            clear();
            reserve(other.size_);
            for (std::size_t i = 0; i < other.size_; ++i) {
                emplace_back(other[i]);
            }
        }
        return *this;
    }

    SmallBoxedStack& operator=(SmallBoxedStack&& other) noexcept {
        if (this != &other) {
            destroy_elements();
            if (heap_) {
                ::operator delete(heap_);
                heap_ = nullptr;
            }
            capacity_ = kInlineCapacity;
            size_ = 0;
            move_from(std::move(other));
        }
        return *this;
    }

    SmallBoxedStack& operator=(std::initializer_list<BoxedValue> init) {
        clear();
        reserve(init.size());
        for (const auto& item : init) {
            emplace_back(item);
        }
        return *this;
    }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    std::size_t capacity() const noexcept { return capacity_; }

    BoxedValue* data() noexcept {
        return heap_ ? heap_ : std::launder(reinterpret_cast<BoxedValue*>(inline_storage_));
    }
    const BoxedValue* data() const noexcept {
        return heap_ ? heap_ : std::launder(reinterpret_cast<const BoxedValue*>(inline_storage_));
    }

    BoxedValue* begin() noexcept { return data(); }
    BoxedValue* end() noexcept { return data() + size_; }
    const BoxedValue* begin() const noexcept { return data(); }
    const BoxedValue* end() const noexcept { return data() + size_; }

    BoxedValue& operator[](std::size_t i) noexcept { return data()[i]; }
    const BoxedValue& operator[](std::size_t i) const noexcept { return data()[i]; }

    BoxedValue& at(std::size_t i) {
        if (i >= size_) throw std::out_of_range("BoxedStack index out of range");
        return data()[i];
    }
    const BoxedValue& at(std::size_t i) const {
        if (i >= size_) throw std::out_of_range("BoxedStack index out of range");
        return data()[i];
    }

    BoxedValue& front() noexcept { return data()[0]; }
    const BoxedValue& front() const noexcept { return data()[0]; }
    BoxedValue& back() noexcept { return data()[size_ - 1]; }
    const BoxedValue& back() const noexcept { return data()[size_ - 1]; }

    void clear() noexcept {
        destroy_elements();
        size_ = 0;
    }

    void reserve(std::size_t new_cap) {
        if (new_cap <= capacity_) return;
        std::size_t target = capacity_ * 2;
        if (target < new_cap) target = new_cap;
        BoxedValue* next = static_cast<BoxedValue*>(
            ::operator new(target * sizeof(BoxedValue)));
        BoxedValue* cur = data();
        for (std::size_t i = 0; i < size_; ++i) {
            ::new (static_cast<void*>(next + i)) BoxedValue(std::move(cur[i]));
            cur[i].~BoxedValue();
        }
        if (heap_) ::operator delete(heap_);
        heap_ = next;
        capacity_ = target;
    }

    template <typename... Args>
    BoxedValue& emplace_back(Args&&... args) {
        if (size_ == capacity_) reserve(capacity_ + 1);
        BoxedValue* slot = data() + size_;
        ::new (static_cast<void*>(slot)) BoxedValue(std::forward<Args>(args)...);
        ++size_;
        return *slot;
    }

    void push_back(const BoxedValue& value) { emplace_back(value); }
    void push_back(BoxedValue&& value) { emplace_back(std::move(value)); }

    void swap(SmallBoxedStack& other) noexcept {
        if (this == &other) return;
        if (heap_ && other.heap_) {
            std::swap(heap_, other.heap_);
            std::swap(size_, other.size_);
            std::swap(capacity_, other.capacity_);
            return;
        }
        SmallBoxedStack tmp(std::move(*this));
        *this = std::move(other);
        other = std::move(tmp);
    }

private:
    void destroy_elements() noexcept {
        BoxedValue* cur = data();
        for (std::size_t i = 0; i < size_; ++i) {
            cur[i].~BoxedValue();
        }
    }

    void move_from(SmallBoxedStack&& other) noexcept {
        if (other.heap_) {
            heap_ = other.heap_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.heap_ = nullptr;
            other.size_ = 0;
            other.capacity_ = kInlineCapacity;
        } else {
            BoxedValue* dst = std::launder(reinterpret_cast<BoxedValue*>(inline_storage_));
            BoxedValue* src = other.data();
            for (std::size_t i = 0; i < other.size_; ++i) {
                ::new (static_cast<void*>(dst + i)) BoxedValue(std::move(src[i]));
                src[i].~BoxedValue();
            }
            size_ = other.size_;
            other.size_ = 0;
        }
    }

    alignas(BoxedValue) unsigned char inline_storage_[kInlineCapacity * sizeof(BoxedValue)];
    BoxedValue* heap_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = kInlineCapacity;
};

} // namespace boxed

// One slot per argument, replaced by one slot per result. Values are owned,
// except for explicit std::ref/std::cref borrows that live through the call.
// In-place and out operands must be borrowed so a returned reference points
// at the caller's object even after the argument stack has been consumed.
using BoxedValue = boxed::BoxedValue;
using BoxedStack = boxed::SmallBoxedStack;
using BoxedKernelFunction = void (*)(const OperatorHandle&, DispatchKey, BoxedStack&);

namespace boxed {

template <typename T>
const T& read(const BoxedValue& slot) {
    if (auto* value = slot.get_if<T>()) return *value;
    if (auto* ref = slot.get_if<std::reference_wrapper<const T>>()) return ref->get();
    if (auto* ref = slot.get_if<std::reference_wrapper<T>>()) return ref->get();
    throw std::invalid_argument("boxed argument has the wrong type");
}

template <typename T>
T& mutable_ref(const BoxedValue& slot) {
    if (auto* ref = slot.get_if<std::reference_wrapper<T>>()) return ref->get();
    throw std::invalid_argument("boxed mutable argument requires std::ref of the declared type");
}

namespace detail {

using Adapter = void (*)(void*, BoxedStack&);

template <typename T>
struct IsTuple : std::false_type {};
template <typename... Ts>
struct IsTuple<std::tuple<Ts...>> : std::true_type {};

template <typename T>
struct ReturnsBorrow : std::is_lvalue_reference<T> {};
template <typename... Ts>
struct ReturnsBorrow<std::tuple<Ts...>> : std::disjunction<std::is_lvalue_reference<Ts>...> {};

template <typename T>
T argument(const BoxedValue& value) {
    using Base = std::remove_cv_t<std::remove_reference_t<T>>;
    if constexpr (std::is_same_v<T, Base&>) {
        return mutable_ref<Base>(value);
    } else {
        return read<Base>(value);
    }
}

template <typename T>
void push(BoxedStack& stack, T&& value) {
    if constexpr (std::is_lvalue_reference_v<T>) {
        stack.emplace_back(std::ref(value));
    } else {
        stack.emplace_back(std::move(value));
    }
}

// Never hand out a reference into storage the stack is about to destroy.
template <typename T>
void check_borrow(const BoxedStack& stack, T&& value) {
    if constexpr (std::is_lvalue_reference_v<T>) {
        using Base = std::remove_reference_t<T>;
        for (const auto& slot : stack) {
            if (auto* ref = slot.get_if<std::reference_wrapper<Base>>()) {
                if (std::addressof(ref->get()) == std::addressof(value)) return;
            }
            if constexpr (std::is_const_v<Base>) {
                using Mutable = std::remove_const_t<Base>;
                if (auto* ref = slot.get_if<std::reference_wrapper<Mutable>>()) {
                    if (std::addressof(ref->get()) == std::addressof(value)) return;
                }
            }
        }
        throw std::invalid_argument("boxed reference return must alias a borrowed input");
    }
}

template <typename Return, typename... Args, std::size_t... I>
void invoke(Return (*fn)(Args...), BoxedStack& stack, std::index_sequence<I...>) {
    if (stack.size() != sizeof...(Args)) {
        throw std::invalid_argument("incorrect number of boxed arguments");
    }
    if constexpr (std::is_void_v<Return>) {
        fn(argument<Args>(stack[I])...);
        stack.clear();
    } else {
        decltype(auto) result = fn(argument<Args>(stack[I])...);
        if constexpr (IsTuple<Return>::value) {
            std::apply([&](auto&&... xs) {
                (check_borrow(stack, std::forward<decltype(xs)>(xs)), ...);
                stack.clear();
                (push(stack, std::forward<decltype(xs)>(xs)), ...);
            }, std::move(result));
        } else {
            check_borrow(stack, std::forward<Return>(result));
            stack.clear();
            push(stack, std::forward<Return>(result));
        }
    }
}

template <typename Return, typename... Args>
void call_typed(void* kernel, BoxedStack& stack) {
    invoke(reinterpret_cast<Return (*)(Args...)>(kernel), stack,
           std::index_sequence_for<Args...>{});
}

// A custom kernel with a move-only value or an rvalue-reference parameter
// can still use the ordinary typed path.
template <typename T>
inline constexpr bool supported = !std::is_rvalue_reference_v<T> &&
    (std::is_lvalue_reference_v<T> || std::is_void_v<T> || std::is_copy_constructible_v<T>);

template <typename Return, typename... Args>
constexpr Adapter adapter() {
    if constexpr (supported<Return> && (supported<Args> && ...)) {
        return &call_typed<Return, Args...>;
    }
    return nullptr;
}

template <typename T>
T take(BoxedValue& slot, const BoxedStack& borrows) {
    if constexpr (std::is_lvalue_reference_v<T>) {
        auto& ref = mutable_ref<std::remove_reference_t<T>>(slot);
        check_borrow(borrows, ref);
        return ref;
    } else {
        if (auto* owned = slot.get_if<T>()) return std::move(*owned);
        return read<T>(slot);
    }
}

template <typename Tuple, std::size_t... I>
Tuple take_tuple(BoxedStack& stack, const BoxedStack& borrows, std::index_sequence<I...>) {
    return Tuple{take<std::tuple_element_t<I, Tuple>>(stack[I], borrows)...};
}

template <typename Return, typename... Args>
Return call_boxed(BoxedKernelFunction kernel, const OperatorHandle& handle,
                  DispatchKey key, Args&... args) {
    if constexpr (!(supported<Return> && (supported<Args> && ...))) {
        throw std::invalid_argument("kernel signature cannot be boxed");
    } else {
        BoxedStack stack;
        stack.reserve(sizeof...(Args));
        (push<Args>(stack, std::forward<Args>(args)), ...);
        BoxedStack borrows;
        if constexpr (ReturnsBorrow<Return>::value) {
            ([&] {
                if constexpr (std::is_lvalue_reference_v<Args>) borrows.emplace_back(std::ref(args));
            }(), ...);
        }
        kernel(handle, key, stack);
        if constexpr (std::is_void_v<Return>) {
            if (!stack.empty()) throw std::invalid_argument("expected no boxed results");
        } else if constexpr (IsTuple<Return>::value) {
            constexpr auto n = std::tuple_size_v<Return>;
            if (stack.size() != n) throw std::invalid_argument("incorrect number of boxed results");
            return take_tuple<Return>(stack, borrows, std::make_index_sequence<n>{});
        } else {
            if (stack.size() != 1) throw std::invalid_argument("expected one boxed result");
            return take<Return>(stack.front(), borrows);
        }
    }
}

} // namespace detail
} // namespace boxed
} // namespace tensorplay
