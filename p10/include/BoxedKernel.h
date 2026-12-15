#pragma once

#include <any>
#include <functional>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "DispatchKey.h"

namespace tensorplay {

class OperatorHandle;

// One slot per argument, replaced by one slot per result. Values are owned,
// except for explicit std::ref/std::cref borrows that live through the call.
// In-place and out operands must be borrowed so a returned reference points
// at the caller's object even after the argument stack has been consumed.
using BoxedStack = std::vector<std::any>;
using BoxedKernelFunction = void (*)(const OperatorHandle&, DispatchKey, BoxedStack&);

namespace boxed {

template <typename T>
const T& read(const std::any& slot) {
    if (auto* value = std::any_cast<T>(&slot)) return *value;
    if (auto* ref = std::any_cast<std::reference_wrapper<const T>>(&slot)) return ref->get();
    if (auto* ref = std::any_cast<std::reference_wrapper<T>>(&slot)) return ref->get();
    throw std::invalid_argument("boxed argument has the wrong type");
}

template <typename T>
T& mutable_ref(const std::any& slot) {
    if (auto* ref = std::any_cast<std::reference_wrapper<T>>(&slot)) return ref->get();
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
T argument(const std::any& value) {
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
            if (auto* ref = std::any_cast<std::reference_wrapper<Base>>(&slot)) {
                if (std::addressof(ref->get()) == std::addressof(value)) return;
            }
            if constexpr (std::is_const_v<Base>) {
                using Mutable = std::remove_const_t<Base>;
                if (auto* ref = std::any_cast<std::reference_wrapper<Mutable>>(&slot)) {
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
T take(std::any& slot, const BoxedStack& borrows) {
    if constexpr (std::is_lvalue_reference_v<T>) {
        auto& ref = mutable_ref<std::remove_reference_t<T>>(slot);
        check_borrow(borrows, ref);
        return ref;
    } else {
        if (auto* owned = std::any_cast<T>(&slot)) return std::move(*owned);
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
