#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "ArrayRef.h"
#include "Exception.h"
#include "Macros.h"
#include "SymBool.h"
#include "SymInt.h"

namespace tensorplay {

static_assert(sizeof(SymInt) == sizeof(int64_t),
              "SymInt must occupy a single 64-bit word for zero-copy array views");

// Non-owning view over a contiguous sequence of SymInt values.
class P10_API SymIntArrayRef {
public:
    using iterator = const SymInt*;
    using const_iterator = const SymInt*;
    using size_type = size_t;
    using value_type = SymInt;

    SymIntArrayRef() noexcept : data_(nullptr), length_(0) {}
    SymIntArrayRef(const SymInt* data, size_t length) noexcept
        : data_(data), length_(length) {}
    SymIntArrayRef(const std::vector<SymInt>& vec) noexcept
        : data_(vec.data()), length_(vec.size()) {}
    template <size_t N>
    constexpr SymIntArrayRef(const SymInt (&arr)[N]) noexcept
        : data_(arr), length_(N) {}

    iterator begin() const noexcept { return data_; }
    iterator end() const noexcept { return data_ + length_; }
    const_iterator cbegin() const noexcept { return data_; }
    const_iterator cend() const noexcept { return data_ + length_; }

    bool empty() const noexcept { return length_ == 0; }
    size_t size() const noexcept { return length_; }
    const SymInt* data() const noexcept { return data_; }

    const SymInt& operator[](size_t index) const noexcept { return data_[index]; }
    const SymInt& front() const noexcept { return data_[0]; }
    const SymInt& back() const noexcept { return data_[length_ - 1]; }

    SymIntArrayRef slice(size_t begin, size_t end) const noexcept {
        if (begin >= end) return SymIntArrayRef();
        return SymIntArrayRef(data_ + begin, end - begin);
    }

    std::vector<SymInt> vec() const {
        return std::vector<SymInt>(data_, data_ + length_);
    }

    operator std::vector<SymInt>() const { return vec(); }

    bool equals(SymIntArrayRef other) const {
        if (length_ != other.length_) return false;
        if (data_ == other.data_) return true;
        for (size_t i = 0; i < length_; ++i) {
            if (data_[i] != other.data_[i]) return false;
        }
        return true;
    }

    friend bool operator==(SymIntArrayRef a, SymIntArrayRef b) { return a.equals(b); }
    friend bool operator!=(SymIntArrayRef a, SymIntArrayRef b) { return !a.equals(b); }

private:
    const SymInt* data_;
    size_t length_;
};

inline IntArrayRef asIntArrayRefUnchecked(SymIntArrayRef ar) noexcept {
    return IntArrayRef(reinterpret_cast<const int64_t*>(ar.data()), ar.size());
}

inline std::optional<IntArrayRef> asIntArrayRefSlowOpt(SymIntArrayRef ar) noexcept {
    for (const SymInt& item : ar) {
        if (item.is_heap_allocated()) {
            return std::nullopt;
        }
    }
    return asIntArrayRefUnchecked(ar);
}

inline IntArrayRef asIntArrayRefSlow(SymIntArrayRef ar, const char* file, int64_t line) {
    for (const SymInt& item : ar) {
        TP_CHECK(!item.is_heap_allocated(),
                 file, ":", line,
                 ": SymIntArrayRef expected to contain only concrete integers");
    }
    return asIntArrayRefUnchecked(ar);
}

inline std::vector<int64_t> asIntArrayRefSlowAlloc(
    SymIntArrayRef ar, const char* file, int64_t line) {
    std::vector<int64_t> result(ar.size(), 0);
    for (size_t i = 0; i < ar.size(); ++i) {
        result[i] = ar[i].guard_int(file, line);
    }
    return result;
}

#define TP_AS_INTARRAYREF_SLOW(a) ::tensorplay::asIntArrayRefSlow((a), __FILE__, __LINE__)
#define TP_AS_INTARRAYREF_SLOW_ALLOC(a) \
    ::tensorplay::asIntArrayRefSlowAlloc((a), __FILE__, __LINE__)

inline SymIntArrayRef fromIntArrayRefUnchecked(IntArrayRef ar) noexcept {
    return SymIntArrayRef(reinterpret_cast<const SymInt*>(ar.data()), ar.size());
}

inline SymIntArrayRef fromIntArrayRefKnownNonNegative(IntArrayRef ar) noexcept {
    return fromIntArrayRefUnchecked(ar);
}

inline SymIntArrayRef fromIntArrayRefSlow(IntArrayRef ar) {
    for (int64_t value : ar) {
        TP_CHECK(SymInt::check_range(value),
                 "IntArrayRef contains an int that cannot be represented inline as SymInt: ",
                 value);
    }
    return fromIntArrayRefUnchecked(ar);
}

inline SymBool sym_equals(SymIntArrayRef lhs, SymIntArrayRef rhs) {
    if (lhs.size() != rhs.size()) {
        return SymBool(false);
    }
    SymBool result(true);
    for (size_t i = 0; i < rhs.size(); ++i) {
        SymBool eq = sym_eq(lhs[i], rhs[i]);
        auto maybe = eq.maybe_as_bool();
        if (maybe.has_value() && !*maybe) {
            return eq;
        }
        result = result.sym_and(eq);
    }
    return result;
}

} // namespace tensorplay
