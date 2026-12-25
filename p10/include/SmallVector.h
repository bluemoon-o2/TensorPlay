#pragma once

#include "Macros.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace tensorplay {

// Inline-buffered contiguous sequence holding up to N elements without heap
// allocation, spilling to dynamic storage automatically when growing past N.
template <typename T, size_t N>
class SmallVector {
public:
    using value_type = T;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    SmallVector() noexcept : data_(inline_ptr()), size_(0), capacity_(N) {}

    explicit SmallVector(size_t count) : SmallVector() {
        resize(count);
    }

    SmallVector(size_t count, const T& value) : SmallVector() {
        assign(count, value);
    }

    SmallVector(std::initializer_list<T> init) : SmallVector() {
        reserve(init.size());
        for (const auto& item : init) {
            emplace_back(item);
        }
    }

    template <typename InputIt,
              typename = std::enable_if_t<!std::is_integral_v<InputIt>>>
    SmallVector(InputIt first, InputIt last) : SmallVector() {
        for (; first != last; ++first) {
            emplace_back(*first);
        }
    }

    SmallVector(const SmallVector& other) : SmallVector() {
        reserve(other.size_);
        for (size_t i = 0; i < other.size_; ++i) {
            ::new (static_cast<void*>(data_ + i)) T(other.data_[i]);
        }
        size_ = other.size_;
    }

    SmallVector(SmallVector&& other) noexcept(
        std::is_nothrow_move_constructible_v<T>)
        : SmallVector() {
        if (!other.is_inline()) {
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = other.inline_ptr();
            other.size_ = 0;
            other.capacity_ = N;
        } else {
            for (size_t i = 0; i < other.size_; ++i) {
                ::new (static_cast<void*>(data_ + i)) T(std::move(other.data_[i]));
            }
            size_ = other.size_;
            other.clear();
        }
    }

    SmallVector& operator=(const SmallVector& other) {
        if (this == &other) return *this;
        clear();
        reserve(other.size_);
        for (size_t i = 0; i < other.size_; ++i) {
            ::new (static_cast<void*>(data_ + i)) T(other.data_[i]);
        }
        size_ = other.size_;
        return *this;
    }

    SmallVector& operator=(SmallVector&& other) noexcept(
        std::is_nothrow_move_constructible_v<T>) {
        if (this == &other) return *this;
        clear();
        if (!other.is_inline()) {
            free_heap();
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = other.inline_ptr();
            other.size_ = 0;
            other.capacity_ = N;
        } else {
            reserve(other.size_);
            for (size_t i = 0; i < other.size_; ++i) {
                ::new (static_cast<void*>(data_ + i)) T(std::move(other.data_[i]));
            }
            size_ = other.size_;
            other.clear();
        }
        return *this;
    }

    ~SmallVector() noexcept {
        clear();
        free_heap();
    }

    bool is_inline() const noexcept { return data_ == inline_ptr(); }

    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return capacity_; }
    bool empty() const noexcept { return size_ == 0; }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }

    iterator begin() noexcept { return data_; }
    iterator end() noexcept { return data_ + size_; }
    const_iterator begin() const noexcept { return data_; }
    const_iterator end() const noexcept { return data_ + size_; }
    const_iterator cbegin() const noexcept { return data_; }
    const_iterator cend() const noexcept { return data_ + size_; }

    reference operator[](size_t i) noexcept {
        assert(i < size_);
        return data_[i];
    }
    const_reference operator[](size_t i) const noexcept {
        assert(i < size_);
        return data_[i];
    }

    reference front() noexcept { return data_[0]; }
    const_reference front() const noexcept { return data_[0]; }
    reference back() noexcept { return data_[size_ - 1]; }
    const_reference back() const noexcept { return data_[size_ - 1]; }

    void reserve(size_t new_cap) {
        if (new_cap <= capacity_) return;
        size_t grown = capacity_ * 2;
        if (grown < new_cap) grown = new_cap;
        T* next = static_cast<T*>(::operator new(grown * sizeof(T), std::align_val_t{alignof(T)}));
        size_t built = 0;
        try {
            for (; built < size_; ++built) {
                ::new (static_cast<void*>(next + built)) T(std::move_if_noexcept(data_[built]));
            }
        } catch (...) {
            for (size_t j = built; j > 0; --j) {
                next[j - 1].~T();
            }
            ::operator delete(next, std::align_val_t{alignof(T)});
            throw;
        }
        for (size_t j = size_; j > 0; --j) {
            data_[j - 1].~T();
        }
        free_heap();
        data_ = next;
        capacity_ = grown;
    }

    template <typename... Args>
    reference emplace_back(Args&&... args) {
        if (TP_UNLIKELY(size_ == capacity_)) {
            reserve(capacity_ + 1);
        }
        T* slot = ::new (static_cast<void*>(data_ + size_)) T(std::forward<Args>(args)...);
        ++size_;
        return *slot;
    }

    void push_back(const T& value) {
        if (TP_UNLIKELY(size_ == capacity_)) {
            T copy(value);
            reserve(capacity_ + 1);
            ::new (static_cast<void*>(data_ + size_)) T(std::move(copy));
            ++size_;
            return;
        }
        ::new (static_cast<void*>(data_ + size_)) T(value);
        ++size_;
    }

    void push_back(T&& value) {
        if (TP_UNLIKELY(size_ == capacity_)) {
            T moved(std::move(value));
            reserve(capacity_ + 1);
            ::new (static_cast<void*>(data_ + size_)) T(std::move(moved));
            ++size_;
            return;
        }
        ::new (static_cast<void*>(data_ + size_)) T(std::move(value));
        ++size_;
    }

    void pop_back() noexcept {
        assert(size_ > 0);
        --size_;
        data_[size_].~T();
    }

    void clear() noexcept {
        for (size_t i = size_; i > 0; --i) {
            data_[i - 1].~T();
        }
        size_ = 0;
    }

    void resize(size_t count) {
        if (count < size_) {
            for (size_t i = size_; i > count; --i) {
                data_[i - 1].~T();
            }
            size_ = count;
        } else if (count > size_) {
            reserve(count);
            for (size_t i = size_; i < count; ++i) {
                ::new (static_cast<void*>(data_ + i)) T();
            }
            size_ = count;
        }
    }

    void resize(size_t count, const T& value) {
        if (count < size_) {
            for (size_t i = size_; i > count; --i) {
                data_[i - 1].~T();
            }
            size_ = count;
        } else if (count > size_) {
            reserve(count);
            for (size_t i = size_; i < count; ++i) {
                ::new (static_cast<void*>(data_ + i)) T(value);
            }
            size_ = count;
        }
    }

    void assign(size_t count, const T& value) {
        clear();
        resize(count, value);
    }

    iterator erase(const_iterator pos) {
        assert(pos >= begin() && pos < end());
        size_t idx = static_cast<size_t>(pos - begin());
        for (size_t i = idx; i + 1 < size_; ++i) {
            data_[i] = std::move(data_[i + 1]);
        }
        pop_back();
        return data_ + idx;
    }

    friend bool operator==(const SmallVector& a, const SmallVector& b) {
        return a.size_ == b.size_ &&
               std::equal(a.begin(), a.end(), b.begin());
    }
    friend bool operator!=(const SmallVector& a, const SmallVector& b) {
        return !(a == b);
    }

private:
    T* inline_ptr() noexcept {
        return std::launder(reinterpret_cast<T*>(inline_storage_));
    }
    const T* inline_ptr() const noexcept {
        return std::launder(reinterpret_cast<const T*>(inline_storage_));
    }
    void free_heap() noexcept {
        if (!is_inline()) {
            ::operator delete(data_, std::align_val_t{alignof(T)});
        }
    }

    T* data_;
    size_t size_;
    size_t capacity_;
    alignas(T) std::byte inline_storage_[sizeof(T) * (N > 0 ? N : 1)];
};

} // namespace tensorplay
