#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include "Macros.h"
#include "ArrayRef.h"

namespace tensorplay {

// Manages a tensor's sizes and strides with inline storage for up to
// kInlineSize dimensions. Tensors of
// rank <= kInlineSize (the overwhelming majority) are created and copied with
// zero heap allocations.
class P10_API SizesAndStrides {
public:
    static constexpr size_t kInlineSize = 5;

    // Default constructor: 0-dim (scalar) tensor.
    SizesAndStrides() noexcept : size_(0), inline_storage_{}, numel_cache_(-1) {}

    ~SizesAndStrides() noexcept {
        if (!is_inline()) {
            delete[] out_of_line_;
        }
    }

    // Constructor with sizes only (computes contiguous strides)
    explicit SizesAndStrides(const std::vector<int64_t>& sizes);

    // Constructor with sizes and strides
    SizesAndStrides(const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides);

    SizesAndStrides(const SizesAndStrides& other);
    SizesAndStrides(SizesAndStrides&& other) noexcept;
    SizesAndStrides& operator=(const SizesAndStrides& other);
    SizesAndStrides& operator=(SizesAndStrides&& other) noexcept;

    friend void swap(SizesAndStrides& a, SizesAndStrides& b) noexcept {
        using std::swap;
        const bool a_inline = a.is_inline();
        const bool b_inline = b.is_inline();
        if (a_inline && b_inline) {
            for (size_t i = 0; i < kInlineSize * 2; ++i) {
                swap(a.inline_storage_[i], b.inline_storage_[i]);
            }
        } else if (!a_inline && !b_inline) {
            swap(a.out_of_line_, b.out_of_line_);
        } else if (a_inline) {
            int64_t* b_ptr = b.out_of_line_;
            for (size_t i = 0; i < kInlineSize * 2; ++i) {
                b.inline_storage_[i] = a.inline_storage_[i];
            }
            a.out_of_line_ = b_ptr;
        } else {
            int64_t* a_ptr = a.out_of_line_;
            for (size_t i = 0; i < kInlineSize * 2; ++i) {
                a.inline_storage_[i] = b.inline_storage_[i];
            }
            b.out_of_line_ = a_ptr;
        }
        swap(a.size_, b.size_);
        swap(a.numel_cache_, b.numel_cache_);
    }

    // Non-owning views over the size and stride storage.
    IntArrayRef sizes() const { return IntArrayRef(sizes_data(), size_); }
    IntArrayRef strides() const { return IntArrayRef(strides_data(), size_); }

    // Get size at specific dimension
    int64_t size(size_t dim) const { return sizes_data()[dim]; }

    // Get stride at specific dimension
    int64_t stride(size_t dim) const { return strides_data()[dim]; }

    // Get number of dimensions
    size_t dim() const { return size_; }

    // Check if empty (no dimensions)
    bool empty() const { return size_ == 0; }

    // Resize (updates sizes and recomputes contiguous strides)
    void resize(const std::vector<int64_t>& new_sizes);

    // Set sizes and strides
    void set_sizes_and_strides(const std::vector<int64_t>& new_sizes, const std::vector<int64_t>& new_strides);

    // Set size at specific dimension
    void set_size(size_t dim, int64_t new_size);

    // Set stride at specific dimension
    void set_stride(size_t dim, int64_t new_stride);

    // Compute total number of elements
    int64_t numel() const;

    // Check if storage is contiguous
    bool is_contiguous() const;

    // Compute strides for contiguous storage
    static std::vector<int64_t> compute_contiguous_strides(const std::vector<int64_t>& sizes);

    // `newshape` would have over (oldshape, oldstride), or std::nullopt when
    // the view is not compatible (a dimension spans two contiguous
    // subspaces).  Unlike a plain contiguity test this accepts non-contiguous
    // inputs whose layout still admits the view (e.g. same-shape views).
    static std::optional<std::vector<int64_t>> compute_view_strides(
        const std::vector<int64_t>& oldshape,
        const std::vector<int64_t>& oldstride,
        const std::vector<int64_t>& newshape);

    // mismatch, ambiguous 0-element inference).
    static std::vector<int64_t> infer_size(const std::vector<int64_t>& shape, int64_t numel);

    // strides tile exactly one dense, non-overlapping block of memory
    // (permutations of contiguous layouts, e.g. transposed tensors).  clone()
    static bool is_non_overlapping_and_dense(const std::vector<int64_t>& sizes,
                                             const std::vector<int64_t>& strides);

    // Convert to string representation
    std::string toString() const;

    // Equality operator
    bool operator==(const SizesAndStrides& other) const {
        if (size_ != other.size_) return false;
        for (size_t i = 0; i < size_; ++i) {
            if (sizes_data()[i] != other.sizes_data()[i]) return false;
            if (strides_data()[i] != other.strides_data()[i]) return false;
        }
        return true;
    }

    bool operator!=(const SizesAndStrides& other) const {
        return !(*this == other);
    }

private:
    bool is_inline() const noexcept { return size_ <= kInlineSize; }
    bool is_heap() const noexcept { return size_ > kInlineSize; }
    const int64_t* sizes_data() const noexcept {
        return is_inline() ? &inline_storage_[0] : out_of_line_;
    }
    int64_t* sizes_data() noexcept {
        return is_inline() ? &inline_storage_[0] : out_of_line_;
    }
    const int64_t* strides_data() const noexcept {
        return is_inline() ? &inline_storage_[kInlineSize] : (out_of_line_ + size_);
    }
    int64_t* strides_data() noexcept {
        return is_inline() ? &inline_storage_[kInlineSize] : (out_of_line_ + size_);
    }

    // Grows/shrinks storage to hold exactly `new_size` dims. Contents are not
    // preserved across a heap/inline transition; callers initialize after.
    void set_extent(size_t new_size);

    size_t size_ = 0;
    // Inline storage for ranks <= kInlineSize (sizes in [0..kInlineSize),
    // strides in [kInlineSize..2*kInlineSize)), or a single heap block of
    // 2*size_ elements (sizes followed by strides) for higher ranks.
    union {
        int64_t* out_of_line_;
        int64_t inline_storage_[kInlineSize * 2];
    };
    // Product of the sizes, computed on first use and reused until a size
    // changes. -1 means "not computed yet" (a real numel is never negative).
    mutable int64_t numel_cache_ = -1;
};

static_assert(sizeof(SizesAndStrides) == 96,
              "SizesAndStrides layout must pack inline and out-of-line storage");

} // namespace tensorplay
