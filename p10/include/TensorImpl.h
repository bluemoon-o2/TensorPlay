#pragma once

#include <array>
#include <atomic>
#include <vector>
#include <memory>
#include <string>
#include <sstream>
#include <stdexcept>
#include <random>
#include <cstring>
#include <utility>
#include "Macros.h"
#include "DType.h"
#include "Device.h"
#include "PrivateUse1Hooks.h"
#include "DispatchKey.h"
#include "Dispatcher.h"
#include "InferenceMode.h"
#include "IntrusivePtr.h"
#include "PyObjectHooks.h"
#include "MemoryFormat.h"
#include "VariableVersion.h"
#include "Storage.h"
#include "SizesAndStrides.h"
#include "SymIntArrayRef.h"
#include "SymbolicShapeMeta.h"
#include "AutogradMetaBase.h"

namespace tensorplay {

class Tensor;
class TensorImpl;
class Quantizer;

namespace detail {
template <>
struct TargetTraits<TensorImpl> {
    static constexpr bool can_have_pyobject = true;
};
} // namespace detail

class P10_API TensorImpl : public IntrusivePtrTarget {
public:
    struct SharedState {
        std::shared_ptr<void> onednn_md;
    };

    // COO/CSR/CSC/BSR/BSC sparse tensors have no dense storage of their own.
    // Component tensors are shared handles, so ordinary Tensor copies share
    // the sparse representation without duplicating indices or values.
    struct SparseState {
        int layout = 0;  // 0 = SparseCOO, 1 = SparseCSR, 2 = SparseCSC,
                         // 3 = SparseBSR, 4 = SparseBSC
        intrusive_ptr<TensorImpl> indices;
        intrusive_ptr<TensorImpl> values;
        intrusive_ptr<TensorImpl> crow;
        intrusive_ptr<TensorImpl> col;
        std::array<int64_t, 2> blocksize = {0, 0};
        std::vector<int64_t> sparse_sizes;
        bool coalesced = false;
    };

    // Nested (jagged) tensors keep one flat buffer plus per-constituent
    // metadata.  `nested_sizes` is a [B, R] Int64 tensor whose row i is the
    // shape of constituent i, `nested_strides` its row-major strides, and
    // `storage_offsets` a [B] Int64 tensor of element offsets into the
    // buffer.  A nested tensor reports dim() == R + 1 and numel() equal to
    // the sum of the row volumes; a single dense size does not exist.
    struct NestedState {
        intrusive_ptr<TensorImpl> nested_sizes;
        intrusive_ptr<TensorImpl> nested_strides;
        intrusive_ptr<TensorImpl> storage_offsets;
        // Descriptor tag of the entry representation: 5 = strided (packed
        // rows), 6 = jagged (rows split out of one values buffer).
        int64_t layout = 5;
    };

    // Cold optional metadata allocated lazily behind a single unique_ptr so
    // ordinary dense tensors pay only one null pointer word.
    struct ExtraMeta {
        std::shared_ptr<SharedState> shared_state;
        std::shared_ptr<SparseState> sparse_state;
        std::shared_ptr<NestedState> nested_state;
        intrusive_ptr<TensorImpl> transform_value;
        int64_t transform_batch_dim = -1;
        int64_t transform_level = -1;
        std::shared_ptr<Quantizer> quantizer;
    };

private:
    // Atomic wrapper slot for O(1) Python wrap identity and bidirectional
    // wrapper preservation with IntrusivePtrTarget::kHasPyObj. Cleared on
    // wrapper deallocation; never copied or moved across impls.
    struct PyObjSlot {
        mutable std::atomic<void*> ptr{nullptr};
        PyObjSlot() noexcept = default;
        PyObjSlot(const PyObjSlot&) noexcept : ptr(nullptr) {}
        PyObjSlot(PyObjSlot&&) noexcept : ptr(nullptr) {}
        PyObjSlot& operator=(const PyObjSlot&) noexcept { return *this; }
        PyObjSlot& operator=(PyObjSlot&&) noexcept { return *this; }

        void* load(std::memory_order order = std::memory_order_acquire) const noexcept {
            return ptr.load(order);
        }
        void store(void* obj, std::memory_order order = std::memory_order_release) const noexcept {
            ptr.store(obj, order);
        }
        bool compare_exchange_strong(void*& expected, void* desired) const noexcept {
            return ptr.compare_exchange_strong(
                expected, desired, std::memory_order_acq_rel, std::memory_order_acquire);
        }
        void clear_if(void* obj) const noexcept {
            void* expected = obj;
            ptr.compare_exchange_strong(
                expected, nullptr, std::memory_order_acq_rel, std::memory_order_relaxed);
        }
    };

    // Rebinding from a const data-pointer access (the copy-on-write detach)
    // is why the handle is mutable.
    mutable Storage storage_;

    // Autograd extension point. Uniquely owned by this TensorImpl and never
    // copied by TensorImpl copy operations.
    std::unique_ptr<AutogradMetaBase> autograd_meta_;

    // Optional cold metadata (sparse, nested, batched, quantized, oneDNN).
    std::unique_ptr<ExtraMeta> extra_meta_;

    tensorplay::VariableVersion version_counter_{!InferenceMode::is_enabled()};
    PyObjSlot pyobj_slot_;

    SizesAndStrides sizes_and_strides_;
    size_t storage_offset_ = 0;
    Device device_;

    // Dispatch-key set is derived from device/layout/batching mode.  It is
    // stable for the life of those properties, so compute it once on the first
    // lookup and reuse it until a setter below invalidates it.
    mutable DispatchKeySet key_set_cache_{};

    DType dtype_ = DType::Float32;
    // Layout tag: Contiguous, ChannelsLast (NHWC) or ChannelsLast3d (NDHWC).
    // Never Preserve on a live tensor.
    MemoryFormat memory_format_ = MemoryFormat::Contiguous;
    bool inference_tensor_ : 1;
    bool is_contiguous_ : 1;
    // View identity for operations that alias the input storage, so detach_()
    // can reject views created by shallow_copy_and_detach.
    bool is_view_ : 1;
    // Lazy O(1) conjugate view bit (DispatchKey::Conjugate): when set on a
    // complex tensor, the logical values are the complex conjugate of the
    // underlying storage without copying or launching a kernel.
    mutable bool conjugated_ : 1;
    // True when the tensor was auto-wrapped from a C++/Python number
    // ('t + 2' wraps 2).  Wrapped numbers participate in the result type
    // computation only when no plain tensor operand is present, so integer
    // literals combine with floating tensors instead of demoting them.
    bool is_wrapped_number_ : 1;
    mutable bool key_set_cache_valid_ : 1;
    bool has_symbolic_sizes_strides_ : 1;

    void invalidate_key_set() const noexcept { key_set_cache_valid_ = false; }

    ExtraMeta& ensure_extra_meta() {
        if (!extra_meta_) {
            extra_meta_ = std::make_unique<ExtraMeta>();
        }
        return *extra_meta_;
    }

protected:
    // Frees the byte buffer and cold metadata when only weak references
    // remain, so device memory is not pinned by an observer.
    void release_resources() override;

    void incref_pyobject() const noexcept override {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (void* obj = pyobj_slot_.load(std::memory_order_acquire)) {
            if (auto fn = get_pyobject_hooks().incref) {
                fn(obj);
            }
        }
    }

    void decref_pyobject() const noexcept override {
        if (void* obj = pyobj_slot_.load(std::memory_order_acquire)) {
            if (auto fn = get_pyobject_hooks().decref) {
                fn(obj);
            }
        }
    }

    bool try_incref_pyobject() const noexcept override {
        if (auto fn = get_pyobject_hooks().try_incref) {
            return fn(&pyobj_slot_.ptr);
        }
        return false;
    }

public:
    static constexpr int kSparseCOOLayout = 0;
    static constexpr int kSparseCSRLayout = 1;
    static constexpr int kSparseCSCLayout = 2;
    static constexpr int kSparseBSRLayout = 3;
    static constexpr int kSparseBSCLayout = 4;
    TensorImpl();
    TensorImpl(const std::vector<int64_t>& sizes, DType dtype, const Device& device = Device());
    // Sparse COO tensors need logical sizes and dtype/device metadata without
    // allocating a dense backing store for the full logical shape.
    TensorImpl(const std::vector<int64_t>& sizes, DType dtype,
               const Device& device, bool allocate_storage);
    TensorImpl(const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides, DType dtype, const Device& device = Device());
    TensorImpl(Storage storage, const std::vector<int64_t>& sizes, DType dtype, size_t storage_offset = 0);
    TensorImpl(Storage storage, const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides, DType dtype, size_t storage_offset = 0);
    TensorImpl(intrusive_ptr<TensorImpl> transform_value,
               const std::vector<int64_t>& sizes,
               const std::vector<int64_t>& strides);
    
    // Copy/Move
    TensorImpl(const TensorImpl& other);
    TensorImpl(TensorImpl&& other) noexcept;
    TensorImpl& operator=(const TensorImpl& other);
    TensorImpl& operator=(TensorImpl&& other) noexcept;
    
    ~TensorImpl();

    // Storage
    const Storage& storage() const { return storage_; }
    size_t storage_offset() const { return storage_offset_; }
    void set_storage(Storage storage) { storage_ = std::move(storage); }
    void clear_storage() { storage_ = Storage(); }
    void set_storage_offset(size_t offset) { storage_offset_ = offset; }
    bool has_storage() const { return storage_.defined(); }
    
    // Metadata
    const SizesAndStrides& sizes_and_strides() const { return sizes_and_strides_; }
    IntArrayRef sizes() const { return sizes_and_strides_.sizes(); }
    IntArrayRef strides() const { return sizes_and_strides_.strides(); }
    int64_t size(size_t dim) const { return sizes_and_strides_.size(dim); }
    int64_t stride(size_t dim) const { return sizes_and_strides_.stride(dim); }
    size_t dim() const { return sizes_and_strides_.dim(); }
    int64_t numel() const { return sizes_and_strides_.numel(); }
    DType dtype() const { return dtype_; }
    Device device() const { return device_; }

    // Native symbolic shape metadata.  Concrete dense tensors keep the single
    // bit false and return zero-copy SymIntArrayRef views over sizes_and_strides_.
    bool has_symbolic_sizes_strides() const noexcept { return has_symbolic_sizes_strides_; }
    SymIntArrayRef sym_sizes() const;
    SymIntArrayRef sym_strides() const;
    SymInt sym_size(int64_t dim) const;
    SymInt sym_stride(int64_t dim) const;
    SymInt sym_numel() const;
    SymInt sym_storage_offset() const;
    SymBool sym_is_contiguous(MemoryFormat format = MemoryFormat::Contiguous) const;
    void set_sym_sizes_contiguous(SymIntArrayRef new_sizes);
    void set_sym_sizes_and_strides(SymIntArrayRef new_sizes,
                                   SymIntArrayRef new_strides,
                                   SymInt storage_offset = SymInt(0));
    void set_sym_storage_offset(SymInt offset);
    void clear_symbolic_sizes_strides();

    // The dispatch key set describing this tensor and its backend. Sparse
    // layouts route to the Sparse backend key, and nested layouts route to
    // the NestedTensor backend key, ahead of the device's dense backend.
    // Nested tensors retain the device's dense autograd key so autograd
    // registrations on AutogradCPU / AutogradCUDA remain reachable.
    DispatchKeySet key_set() const {
        if (TP_LIKELY(key_set_cache_valid_)) return key_set_cache_;
        const bool has_sparse = extra_meta_ && extra_meta_->sparse_state != nullptr;
        const bool has_nested = extra_meta_ && extra_meta_->nested_state != nullptr;
        const DispatchKey dense_backend = computeDispatchKey(device_);
        const DispatchKey backend = has_sparse
            ? (device_.is_cuda() ? DispatchKey::SparseCUDA
               : device_.is_cpu() ? DispatchKey::SparseCPU
                   : DispatchKey::Sparse)
            : (has_nested
                ? (device_.is_cuda() ? DispatchKey::NestedTensorCUDA
                   : device_.is_cpu() ? DispatchKey::NestedTensorCPU
                       : dense_backend)
                : dense_backend);
        DispatchKeySet ks;
        ks.add(backend);
        if (conjugated_) ks.add(DispatchKey::Conjugate);
        if (storage_.is_negated()) ks.add(DispatchKey::Negative);
        if (is_batched()) {
            ks.add(toVmapKey(backend));
        } else if (!inference_tensor_) {
            ks.add(toAutogradKey(has_nested && !has_sparse ? dense_backend : backend));
        }
        key_set_cache_ = ks;
        key_set_cache_valid_ = true;
        return key_set_cache_;
    }

    bool is_conj() const noexcept { return conjugated_; }
    void set_conj(bool value) noexcept {
        if (conjugated_ != value) {
            conjugated_ = value;
            invalidate_key_set();
        }
    }

    void* pyobj_slot() const noexcept { return pyobj_slot_.load(std::memory_order_acquire); }
    void set_pyobj_slot(void* obj) const noexcept { pyobj_slot_.store(obj, std::memory_order_release); }
    void set_pyobj_slot_relaxed(void* obj) const noexcept {
        pyobj_slot_.store(obj, std::memory_order_relaxed);
    }
    bool cas_pyobj_slot(void*& expected, void* desired) const noexcept {
        return pyobj_slot_.compare_exchange_strong(expected, desired);
    }
    void clear_pyobj_slot_if(void* obj) const noexcept {
        pyobj_slot_.clear_if(obj);
    }

    bool is_inference() const noexcept { return inference_tensor_; }

    bool is_nested() const noexcept {
        return extra_meta_ && extra_meta_->nested_state != nullptr;
    }
    const std::shared_ptr<NestedState>& nested_state() const {
        static const std::shared_ptr<NestedState> empty;
        return extra_meta_ ? extra_meta_->nested_state : empty;
    }
    // Descriptor tag of a nested tensor's entry representation; dense tensors
    // report the strided tag.
    int64_t nested_layout() const noexcept {
        return (extra_meta_ && extra_meta_->nested_state)
            ? extra_meta_->nested_state->layout
            : 5;
    }
    void set_nested_state(std::shared_ptr<NestedState> state) {
        if (!state) {
            if (extra_meta_) extra_meta_->nested_state.reset();
            invalidate_key_set();
            return;
        }
        ensure_extra_meta().nested_state = std::move(state);
        invalidate_key_set();
    }
    // Mounts per-constituent metadata (all three tables Int64 on the buffer
    // device) onto a flat buffer impl.  `layout` records the entry
    // representation (5 = strided, 6 = jagged).
    void set_nested_state(intrusive_ptr<TensorImpl> sizes,
                          intrusive_ptr<TensorImpl> strides,
                          intrusive_ptr<TensorImpl> offsets,
                          int64_t layout = 5) {
        auto state = std::make_shared<NestedState>();
        state->nested_sizes = std::move(sizes);
        state->nested_strides = std::move(strides);
        state->storage_offsets = std::move(offsets);
        state->layout = layout;
        ensure_extra_meta().nested_state = std::move(state);
        invalidate_key_set();
    }

    bool is_batched() const noexcept {
        return extra_meta_ && extra_meta_->transform_value != nullptr;
    }
    int64_t batch_dim() const noexcept {
        return extra_meta_ ? extra_meta_->transform_batch_dim : -1;
    }
    int64_t batch_level() const noexcept {
        return extra_meta_ ? extra_meta_->transform_level : -1;
    }
    int64_t batch_size() const {
        return is_batched()
            ? extra_meta_->transform_value->size(static_cast<size_t>(extra_meta_->transform_batch_dim))
            : 0;
    }
    intrusive_ptr<TensorImpl> transform_value_impl() const {
        return extra_meta_ ? extra_meta_->transform_value : nullptr;
    }
    void set_transform_value(intrusive_ptr<TensorImpl> value,
                             int64_t batch_dim,
                             int64_t level) {
        auto& extra = ensure_extra_meta();
        extra.transform_value = std::move(value);
        extra.transform_batch_dim = batch_dim;
        extra.transform_level = level;
        invalidate_key_set();
    }
    void clear_transform_value() {
        if (extra_meta_) {
            extra_meta_->transform_value.reset();
            extra_meta_->transform_batch_dim = -1;
            extra_meta_->transform_level = -1;
        }
        invalidate_key_set();
    }
    
    size_t itemsize() const { return elementSize(dtype_); }
    bool is_contiguous() const { return is_contiguous_; }

    MemoryFormat memory_format() const {
        return memory_format_ == MemoryFormat::Preserve ? MemoryFormat::Contiguous
                                                        : memory_format_;
    }
    void set_memory_format(MemoryFormat format) {
        if (format == MemoryFormat::Preserve) format = MemoryFormat::Contiguous;
        memory_format_ = format;
        is_contiguous_ = is_contiguous_in(format);
    }
    bool is_channels_last() const { return memory_format_ == MemoryFormat::ChannelsLast; }
    bool is_channels_last_2d() const { return memory_format_ == MemoryFormat::ChannelsLast; }
    bool is_channels_last_3d() const { return memory_format_ == MemoryFormat::ChannelsLast3d; }

    // View identity: true when this tensor was created by a view op at the
    bool is_view() const { return is_view_; }
    void set_is_view(bool v) { is_view_ = v; }

    // True when this tensor was auto-wrapped from a C++ or Python number.
    bool is_wrapped_number() const { return is_wrapped_number_; }

    // Marks a tensor as a wrapped number; only meaningful for 0-dim tensors.
    void set_wrapped_number(bool value) {
        TP_CHECK(dim() == 0, "wrapped numbers must be 0-dim tensors");
        is_wrapped_number_ = value;
    }

    // Stride-set equality against `format`'s canonical layout; singleton
    // dimensions are not special-cased here.
    bool is_contiguous_in(MemoryFormat format) const {
        switch (format) {
            case MemoryFormat::ChannelsLast:
            case MemoryFormat::ChannelsLast3d: {
                const IntArrayRef sz = sizes_and_strides_.sizes();
                const IntArrayRef st = sizes_and_strides_.strides();
                const int64_t ndim = static_cast<int64_t>(sz.size());
                // Build each canonical stride as it is needed and compare in
                // place; no size or stride vector is materialized.
                if (ndim < 3) {
                    int64_t expected = 1;
                    for (int64_t i = ndim - 1; i >= 0; --i) {
                        if (st[static_cast<size_t>(i)] != expected) return false;
                        expected *= sz[static_cast<size_t>(i)];
                    }
                    return true;
                }
                if (st[1] != 1) return false;
                int64_t expected = sz[1];
                if (st[static_cast<size_t>(ndim - 1)] != expected) return false;
                for (int64_t i = ndim - 2; i >= 2; --i) {
                    expected *= sz[static_cast<size_t>(i + 1)];
                    if (st[static_cast<size_t>(i)] != expected) return false;
                }
                // Outermost stride is the volume of the trailing block.
                expected *= sz[2];
                return st[0] == expected;
            }
            case MemoryFormat::Preserve:
            default:
                return is_contiguous_;
        }
    }

    const SparseState* sparse_state_ptr() const noexcept {
        return extra_meta_ ? extra_meta_->sparse_state.get() : nullptr;
    }
    bool is_sparse() const noexcept { return sparse_state_ptr() != nullptr; }
    int sparse_layout() const noexcept {
        const auto* st = sparse_state_ptr();
        return st ? st->layout : kSparseCOOLayout;
    }
    // Any of the compressed layouts (CSR/CSC/BSR/BSC).
    bool is_sparse_compressed() const noexcept {
        const auto* st = sparse_state_ptr();
        return st && st->layout != kSparseCOOLayout;
    }
    // Row-compressed (CSR/BSR): the compressed axis enumerates rows.
    bool is_sparse_row_compressed() const noexcept {
        const auto* st = sparse_state_ptr();
        return st && (st->layout == kSparseCSRLayout ||
                      st->layout == kSparseBSRLayout);
    }
    bool is_sparse_csr() const noexcept {
        const auto* st = sparse_state_ptr();
        return st && st->layout == kSparseCSRLayout;
    }
    bool is_sparse_csc() const noexcept {
        const auto* st = sparse_state_ptr();
        return st && st->layout == kSparseCSCLayout;
    }
    bool is_sparse_bsr() const noexcept {
        const auto* st = sparse_state_ptr();
        return st && st->layout == kSparseBSRLayout;
    }
    bool is_sparse_bsc() const noexcept {
        const auto* st = sparse_state_ptr();
        return st && st->layout == kSparseBSCLayout;
    }
    // Block sizes for BSR/BSC; {0, 0} for the other layouts.
    std::array<int64_t, 2> sparse_blocksize() const noexcept {
        const auto* st = sparse_state_ptr();
        return st ? st->blocksize : std::array<int64_t, 2>{0, 0};
    }
    bool is_coalesced() const noexcept {
        const auto* st = sparse_state_ptr();
        return st && st->coalesced;
    }
    intrusive_ptr<TensorImpl> sparse_indices_impl() const {
        const auto* st = sparse_state_ptr();
        return (st && st->layout == kSparseCOOLayout) ? st->indices : nullptr;
    }
    intrusive_ptr<TensorImpl> sparse_values_impl() const {
        const auto* st = sparse_state_ptr();
        return st ? st->values : nullptr;
    }
    // Compressed-axis pointers (crow for CSR/BSR, ccol for CSC/BSC).
    intrusive_ptr<TensorImpl> sparse_crow_impl() const {
        const auto* st = sparse_state_ptr();
        return (st && st->layout != kSparseCOOLayout) ? st->crow : nullptr;
    }
    // Plain-axis coordinates (col for CSR/BSR, row for CSC/BSC).
    intrusive_ptr<TensorImpl> sparse_col_impl() const {
        const auto* st = sparse_state_ptr();
        return (st && st->layout != kSparseCOOLayout) ? st->col : nullptr;
    }
    const std::vector<int64_t>& sparse_sizes() const {
        static const std::vector<int64_t> empty;
        const auto* st = sparse_state_ptr();
        return st ? st->sparse_sizes : empty;
    }
    void set_sparse_state(intrusive_ptr<TensorImpl> indices,
                          intrusive_ptr<TensorImpl> values,
                          std::vector<int64_t> sparse_sizes,
                          bool coalesced) {
        auto st = std::make_shared<SparseState>();
        st->layout = kSparseCOOLayout;
        st->indices = std::move(indices);
        st->values = std::move(values);
        st->sparse_sizes = std::move(sparse_sizes);
        st->coalesced = coalesced;
        ensure_extra_meta().sparse_state = std::move(st);
        is_contiguous_ = false;
        storage_offset_ = 0;
        clear_storage();
        invalidate_key_set();
    }

    // CSR layout constructor (2D only): `crow` has rows+1 entries, `col` and
    // `values` have one entry per stored element.
    void set_sparse_csr_state(intrusive_ptr<TensorImpl> crow,
                              intrusive_ptr<TensorImpl> col,
                              intrusive_ptr<TensorImpl> values,
                              std::vector<int64_t> dense_sizes) {
        set_sparse_compressed_state(std::move(crow), std::move(col),
                                    std::move(values), std::move(dense_sizes),
                                    kSparseCSRLayout, {0, 0});
    }

    // Generic compressed-layout constructor (CSR/CSC/BSR/BSC).  `crow`
    // receives the compressed-axis pointers, `col` the plain-axis
    // coordinates; `blocksize` is meaningful for the blocked layouts.
    void set_sparse_compressed_state(intrusive_ptr<TensorImpl> crow,
                                     intrusive_ptr<TensorImpl> col,
                                     intrusive_ptr<TensorImpl> values,
                                     std::vector<int64_t> dense_sizes,
                                     int layout,
                                     std::array<int64_t, 2> blocksize) {
        TP_CHECK(crow != nullptr && col != nullptr && values != nullptr,
                 "set_sparse_compressed_state: crow/col/values must be defined");
        TP_CHECK(layout == kSparseCSRLayout || layout == kSparseCSCLayout ||
                     layout == kSparseBSRLayout || layout == kSparseBSCLayout,
                 "set_sparse_compressed_state: invalid compressed layout");
        auto st = std::make_shared<SparseState>();
        st->layout = layout;
        st->crow = std::move(crow);
        st->col = std::move(col);
        st->values = std::move(values);
        st->blocksize =
            (layout == kSparseBSRLayout || layout == kSparseBSCLayout)
                ? blocksize : std::array<int64_t, 2>{0, 0};
        st->sparse_sizes = std::move(dense_sizes);
        st->coalesced = true;  // compressed layouts are canonical
        ensure_extra_meta().sparse_state = std::move(st);
        is_contiguous_ = false;
        storage_offset_ = 0;
        clear_storage();
        invalidate_key_set();
    }

    // the counter with their base via share_version_counter().
    uint32_t version() const {
        if (!version_counter_.is_enabled()) {
            throw std::runtime_error("Inference tensors do not track version counter.");
        }
        return version_counter_.current_version();
    }
    void bump_version() {
        if (inference_tensor_ && !InferenceMode::is_enabled()) {
            throw std::runtime_error(
                "In-place update to an inference tensor outside inference mode is not allowed.");
        }
        version_counter_.bump();
    }
    // Zero the counter (used when a fresh tensor is materialized by an
    // internal copy such as clone(), so the result starts unmutated).
    void reset_version() { version_counter_.reset(); }
    // Force the counter to a value (memory-recycling escape hatch; restores a
    // previously observed version so saved-tensor checks keep passing).
    void set_version(int64_t version) {
        if (version < 0) {
            throw std::runtime_error("version cannot be negative");
        }
        version_counter_.set_version(static_cast<uint32_t>(version));
    }
    void set_version_counter(const VariableVersion& vc) {
        if (inference_tensor_ && vc.is_enabled()) {
            throw std::runtime_error("Cannot set a version counter on an inference tensor.");
        }
        version_counter_ = vc;
    }
    const VariableVersion& version_counter() const { return version_counter_; }
    // Make this tensor's version counter alias `other`'s (view semantics).
    void share_version_counter(const TensorImpl& other) {
        inference_tensor_ = other.inference_tensor_;
        version_counter_ = other.inference_tensor_
            ? VariableVersion(false)
            : other.version_counter_;
        invalidate_key_set();
    }
    
    // Copy metadata (storage, sizes, strides, dtype, device) from another TensorImpl
    // preserving autograd_meta
    void copy_metadata_from(const TensorImpl& other);
    
    // Access to raw data pointer (typed)
    template<typename T>
    T* data() const {
        if (!has_storage()) return nullptr;
        cow_materialize_if_needed();
        void* base_ptr = storage_.data();
        record_data_access(base_ptr);
        return static_cast<T*>(base_ptr) + storage_offset_;
    }
    
    void* data() const {
        if (!has_storage()) return nullptr;
        cow_materialize_if_needed();
        void* base_ptr = storage_.data();
        record_data_access(base_ptr);
        size_t elem_size = elementSize(dtype_);
        return static_cast<char*>(base_ptr) + storage_offset_ * elem_size;
    }

    // Raw underlying buffer pointer without materializing deferred conjugate
    // views, preserving storage-sharing semantics.
    void* raw_data_ptr() const {
        if (!has_storage()) return nullptr;
        void* base_ptr = storage_.data();
        if (!base_ptr) return nullptr;
        return static_cast<char*>(base_ptr) + storage_offset_ * elementSize(dtype_);
    }

private:
    // Tell the allocator that the bytes are about to be used by the stream
    // work is currently submitted to, so it can defer reuse of a freed block
    // until that stream has drained.
    void record_data_access(void* base_ptr) const {
#ifdef USE_CUDA
        if (device_.is_cuda()) cuda::recordStream(base_ptr, device_);
#endif
        if (device_.is_privateuse1() && is_privateuse1_hooks_registered()) {
            get_privateuse1_hooks().record_stream(device_.index(), base_ptr);
        }
    }

public:

    // Deferred state carried by the bytes.  Both forms are resolved on the
    // first access through a data pointer: a block another storage still
    // observes becomes private, and a pending sign is applied to those private
    // bytes.  Handing out the bytes therefore costs no kernel; a tensor that is
    // never reached never pays.
    void cow_materialize_if_needed() const {
        if (storage_.defined() && (storage_.is_shared() || storage_.is_negated() || conjugated_)) {
            cow_materialize();
        }
    }
    void cow_materialize() const;

    void set_onednn_md(std::shared_ptr<void> md) {
        if (!md) {
            if (extra_meta_ && extra_meta_->shared_state) {
                extra_meta_->shared_state->onednn_md.reset();
            }
            return;
        }
        auto& extra = ensure_extra_meta();
        if (!extra.shared_state) extra.shared_state = std::make_shared<SharedState>();
        extra.shared_state->onednn_md = std::move(md);
    }
    std::shared_ptr<void> get_onednn_md() const {
        return (extra_meta_ && extra_meta_->shared_state)
            ? extra_meta_->shared_state->onednn_md
            : nullptr;
    }
    bool has_onednn_md() const noexcept {
        return extra_meta_ && extra_meta_->shared_state &&
               extra_meta_->shared_state->onednn_md != nullptr;
    }

    void set_autograd_meta(std::unique_ptr<AutogradMetaBase> meta) {
        autograd_meta_ = std::move(meta);
    }
    AutogradMetaBase* autograd_meta() const noexcept { return autograd_meta_.get(); }
    bool has_autograd_meta() const noexcept { return autograd_meta_ != nullptr; }
    void set_requires_grad(bool requires_grad);

    // Quantizer metadata: present exactly on quantized tensors.  The
    // quantizer is shared between views/copies and is immutable.
    void set_quantizer(std::shared_ptr<Quantizer> q) {
        if (!q) {
            if (extra_meta_) extra_meta_->quantizer.reset();
            return;
        }
        ensure_extra_meta().quantizer = std::move(q);
    }
    std::shared_ptr<Quantizer> quantizer() const {
        return extra_meta_ ? extra_meta_->quantizer : nullptr;
    }
    bool has_quantizer() const noexcept {
        return extra_meta_ && extra_meta_->quantizer != nullptr;
    }

    // resize_ support: adopt new logical sizes with fresh contiguous strides.
    // Storage growth is the caller's job (kernels grow it first so the old
    // contents stay readable in place).
    void set_sizes_contiguous(const std::vector<int64_t>& new_sizes) {
        if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
            clear_symbolic_sizes_strides();
        }
        sizes_and_strides_.resize(new_sizes);
        is_contiguous_ = true;
        memory_format_ = MemoryFormat::Contiguous;
    }

    // Adopt explicit sizes/strides (used by contiguous(memory_format) and
    // other layout-materializing paths); layout flags are recomputed.
    void set_sizes_and_strides(const std::vector<int64_t>& new_sizes,
                               const std::vector<int64_t>& new_strides) {
        if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
            clear_symbolic_sizes_strides();
        }
        sizes_and_strides_.set_sizes_and_strides(new_sizes, new_strides);
        // Whether the elements sit consecutively is decided by walking the
        // strides in from the last dimension: a dimension of one element
        // occupies no distance, so the stride written there says nothing
        // about the layout.  Comparing against the canonical strides instead
        // would call a densely packed tensor with a permutation of its
        // one-element dimensions non-contiguous.
        is_contiguous_ = sizes_and_strides_.is_contiguous();
        if (is_contiguous_) {
            memory_format_ = MemoryFormat::Contiguous;
        } else if (new_strides == get_channels_last_strides(new_sizes)) {
            memory_format_ = new_sizes.size() == 5 ? MemoryFormat::ChannelsLast3d
                                                   : MemoryFormat::ChannelsLast;
        }
    }
    
    // Share storage state from another TensorImpl
    void share_storage_from(const TensorImpl& other) {
        storage_ = other.storage_;
        if (other.extra_meta_ && other.extra_meta_->shared_state) {
            ensure_extra_meta().shared_state = other.extra_meta_->shared_state;
        } else if (extra_meta_) {
            extra_meta_->shared_state.reset();
        }
    }
};

static_assert(sizeof(TensorImpl) <= 216,
              "TensorImpl exceeded compact size budget");

} // namespace tensorplay
