#include "TensorImpl.h"
#include "Allocator.h"
#include "Exception.h"
#include "Storage.h"
#include "Tensor.h"
#include "tensorplay/ops/TensorRedispatchGenerated.h"
#include <mutex>
#include <shared_mutex>
#include <variant>

namespace tensorplay {

namespace {
// Guards deferred copy-on-write, pending negation, and lazy conjugate
// materialization against concurrent const data() accesses on the same tensor.
std::recursive_mutex& cow_materialize_mutex() {
    static std::recursive_mutex m;
    return m;
}

std::mutex& cow_share_mutex() {
    static std::mutex m;
    return m;
}

// Refcounted deleter context embedded inside DataPtr when a byte buffer is
// copy-on-write shared across multiple StorageImpls.  Decrementing from N>1
// returns a shared_lock so a concurrent last-reference release blocks until
// any in-flight copy finishes; decrementing from 1 returns the original
// (ctx, deleter) pair so the sole remaining owner can reclaim it zero-copy.
class COWDeleterContext {
public:
    struct LastReference {
        void* ctx;
        DeleterFnPtr deleter;
    };
    using NotLastReference = std::shared_lock<std::shared_mutex>;

    COWDeleterContext(void* orig_ctx, DeleterFnPtr orig_deleter, int64_t initial_refs)
        : orig_ctx_(orig_ctx), orig_deleter_(orig_deleter), refcount_(initial_refs) {}

    void increment_refcount() noexcept {
        refcount_.fetch_add(1, std::memory_order_relaxed);
    }

    int64_t use_count() const noexcept {
        return refcount_.load(std::memory_order_acquire);
    }

    std::variant<NotLastReference, LastReference> decrement_refcount() {
        const int64_t prev = refcount_.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1) {
            std::unique_lock<std::shared_mutex> lock(mutex_);
            LastReference res{orig_ctx_, orig_deleter_};
            orig_ctx_ = nullptr;
            orig_deleter_ = nullptr;
            lock.unlock();
            delete this;
            return res;
        }
        return std::shared_lock<std::shared_mutex>(mutex_);
    }

private:
    ~COWDeleterContext() {
        if (orig_deleter_ != nullptr) {
            orig_deleter_(orig_ctx_);
        }
    }

    std::shared_mutex mutex_;
    void* orig_ctx_;
    DeleterFnPtr orig_deleter_;
    std::atomic<int64_t> refcount_;
};

void cow_deleter(void* raw) {
    auto* ctx = static_cast<COWDeleterContext*>(raw);
    auto result = ctx->decrement_refcount();
    if (auto* last = std::get_if<COWDeleterContext::LastReference>(&result)) {
        if (last->deleter != nullptr) {
            last->deleter(last->ctx);
        }
    }
}

PyObjectHooks g_pyobject_hooks{};
} // namespace

int64_t StorageImpl::cow_use_count() const noexcept {
    if (!cow_ || data_ptr.get_deleter() != &cow_deleter) return 1;
    auto* ctx = static_cast<const COWDeleterContext*>(data_ptr.get_context());
    return ctx != nullptr ? ctx->use_count() : 1;
}

intrusive_ptr<StorageImpl> StorageImpl::share_bytes() {
    std::lock_guard<std::mutex> lock(cow_share_mutex());
    void* raw_ptr = data_ptr.get();
    const Device dev = data_ptr.device_;
    if (raw_ptr == nullptr || nbytes == 0) {
        return make_intrusive<StorageImpl>(
            DataPtr(nullptr, nullptr, nullptr, dev), nbytes, allocator,
            static_cast<bool>(resizable), false);
    }

    COWDeleterContext* cow_ctx = nullptr;
    if (!cow_) {
        auto [orig_ctx, orig_deleter] = data_ptr.release_context();
        cow_ctx = new COWDeleterContext(orig_ctx, orig_deleter, /*initial_refs=*/2);
        data_ptr.reset_context_no_delete(cow_ctx, &cow_deleter);
        cow_ = true;
    } else {
        cow_ctx = static_cast<COWDeleterContext*>(data_ptr.get_context());
        cow_ctx->increment_refcount();
    }

    return make_intrusive<StorageImpl>(
        DataPtr(raw_ptr, cow_ctx, &cow_deleter, dev),
        nbytes, allocator, static_cast<bool>(resizable), /*cow=*/true);
}

void StorageImpl::detach_bytes() const {
    if (!cow_) return;
    std::lock_guard<std::mutex> lock(cow_share_mutex());
    if (!cow_) return;
    StorageImpl* self = const_cast<StorageImpl*>(this);
    if (self->data_ptr.get_deleter() != &cow_deleter) {
        self->cow_ = false;
        return;
    }
    auto* cow_ctx = static_cast<COWDeleterContext*>(self->data_ptr.get_context());
    if (cow_ctx == nullptr) {
        self->cow_ = false;
        return;
    }
    // Externally owned (null allocator) or zero-byte buffers cannot be
    // reallocated while another owner still shares them.
    if (cow_ctx->use_count() > 1 && (self->allocator == nullptr || self->nbytes == 0)) {
        return;
    }

    auto result = cow_ctx->decrement_refcount();
    if (auto* last = std::get_if<COWDeleterContext::LastReference>(&result)) {
        // Sole remaining owner: reclaim the original deleter zero-copy.
        self->data_ptr.reset_context_no_delete(last->ctx, last->deleter);
        self->cow_ = false;
        return;
    }

    // Shared lock in `result` keeps the shared buffer alive until copy finishes.
    const Device dev = self->data_ptr.device_;
    const void* src_ptr = self->data_ptr.get();
    DataPtr priv = self->allocator->allocate(self->nbytes, dev);
    copyAllocationBytes(priv.get(), priv.device_, src_ptr, dev, self->nbytes);
    // Refcount on cow_ctx was already decremented above; drop context before
    // replacing data_ptr so cow_deleter does not run a second time.
    (void)self->data_ptr.release_context();
    self->data_ptr = std::move(priv);
    self->cow_ = false;
}

void register_pyobject_hooks(const PyObjectHooks& hooks) noexcept {
    g_pyobject_hooks = hooks;
}

const PyObjectHooks& get_pyobject_hooks() noexcept {
    return g_pyobject_hooks;
}

// Resolve the deferred state carried by this tensor's bytes: take a private
// block while another storage still observes it, then apply a pending sign to
// those private bytes.  Logical contents are identical before and after, which
// is what makes both steps safe to run on first access.
//
// Runs at most once per deferral, and a tensor that is never reached pays
// nothing: the last holder simply takes the block back instead of copying.
void TensorImpl::cow_materialize() const {
    std::lock_guard<std::recursive_mutex> lock(cow_materialize_mutex());
    if (!storage_.defined()) return;
    StorageImpl* impl = storage_.unsafeGetStorageImpl().get();
    if (impl != nullptr) {
        impl->detach_bytes();
        if (impl->take_negation()) {
            // The bytes now hold the values as stored, and this tensor's logical values
            // are their negation; fold the sign into the entire detached storage so
            // sibling views sharing this storage also observe the negated values.
            invalidate_key_set();
            const size_t nbytes = storage_.nbytes();
            const size_t elem_size = elementSize(dtype_);
            const int64_t count = elem_size > 0 ? static_cast<int64_t>(nbytes / elem_size) : 0;
            if (count > 0 && !device_.is_meta()) {
                Tensor flat(make_intrusive<TensorImpl>(
                    storage_, std::vector<int64_t>{count}, dtype_, 0));
                impl::ExcludeDispatchKeyGuard below(
                    DispatchKeySet::autograd_keys() |
                    DispatchKeySet::autocast_keys() |
                    DispatchKeySet::vmap_keys());
                detail::redispatch_neg_out_function(flat, flat);
            }
        }
    }
    if (conjugated_) {
        conjugated_ = false;
        invalidate_key_set();
        if (!isComplexType(dtype_) || device_.is_meta()) return;
        const size_t nbytes = storage_.nbytes();
        const void* src_data = storage_.data();
        if (nbytes == 0 || src_data == nullptr) return;
        const size_t elem_size = elementSize(dtype_);
        const int64_t count = static_cast<int64_t>(nbytes / elem_size);
        if (count == 0) return;

        // Materialize into a private storage so the original source tensor
        // keeps its unconjugated bytes intact, preserving arbitrary strides
        // and storage_offset on this view.
        Allocator* alloc = storage_.allocator();
        if (alloc == nullptr) alloc = getAllocator(device_.type());
        Storage priv(nbytes, alloc, device_);
        copyAllocationBytes(priv.data(), priv.device(), src_data, device_, nbytes);
        storage_ = std::move(priv);

        // Conjugate every complex element in the private buffer in place.
        Tensor flat(make_intrusive<TensorImpl>(
            storage_, std::vector<int64_t>{count}, dtype_, 0));
        impl::ExcludeDispatchKeyGuard below(
            DispatchKeySet::autograd_keys() |
            DispatchKeySet::autocast_keys() |
            DispatchKeySet::vmap_keys());
        detail::redispatch_conj_physical__method(flat);
    }
}

const char* toString(MemoryFormat format) {
    switch (format) {
        case MemoryFormat::Contiguous: return "Contiguous";
        case MemoryFormat::Preserve: return "Preserve";
        case MemoryFormat::ChannelsLast: return "ChannelsLast";
        case MemoryFormat::ChannelsLast3d: return "ChannelsLast3d";
    }
    return "Unknown";
}

TensorImpl::TensorImpl()
    : storage_offset_(0),
      device_(DeviceType::CPU),
      dtype_(DType::Float32),
      memory_format_(MemoryFormat::Contiguous),
      inference_tensor_(InferenceMode::is_enabled()),
      is_contiguous_(true),
      is_view_(false),
      conjugated_(false),
      is_wrapped_number_(false),
      key_set_cache_valid_(false),
      has_symbolic_sizes_strides_(false) {
}

TensorImpl::TensorImpl(const std::vector<int64_t>& sizes, DType dtype, const Device& device)
    : TensorImpl(sizes, dtype, device, true) {}

TensorImpl::TensorImpl(const std::vector<int64_t>& sizes, DType dtype,
                       const Device& device, bool allocate_storage)
    : sizes_and_strides_(sizes),
      storage_offset_(0),
      device_(device),
      dtype_(dtype),
      memory_format_(MemoryFormat::Contiguous),
      inference_tensor_(InferenceMode::is_enabled()),
      is_contiguous_(true),
      is_view_(false),
      conjugated_(false),
      is_wrapped_number_(false),
      key_set_cache_valid_(false),
      has_symbolic_sizes_strides_(false) {
    // Every dense allocation derives its byte count from these values, so a
    // negative entry would wrap the size_t product into a bogus (huge)
    // allocation or an out-of-range memset rather than failing loudly.
    for (const int64_t s : sizes) {
        if (s < 0) {
            TP_THROW(RuntimeError,
                     "Trying to create tensor with negative dimension ", s);
        }
    }
    int64_t num_elements = sizes_and_strides_.numel();
    (void)num_elements;
    if (allocate_storage) {
        size_t total_bytes = static_cast<size_t>(
            subByteStorageSize(sizes, dtype));
        Allocator* allocator = getAllocator(device.type());
        storage_ = Storage(total_bytes, allocator, device);
        device_ = storage_.device();
    }
}

TensorImpl::TensorImpl(const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides, DType dtype, const Device& device)
    : sizes_and_strides_(sizes, strides),
      storage_offset_(0),
      device_(device),
      dtype_(dtype),
      memory_format_(MemoryFormat::Contiguous),
      inference_tensor_(InferenceMode::is_enabled()),
      is_contiguous_(false),
      is_view_(false),
      conjugated_(false),
      is_wrapped_number_(false),
      key_set_cache_valid_(false),
      has_symbolic_sizes_strides_(false) {
    is_contiguous_ = sizes_and_strides_.is_contiguous();

    for (const int64_t s : sizes) {
        if (s < 0) {
            TP_THROW(RuntimeError,
                     "Trying to create tensor with negative dimension ", s);
        }
    }
    int64_t num_elements = sizes_and_strides_.numel();
    (void)num_elements;
    size_t total_bytes = static_cast<size_t>(
        subByteStorageSize(sizes, dtype));
    Allocator* allocator = getAllocator(device.type());
    storage_ = Storage(total_bytes, allocator, device);
    device_ = storage_.device();
}

TensorImpl::TensorImpl(Storage storage, const std::vector<int64_t>& sizes, DType dtype, size_t storage_offset)
    : storage_(std::move(storage)),
      sizes_and_strides_(sizes),
      storage_offset_(storage_offset),
      device_(storage_.device()),
      dtype_(dtype),
      memory_format_(MemoryFormat::Contiguous),
      inference_tensor_(InferenceMode::is_enabled()),
      is_contiguous_(true),
      is_view_(false),
      conjugated_(false),
      is_wrapped_number_(false),
      key_set_cache_valid_(false),
      has_symbolic_sizes_strides_(false) {
    is_contiguous_ = sizes_and_strides_.is_contiguous();
}

TensorImpl::TensorImpl(Storage storage, const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides, DType dtype, size_t storage_offset)
    : storage_(std::move(storage)),
      sizes_and_strides_(sizes, strides),
      storage_offset_(storage_offset),
      device_(storage_.device()),
      dtype_(dtype),
      memory_format_(MemoryFormat::Contiguous),
      inference_tensor_(InferenceMode::is_enabled()),
      is_contiguous_(false),
      is_view_(false),
      conjugated_(false),
      is_wrapped_number_(false),
      key_set_cache_valid_(false),
      has_symbolic_sizes_strides_(false) {
    is_contiguous_ = sizes_and_strides_.is_contiguous();
}

TensorImpl::TensorImpl(intrusive_ptr<TensorImpl> transform_value,
                       const std::vector<int64_t>& sizes,
                       const std::vector<int64_t>& strides)
    : sizes_and_strides_(sizes, strides),
      storage_offset_(0),
      device_(transform_value ? transform_value->device() : Device(DeviceType::CPU)),
      dtype_(transform_value ? transform_value->dtype() : DType::Undefined),
      memory_format_(MemoryFormat::Contiguous),
      inference_tensor_(InferenceMode::is_enabled()),
      is_contiguous_(sizes_and_strides_.is_contiguous()),
      is_view_(false),
      conjugated_(false),
      is_wrapped_number_(false),
      key_set_cache_valid_(false),
      has_symbolic_sizes_strides_(false) {
    auto& extra = ensure_extra_meta();
    extra.transform_value = std::move(transform_value);
    extra.shared_state = std::make_shared<SharedState>();
}

// Copy does not carry autograd metadata or wrapper identity: copies start fresh.
TensorImpl::TensorImpl(const TensorImpl& other)
    : storage_(other.storage_),
      extra_meta_(other.extra_meta_ ? std::make_unique<ExtraMeta>(*other.extra_meta_) : nullptr),
      version_counter_(other.version_counter_),
      sizes_and_strides_(other.sizes_and_strides_),
      storage_offset_(other.storage_offset_),
      device_(other.device_),
      dtype_(other.dtype_),
      memory_format_(other.memory_format_),
      inference_tensor_(other.inference_tensor_),
      is_contiguous_(other.is_contiguous_),
      is_view_(false),
      conjugated_(other.conjugated_),
      is_wrapped_number_(false),
      key_set_cache_valid_(false),
      has_symbolic_sizes_strides_(false) {
    if (TP_UNLIKELY(other.has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(&other)) {
            detail::set_symbolic_shape_meta(
                this, std::make_shared<SymbolicShapeMeta>(*meta));
            has_symbolic_sizes_strides_ = true;
        }
    }
}

TensorImpl::TensorImpl(TensorImpl&& other) noexcept
    : storage_(std::move(other.storage_)),
      autograd_meta_(std::move(other.autograd_meta_)),
      extra_meta_(std::move(other.extra_meta_)),
      version_counter_(std::move(other.version_counter_)),
      sizes_and_strides_(std::move(other.sizes_and_strides_)),
      storage_offset_(other.storage_offset_),
      device_(std::move(other.device_)),
      key_set_cache_(other.key_set_cache_),
      dtype_(other.dtype_),
      memory_format_(other.memory_format_),
      inference_tensor_(other.inference_tensor_),
      is_contiguous_(other.is_contiguous_),
      is_view_(other.is_view_),
      conjugated_(other.conjugated_),
      is_wrapped_number_(other.is_wrapped_number_),
      key_set_cache_valid_(other.key_set_cache_valid_),
      has_symbolic_sizes_strides_(false) {
    if (TP_UNLIKELY(other.has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(&other)) {
            detail::set_symbolic_shape_meta(this, std::move(meta));
            detail::erase_symbolic_shape_meta(&other);
            other.has_symbolic_sizes_strides_ = false;
            has_symbolic_sizes_strides_ = true;
        }
    }
}

TensorImpl& TensorImpl::operator=(const TensorImpl& other) {
    if (this == &other) return *this;
    clear_symbolic_sizes_strides();
    storage_offset_ = other.storage_offset_;
    sizes_and_strides_ = other.sizes_and_strides_;
    dtype_ = other.dtype_;
    device_ = other.device_;
    version_counter_ = other.version_counter_;
    inference_tensor_ = other.inference_tensor_;
    is_contiguous_ = other.is_contiguous_;
    memory_format_ = other.memory_format_;
    // Copy assignment does not copy autograd_meta_ or pyobj_slot_, preserving
    // the copy constructor invariant.
    autograd_meta_.reset();
    is_view_ = other.is_view_;
    conjugated_ = other.conjugated_;
    is_wrapped_number_ = other.is_wrapped_number_;
    storage_ = other.storage_;
    extra_meta_ = other.extra_meta_
        ? std::make_unique<ExtraMeta>(*other.extra_meta_)
        : nullptr;
    if (TP_UNLIKELY(other.has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(&other)) {
            detail::set_symbolic_shape_meta(
                this, std::make_shared<SymbolicShapeMeta>(*meta));
            has_symbolic_sizes_strides_ = true;
        }
    }
    invalidate_key_set();
    return *this;
}

TensorImpl& TensorImpl::operator=(TensorImpl&& other) noexcept {
    if (this == &other) return *this;
    clear_symbolic_sizes_strides();
    storage_ = std::move(other.storage_);
    autograd_meta_ = std::move(other.autograd_meta_);
    extra_meta_ = std::move(other.extra_meta_);
    version_counter_ = std::move(other.version_counter_);
    sizes_and_strides_ = std::move(other.sizes_and_strides_);
    storage_offset_ = other.storage_offset_;
    device_ = std::move(other.device_);
    key_set_cache_ = other.key_set_cache_;
    dtype_ = other.dtype_;
    memory_format_ = other.memory_format_;
    inference_tensor_ = other.inference_tensor_;
    is_contiguous_ = other.is_contiguous_;
    is_view_ = other.is_view_;
    conjugated_ = other.conjugated_;
    is_wrapped_number_ = other.is_wrapped_number_;
    key_set_cache_valid_ = other.key_set_cache_valid_;
    if (TP_UNLIKELY(other.has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(&other)) {
            detail::set_symbolic_shape_meta(this, std::move(meta));
            detail::erase_symbolic_shape_meta(&other);
            other.has_symbolic_sizes_strides_ = false;
            has_symbolic_sizes_strides_ = true;
        }
    }
    return *this;
}

void TensorImpl::release_resources() {
    clear_storage();
    extra_meta_.reset();
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        detail::erase_symbolic_shape_meta(this);
        has_symbolic_sizes_strides_ = false;
    }
}

TensorImpl::~TensorImpl() {
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        detail::erase_symbolic_shape_meta(this);
        has_symbolic_sizes_strides_ = false;
    }
}

void TensorImpl::clear_symbolic_sizes_strides() {
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        detail::erase_symbolic_shape_meta(this);
        has_symbolic_sizes_strides_ = false;
    }
}

SymIntArrayRef TensorImpl::sym_sizes() const {
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(this)) {
            return SymIntArrayRef(meta->sizes_);
        }
    }
    return fromIntArrayRefKnownNonNegative(sizes_and_strides_.sizes());
}

SymIntArrayRef TensorImpl::sym_strides() const {
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(this)) {
            return SymIntArrayRef(meta->strides_);
        }
    }
    return fromIntArrayRefKnownNonNegative(sizes_and_strides_.strides());
}

SymInt TensorImpl::sym_size(int64_t dim) const {
    const SymIntArrayRef sz = sym_sizes();
    const int64_t ndim = static_cast<int64_t>(sz.size());
    if (dim < 0) dim += ndim;
    TP_CHECK(dim >= 0 && dim < ndim,
             "Dimension out of range (expected to be in range of [",
             -ndim, ", ", ndim - 1, "], but got ", dim, ")");
    return sz[static_cast<size_t>(dim)];
}

SymInt TensorImpl::sym_stride(int64_t dim) const {
    const SymIntArrayRef st = sym_strides();
    const int64_t ndim = static_cast<int64_t>(st.size());
    if (dim < 0) dim += ndim;
    TP_CHECK(dim >= 0 && dim < ndim,
             "Dimension out of range (expected to be in range of [",
             -ndim, ", ", ndim - 1, "], but got ", dim, ")");
    return st[static_cast<size_t>(dim)];
}

SymInt TensorImpl::sym_numel() const {
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(this)) {
            return meta->numel();
        }
    }
    return SymInt(SymInt::UNCHECKED, sizes_and_strides_.numel());
}

SymInt TensorImpl::sym_storage_offset() const {
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(this)) {
            return meta->storage_offset_;
        }
    }
    return SymInt(SymInt::UNCHECKED, static_cast<int64_t>(storage_offset_));
}

SymBool TensorImpl::sym_is_contiguous(MemoryFormat format) const {
    if (TP_UNLIKELY(has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(this)) {
            return meta->is_contiguous(format);
        }
    }
    if (format == MemoryFormat::Preserve) {
        return SymBool(true);
    }
    if (format == MemoryFormat::ChannelsLast) {
        return SymBool(dim() == 4 && is_contiguous_in(format));
    }
    if (format == MemoryFormat::ChannelsLast3d) {
        return SymBool(dim() == 5 && is_contiguous_in(format));
    }
    return SymBool(is_contiguous_);
}

namespace {
int64_t fallback_concrete_extent(const SymInt& value) {
    if (auto concrete = value.maybe_as_int()) {
        return *concrete >= 0 ? *concrete : 0;
    }
    if (value.has_hint()) {
        const int64_t hint = value.guard_int(__FILE__, __LINE__);
        return hint >= 0 ? hint : 0;
    }
    return 0;
}
} // namespace

void TensorImpl::set_sym_sizes_contiguous(SymIntArrayRef new_sizes) {
    bool any_symbolic = false;
    for (const SymInt& s : new_sizes) {
        if (s.is_symbolic()) {
            any_symbolic = true;
            break;
        }
    }
    if (!any_symbolic) {
        std::vector<int64_t> concrete;
        concrete.reserve(new_sizes.size());
        for (const SymInt& s : new_sizes) {
            const int64_t v = s.expect_int();
            TP_CHECK(v >= 0, "Trying to create tensor with negative dimension ", v);
            concrete.push_back(v);
        }
        set_sizes_contiguous(concrete);
        return;
    }

    auto meta = std::make_shared<SymbolicShapeMeta>();
    meta->sizes_ = new_sizes.vec();
    meta->strides_ = compute_sym_contiguous_strides(SymIntArrayRef(meta->sizes_));
    meta->storage_offset_ = SymInt(static_cast<int64_t>(storage_offset_));
    meta->assume_contiguous(SymBool(true));

    std::vector<int64_t> shadow_sizes;
    shadow_sizes.reserve(new_sizes.size());
    for (const SymInt& s : new_sizes) {
        shadow_sizes.push_back(fallback_concrete_extent(s));
    }
    sizes_and_strides_.resize(shadow_sizes);
    is_contiguous_ = true;
    memory_format_ = MemoryFormat::Contiguous;
    detail::set_symbolic_shape_meta(this, std::move(meta));
    has_symbolic_sizes_strides_ = true;
}

void TensorImpl::set_sym_sizes_and_strides(SymIntArrayRef new_sizes,
                                           SymIntArrayRef new_strides,
                                           SymInt storage_offset) {
    TP_CHECK(new_sizes.size() == new_strides.size(),
             "set_sym_sizes_and_strides: sizes rank (", new_sizes.size(),
             ") must match strides rank (", new_strides.size(), ")");
    bool any_symbolic = storage_offset.is_symbolic();
    if (!any_symbolic) {
        for (const SymInt& s : new_sizes) {
            if (s.is_symbolic()) {
                any_symbolic = true;
                break;
            }
        }
    }
    if (!any_symbolic) {
        for (const SymInt& s : new_strides) {
            if (s.is_symbolic()) {
                any_symbolic = true;
                break;
            }
        }
    }
    if (!any_symbolic) {
        std::vector<int64_t> concrete_sizes;
        std::vector<int64_t> concrete_strides;
        concrete_sizes.reserve(new_sizes.size());
        concrete_strides.reserve(new_strides.size());
        for (const SymInt& s : new_sizes) {
            const int64_t v = s.expect_int();
            TP_CHECK(v >= 0, "Trying to create tensor with negative dimension ", v);
            concrete_sizes.push_back(v);
        }
        for (const SymInt& s : new_strides) {
            concrete_strides.push_back(s.expect_int());
        }
        const int64_t concrete_off = storage_offset.expect_int();
        TP_CHECK(concrete_off >= 0, "storage_offset must be non-negative");
        storage_offset_ = static_cast<size_t>(concrete_off);
        set_sizes_and_strides(concrete_sizes, concrete_strides);
        return;
    }

    auto meta = std::make_shared<SymbolicShapeMeta>();
    meta->sizes_ = new_sizes.vec();
    meta->strides_ = new_strides.vec();
    meta->storage_offset_ = std::move(storage_offset);

    std::vector<int64_t> shadow_sizes;
    std::vector<int64_t> shadow_strides;
    shadow_sizes.reserve(new_sizes.size());
    shadow_strides.reserve(new_strides.size());
    for (const SymInt& s : new_sizes) {
        shadow_sizes.push_back(fallback_concrete_extent(s));
    }
    for (const SymInt& s : new_strides) {
        shadow_strides.push_back(fallback_concrete_extent(s));
    }
    storage_offset_ = static_cast<size_t>(fallback_concrete_extent(meta->storage_offset_));
    sizes_and_strides_.set_sizes_and_strides(shadow_sizes, shadow_strides);
    is_contiguous_ = sizes_and_strides_.is_contiguous();
    detail::set_symbolic_shape_meta(this, std::move(meta));
    has_symbolic_sizes_strides_ = true;
}

void TensorImpl::set_sym_storage_offset(SymInt offset) {
    if (!offset.is_symbolic() && !has_symbolic_sizes_strides_) {
        const int64_t concrete_off = offset.expect_int();
        TP_CHECK(concrete_off >= 0, "storage_offset must be non-negative");
        storage_offset_ = static_cast<size_t>(concrete_off);
        return;
    }
    std::shared_ptr<SymbolicShapeMeta> meta;
    if (has_symbolic_sizes_strides_) {
        if (auto existing = detail::get_symbolic_shape_meta(this)) {
            meta = std::make_shared<SymbolicShapeMeta>(*existing);
        }
    }
    if (!meta) {
        meta = std::make_shared<SymbolicShapeMeta>();
        meta->sizes_ = fromIntArrayRefKnownNonNegative(sizes_and_strides_.sizes()).vec();
        meta->strides_ = fromIntArrayRefKnownNonNegative(sizes_and_strides_.strides()).vec();
    }
    meta->storage_offset_ = std::move(offset);
    storage_offset_ = static_cast<size_t>(fallback_concrete_extent(meta->storage_offset_));
    detail::set_symbolic_shape_meta(this, std::move(meta));
    has_symbolic_sizes_strides_ = true;
}

void TensorImpl::set_requires_grad(bool requires_grad) {
    if (requires_grad && !isFloatingOrComplexType(dtype_)) {
        throw std::runtime_error(
            "Only Tensors of floating point and complex dtype can require gradients");
    }
    if (requires_grad && inference_tensor_ && !InferenceMode::is_enabled()) {
        throw std::runtime_error(
            "Setting requires_grad=True on an inference tensor outside inference mode is not allowed.");
    }
    if (autograd_meta_) {
        autograd_meta_->set_requires_grad(requires_grad);
    }
}

void TensorImpl::copy_metadata_from(const TensorImpl& other) {
    clear_symbolic_sizes_strides();
    storage_ = other.storage_;
    extra_meta_ = other.extra_meta_
        ? std::make_unique<ExtraMeta>(*other.extra_meta_)
        : nullptr;
    storage_offset_ = other.storage_offset_;
    sizes_and_strides_ = other.sizes_and_strides_;
    dtype_ = other.dtype_;
    device_ = other.device_;
    is_contiguous_ = other.is_contiguous_;
    memory_format_ = other.memory_format_;
    conjugated_ = other.conjugated_;
    if (TP_UNLIKELY(other.has_symbolic_sizes_strides_)) {
        if (auto meta = detail::get_symbolic_shape_meta(&other)) {
            detail::set_symbolic_shape_meta(
                this, std::make_shared<SymbolicShapeMeta>(*meta));
            has_symbolic_sizes_strides_ = true;
        }
    }
    invalidate_key_set();
}

} // namespace tensorplay
