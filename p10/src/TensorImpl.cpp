#include "TensorImpl.h"
#include "Allocator.h"
#include "Exception.h"
#include "Storage.h"
#include "Tensor.h"
#include "tensorplay/ops/TensorRedispatchGenerated.h"
#include <mutex>

namespace tensorplay {

namespace {
// Guards deferred copy-on-write, pending negation, and lazy conjugate
// materialization against concurrent const data() accesses on the same tensor.
std::recursive_mutex& cow_materialize_mutex() {
    static std::recursive_mutex m;
    return m;
}

PyObjectHooks g_pyobject_hooks{};
} // namespace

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
      key_set_cache_valid_(false) {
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
      key_set_cache_valid_(false) {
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
      key_set_cache_valid_(false) {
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
      key_set_cache_valid_(false) {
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
      key_set_cache_valid_(false) {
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
      key_set_cache_valid_(false) {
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
      key_set_cache_valid_(false) {}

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
      key_set_cache_valid_(other.key_set_cache_valid_) {}

TensorImpl& TensorImpl::operator=(const TensorImpl& other) {
    if (this == &other) return *this;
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
    invalidate_key_set();
    return *this;
}
TensorImpl& TensorImpl::operator=(TensorImpl&& other) noexcept = default;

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
    invalidate_key_set();
}

} // namespace tensorplay
