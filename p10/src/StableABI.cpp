#include "tensorplay/stable/c_api.h"

#include <any>
#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Allocator.h"
#include "BoxedKernel.h"
#include "CpuFallback.h"
#include "DType.h"
#include "DataPtr.h"
#include "Device.h"
#include "DispatchKey.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "LocalDispatchKeySet.h"
#include "PrivateUse1Hooks.h"
#include "Profiler.h"
#include "Scalar.h"
#include "Storage.h"
#include "Tensor.h"

// Opaque handle definitions (never exposed to plugins).
struct TP_TensorOpaque {
    tensorplay::Tensor tensor;
};

struct TP_StorageOpaque {
    tensorplay::Storage storage;
};

struct TP_BoxedStackOpaque {
    tensorplay::BoxedStack* stack = nullptr;
    bool owned = false;
};

struct TP_OpHandleOpaque {
    tensorplay::OperatorHandle handle;
};

namespace {

using namespace tensorplay;

thread_local std::string tl_last_error;

void set_last_error_msg(const char* msg) noexcept {
    try {
        tl_last_error = msg ? msg : "";
    } catch (...) {
    }
}

void clear_last_error_msg() noexcept {
    tl_last_error.clear();
}

[[noreturn]] void throw_from_status(TP_Status status, const char* fallback_msg) {
    std::string msg = !tl_last_error.empty()
        ? tl_last_error
        : std::string(fallback_msg ? fallback_msg : "TensorPlay stable ABI callback failed");
    tl_last_error.clear();
    switch (status) {
        case TP_ERR_NOT_IMPLEMENTED:
            TP_THROW(NotImplementedError, msg);
        case TP_ERR_TYPE:
            TP_THROW(TypeError, msg);
        case TP_ERR_VALUE:
            TP_THROW(ValueError, msg);
        case TP_ERR_INDEX:
            TP_THROW(IndexError, msg);
        case TP_ERR_INVALID_ARGUMENT:
            throw std::invalid_argument(msg);
        case TP_ERR_OUT_OF_MEMORY:
            TP_THROW(RuntimeError, msg);
        default:
            TP_THROW(RuntimeError, msg);
    }
}

template <typename Fn>
TP_Status run_guarded(Fn&& fn) noexcept {
    clear_last_error_msg();
    try {
        return fn();
    } catch (const NotImplementedError& e) {
        set_last_error_msg(e.what());
        return TP_ERR_NOT_IMPLEMENTED;
    } catch (const IndexError& e) {
        set_last_error_msg(e.what());
        return TP_ERR_INDEX;
    } catch (const ValueError& e) {
        set_last_error_msg(e.what());
        return TP_ERR_VALUE;
    } catch (const TypeError& e) {
        set_last_error_msg(e.what());
        return TP_ERR_TYPE;
    } catch (const RuntimeError& e) {
        set_last_error_msg(e.what());
        return TP_ERR_RUNTIME;
    } catch (const Exception& e) {
        set_last_error_msg(e.what());
        return TP_ERR_RUNTIME;
    } catch (const std::invalid_argument& e) {
        set_last_error_msg(e.what());
        return TP_ERR_INVALID_ARGUMENT;
    } catch (const std::bad_alloc& e) {
        set_last_error_msg(e.what());
        return TP_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error_msg(e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        set_last_error_msg("unknown internal exception");
        return TP_ERR_UNKNOWN;
    }
}

/* -------------------------------------------------------------------------
 * Explicit enum / value conversions (frozen discriminants <-> internal enums)
 * ------------------------------------------------------------------------- */

bool to_cpp_device_type(TP_DeviceType in, DeviceType& out) noexcept {
    switch (in) {
        case TP_DEVICE_CPU: out = DeviceType::CPU; return true;
        case TP_DEVICE_CUDA: out = DeviceType::CUDA; return true;
        case TP_DEVICE_HIP: out = DeviceType::HIP; return true;
        case TP_DEVICE_MPS: out = DeviceType::MPS; return true;
        case TP_DEVICE_MTIA: out = DeviceType::MTIA; return true;
        case TP_DEVICE_XPU: out = DeviceType::XPU; return true;
        case TP_DEVICE_HPU: out = DeviceType::HPU; return true;
        case TP_DEVICE_PRIVATEUSE1: out = DeviceType::PrivateUse1; return true;
        case TP_DEVICE_VULKAN: out = DeviceType::Vulkan; return true;
        case TP_DEVICE_META: out = DeviceType::Meta; return true;
        case TP_DEVICE_UNKNOWN: out = DeviceType::Unknown; return true;
        default: return false;
    }
}

TP_DeviceType to_c_device_type(DeviceType in) noexcept {
    switch (in) {
        case DeviceType::CPU: return TP_DEVICE_CPU;
        case DeviceType::CUDA: return TP_DEVICE_CUDA;
        case DeviceType::HIP: return TP_DEVICE_HIP;
        case DeviceType::MPS: return TP_DEVICE_MPS;
        case DeviceType::MTIA: return TP_DEVICE_MTIA;
        case DeviceType::XPU: return TP_DEVICE_XPU;
        case DeviceType::HPU: return TP_DEVICE_HPU;
        case DeviceType::PrivateUse1: return TP_DEVICE_PRIVATEUSE1;
        case DeviceType::Vulkan: return TP_DEVICE_VULKAN;
        case DeviceType::Meta: return TP_DEVICE_META;
        default: return TP_DEVICE_UNKNOWN;
    }
}

bool to_cpp_device(TP_Device in, Device& out) noexcept {
    DeviceType dt{};
    if (!to_cpp_device_type(in.type, dt)) return false;
    out = Device(dt, in.index);
    return true;
}

TP_Device to_c_device(const Device& in) noexcept {
    TP_Device d{};
    d.type = to_c_device_type(in.type());
    d.index = in.index();
    return d;
}

bool to_cpp_dtype(TP_DType in, DType& out) noexcept {
    switch (in) {
        case TP_DTYPE_UINT8: out = DType::UInt8; return true;
        case TP_DTYPE_INT8: out = DType::Int8; return true;
        case TP_DTYPE_INT16: out = DType::Int16; return true;
        case TP_DTYPE_INT32: out = DType::Int32; return true;
        case TP_DTYPE_INT64: out = DType::Int64; return true;
        case TP_DTYPE_UINT16: out = DType::UInt16; return true;
        case TP_DTYPE_UINT32: out = DType::UInt32; return true;
        case TP_DTYPE_UINT64: out = DType::UInt64; return true;
        case TP_DTYPE_FLOAT32: out = DType::Float32; return true;
        case TP_DTYPE_FLOAT64: out = DType::Float64; return true;
        case TP_DTYPE_FLOAT16: out = DType::Float16; return true;
        case TP_DTYPE_BFLOAT16: out = DType::BFloat16; return true;
        case TP_DTYPE_BOOL: out = DType::Bool; return true;
        case TP_DTYPE_COMPLEX_FLOAT: out = DType::ComplexFloat; return true;
        case TP_DTYPE_COMPLEX_DOUBLE: out = DType::ComplexDouble; return true;
        case TP_DTYPE_COMPLEX_HALF: out = DType::ComplexHalf; return true;
        case TP_DTYPE_BCOMPLEX32: out = DType::BComplex32; return true;
        case TP_DTYPE_FLOAT8_E4M3FN: out = DType::Float8_e4m3fn; return true;
        case TP_DTYPE_FLOAT8_E5M2: out = DType::Float8_e5m2; return true;
        case TP_DTYPE_QINT8: out = DType::QInt8; return true;
        case TP_DTYPE_QUINT8: out = DType::QUInt8; return true;
        case TP_DTYPE_QINT32: out = DType::QInt32; return true;
        case TP_DTYPE_QUINT2X4: out = DType::QUInt2x4; return true;
        case TP_DTYPE_UNDEFINED: out = DType::Undefined; return true;
        case TP_DTYPE_FLOAT8_E4M3FNUZ: out = DType::Float8_e4m3fnuz; return true;
        case TP_DTYPE_FLOAT8_E5M2FNUZ: out = DType::Float8_e5m2fnuz; return true;
        case TP_DTYPE_FLOAT8_E8M0FNU: out = DType::Float8_e8m0fnu; return true;
        case TP_DTYPE_QUINT4X2: out = DType::QUInt4x2; return true;
        case TP_DTYPE_QUINT1X8: out = DType::QUInt1x8; return true;
        default: return false;
    }
}

TP_DType to_c_dtype(DType in) noexcept {
    switch (in) {
        case DType::UInt8: return TP_DTYPE_UINT8;
        case DType::Int8: return TP_DTYPE_INT8;
        case DType::Int16: return TP_DTYPE_INT16;
        case DType::Int32: return TP_DTYPE_INT32;
        case DType::Int64: return TP_DTYPE_INT64;
        case DType::UInt16: return TP_DTYPE_UINT16;
        case DType::UInt32: return TP_DTYPE_UINT32;
        case DType::UInt64: return TP_DTYPE_UINT64;
        case DType::Float32: return TP_DTYPE_FLOAT32;
        case DType::Float64: return TP_DTYPE_FLOAT64;
        case DType::Float16: return TP_DTYPE_FLOAT16;
        case DType::BFloat16: return TP_DTYPE_BFLOAT16;
        case DType::Bool: return TP_DTYPE_BOOL;
        case DType::ComplexFloat: return TP_DTYPE_COMPLEX_FLOAT;
        case DType::ComplexDouble: return TP_DTYPE_COMPLEX_DOUBLE;
        case DType::ComplexHalf: return TP_DTYPE_COMPLEX_HALF;
        case DType::BComplex32: return TP_DTYPE_BCOMPLEX32;
        case DType::Float8_e4m3fn: return TP_DTYPE_FLOAT8_E4M3FN;
        case DType::Float8_e5m2: return TP_DTYPE_FLOAT8_E5M2;
        case DType::QInt8: return TP_DTYPE_QINT8;
        case DType::QUInt8: return TP_DTYPE_QUINT8;
        case DType::QInt32: return TP_DTYPE_QINT32;
        case DType::QUInt2x4: return TP_DTYPE_QUINT2X4;
        case DType::Undefined: return TP_DTYPE_UNDEFINED;
        case DType::Float8_e4m3fnuz: return TP_DTYPE_FLOAT8_E4M3FNUZ;
        case DType::Float8_e5m2fnuz: return TP_DTYPE_FLOAT8_E5M2FNUZ;
        case DType::Float8_e8m0fnu: return TP_DTYPE_FLOAT8_E8M0FNU;
        case DType::QUInt4x2: return TP_DTYPE_QUINT4X2;
        case DType::QUInt1x8: return TP_DTYPE_QUINT1X8;
        default: return TP_DTYPE_UNDEFINED;
    }
}

bool to_cpp_dispatch_key(TP_DispatchKey in, DispatchKey& out) noexcept {
    switch (in) {
        case TP_DISPATCH_CPU: out = DispatchKey::CPU; return true;
        case TP_DISPATCH_CUDA: out = DispatchKey::CUDA; return true;
        case TP_DISPATCH_VULKAN: out = DispatchKey::Vulkan; return true;
        case TP_DISPATCH_SPARSE_CPU: out = DispatchKey::SparseCPU; return true;
        case TP_DISPATCH_SPARSE_CUDA: out = DispatchKey::SparseCUDA; return true;
        case TP_DISPATCH_SPARSE: out = DispatchKey::Sparse; return true;
        case TP_DISPATCH_META: out = DispatchKey::Meta; return true;
        case TP_DISPATCH_MPS: out = DispatchKey::MPS; return true;
        case TP_DISPATCH_PRIVATEUSE1: out = DispatchKey::PrivateUse1; return true;
        case TP_DISPATCH_COMPOSITE: out = DispatchKey::Composite; return true;
        default: return false;
    }
}

TP_DispatchKey to_c_dispatch_key(DispatchKey in) noexcept {
    switch (in) {
        case DispatchKey::CPU: return TP_DISPATCH_CPU;
        case DispatchKey::CUDA: return TP_DISPATCH_CUDA;
        case DispatchKey::Vulkan: return TP_DISPATCH_VULKAN;
        case DispatchKey::SparseCPU: return TP_DISPATCH_SPARSE_CPU;
        case DispatchKey::SparseCUDA: return TP_DISPATCH_SPARSE_CUDA;
        case DispatchKey::Sparse: return TP_DISPATCH_SPARSE;
        case DispatchKey::Meta: return TP_DISPATCH_META;
        case DispatchKey::MPS: return TP_DISPATCH_MPS;
        case DispatchKey::PrivateUse1: return TP_DISPATCH_PRIVATEUSE1;
        case DispatchKey::Composite: return TP_DISPATCH_COMPOSITE;
        default: return -1;
    }
}

TP_Scalar to_c_scalar(const Scalar& s) {
    TP_Scalar out{};
    switch (s.dtype()) {
        case DType::Undefined:
            out.tag = TP_SCALAR_UNDEFINED;
            break;
        case DType::Bool:
            out.tag = TP_SCALAR_BOOL;
            out.value.i = s.to<bool>() ? 1 : 0;
            break;
        case DType::Int32:
        case DType::Int64:
            out.tag = TP_SCALAR_INT64;
            out.value.i = s.to<int64_t>();
            break;
        case DType::UInt64:
            out.tag = TP_SCALAR_UINT64;
            out.value.u = s.to<uint64_t>();
            break;
        case DType::Float32:
        case DType::Float64:
            out.tag = TP_SCALAR_FLOAT64;
            out.value.f = s.to<double>();
            break;
        case DType::ComplexFloat:
        case DType::ComplexDouble: {
            auto c = s.to<std::complex<double>>();
            out.tag = TP_SCALAR_COMPLEX128;
            out.value.c[0] = c.real();
            out.value.c[1] = c.imag();
            break;
        }
        default:
            out.tag = TP_SCALAR_FLOAT64;
            out.value.f = s.toDouble();
            break;
    }
    return out;
}

bool to_cpp_scalar(const TP_Scalar& in, Scalar& out) noexcept {
    switch (in.tag) {
        case TP_SCALAR_UNDEFINED:
            out = Scalar();
            return true;
        case TP_SCALAR_BOOL:
            out = Scalar(in.value.i != 0);
            return true;
        case TP_SCALAR_INT64:
            out = Scalar(in.value.i);
            return true;
        case TP_SCALAR_UINT64:
            out = Scalar(in.value.u);
            return true;
        case TP_SCALAR_FLOAT64:
            out = Scalar(in.value.f);
            return true;
        case TP_SCALAR_COMPLEX128:
            out = Scalar(std::complex<double>(in.value.c[0], in.value.c[1]));
            return true;
        default:
            return false;
    }
}

/* -------------------------------------------------------------------------
 * VTable adapters (process-lifetime wrappers over versioned C vtables)
 * ------------------------------------------------------------------------- */

template <typename VTable>
VTable copy_versioned_vtable(const VTable* src, size_t min_size) {
    if (!src) {
        throw std::invalid_argument("vtable must not be null");
    }
    if (src->struct_size < min_size) {
        TP_THROW(RuntimeError, "stable ABI vtable struct_size (", src->struct_size,
                 ") is smaller than minimum required (", min_size, ")");
    }
    VTable dst{};
    const size_t copy_bytes = src->struct_size < sizeof(VTable) ? src->struct_size : sizeof(VTable);
    std::memcpy(&dst, src, copy_bytes);
    dst.struct_size = copy_bytes;
    return dst;
}

class StableAllocatorAdapter final : public Allocator {
public:
    explicit StableAllocatorAdapter(TP_AllocatorVTable vtable) : vtable_(vtable) {}

    DataPtr allocate(size_t nbytes) const override {
        return allocate(nbytes, Device(DeviceType::PrivateUse1, -1));
    }

    DataPtr allocate(size_t nbytes, const Device& device) const override {
        void* ptr = nullptr;
        void* ctx = nullptr;
        TP_DeleterFn deleter = nullptr;
        clear_last_error_msg();
        const TP_Status st = vtable_.allocate(
            vtable_.user_data, nbytes, to_c_device(device), &ptr, &ctx, &deleter);
        if (st != TP_OK) {
            throw_from_status(st, "stable allocator callback failed");
        }
        return DataPtr(ptr, ctx, deleter ? deleter : &deleteNothing, device);
    }

private:
    TP_AllocatorVTable vtable_;
};

class StableDeviceHooksAdapter final : public PrivateUse1HooksInterface {
public:
    explicit StableDeviceHooksAdapter(TP_DeviceHooksVTable vtable) : vtable_(vtable) {
        if (vtable_.pinned_allocator != nullptr) {
            constexpr size_t kMinAlloc =
                offsetof(TP_AllocatorVTable, allocate) + sizeof(vtable_.pinned_allocator->allocate);
            auto copied = copy_versioned_vtable(vtable_.pinned_allocator, kMinAlloc);
            if (!copied.allocate) {
                throw std::invalid_argument("pinned_allocator.allocate must not be null");
            }
            pinned_allocator_ = std::make_unique<StableAllocatorAdapter>(copied);
        }
    }

    bool is_available() const override {
        if (!vtable_.is_available) return PrivateUse1HooksInterface::is_available();
        return vtable_.is_available(vtable_.user_data) != 0;
    }

    int64_t device_count() const override {
        if (!vtable_.device_count) return PrivateUse1HooksInterface::device_count();
        return vtable_.device_count(vtable_.user_data);
    }

    int64_t current_device() const override {
        if (!vtable_.current_device) return PrivateUse1HooksInterface::current_device();
        return vtable_.current_device(vtable_.user_data);
    }

    void set_device(int64_t index) const override {
        if (!vtable_.set_device) {
            PrivateUse1HooksInterface::set_device(index);
            return;
        }
        clear_last_error_msg();
        const TP_Status st = vtable_.set_device(vtable_.user_data, index);
        if (st != TP_OK) throw_from_status(st, "stable set_device hook failed");
    }

    void synchronize(int64_t index) const override {
        if (!vtable_.synchronize) {
            PrivateUse1HooksInterface::synchronize(index);
            return;
        }
        clear_last_error_msg();
        const TP_Status st = vtable_.synchronize(vtable_.user_data, index);
        if (st != TP_OK) throw_from_status(st, "stable synchronize hook failed");
    }

    void copy_bytes(void* destination, const Device& destination_device,
                    const void* source, const Device& source_device,
                    size_t nbytes) const override {
        if (!vtable_.copy_bytes) {
            PrivateUse1HooksInterface::copy_bytes(
                destination, destination_device, source, source_device, nbytes);
            return;
        }
        clear_last_error_msg();
        const TP_Status st = vtable_.copy_bytes(
            vtable_.user_data,
            destination, to_c_device(destination_device),
            source, to_c_device(source_device),
            nbytes);
        if (st != TP_OK) throw_from_status(st, "stable copy_bytes hook failed");
    }

    std::pair<size_t, size_t> memory_info(int64_t index) const override {
        if (!vtable_.memory_info) {
            return PrivateUse1HooksInterface::memory_info(index);
        }
        size_t free_bytes = 0, total_bytes = 0;
        clear_last_error_msg();
        const TP_Status st = vtable_.memory_info(
            vtable_.user_data, index, &free_bytes, &total_bytes);
        if (st != TP_OK) throw_from_status(st, "stable memory_info hook failed");
        return {free_bytes, total_bytes};
    }

    bool is_pinned_ptr(const void* data) const override {
        if (!vtable_.is_pinned_ptr) return PrivateUse1HooksInterface::is_pinned_ptr(data);
        return vtable_.is_pinned_ptr(vtable_.user_data, data) != 0;
    }

    Allocator* pinned_allocator() const override {
        return pinned_allocator_.get();
    }

    void record_stream(int64_t device_index, void* data) const override {
        if (!vtable_.record_stream) return;
        vtable_.record_stream(vtable_.user_data, device_index, data);
    }

private:
    TP_DeviceHooksVTable vtable_;
    std::unique_ptr<StableAllocatorAdapter> pinned_allocator_;
};

class StableDeviceTimerAdapter final : public prof::DeviceTimerHooks {
public:
    explicit StableDeviceTimerAdapter(TP_DeviceTimerVTable vtable) : vtable_(vtable) {}

    int current_device() const override {
        return vtable_.current_device ? static_cast<int>(vtable_.current_device(vtable_.user_data)) : 0;
    }

    void* record(int device) const override {
        return vtable_.record ? vtable_.record(vtable_.user_data, static_cast<int32_t>(device)) : nullptr;
    }

    bool elapsed_ms(void* start, void* end, float* ms) const override {
        if (!vtable_.elapsed_ms) return false;
        return vtable_.elapsed_ms(vtable_.user_data, start, end, ms) != 0;
    }

    void release(void* event) const override {
        if (vtable_.release) vtable_.release(vtable_.user_data, event);
    }

private:
    TP_DeviceTimerVTable vtable_;
};

// Retain process-lifetime adapter objects so raw pointers registered into p10
// remain valid for the life of the process.
struct AdapterRegistry {
    std::mutex mutex;
    std::vector<std::unique_ptr<StableAllocatorAdapter>> allocators;
    std::vector<std::unique_ptr<StableDeviceHooksAdapter>> hooks;
    std::vector<std::unique_ptr<StableDeviceTimerAdapter>> timers;
    std::unordered_map<std::string, std::unique_ptr<TP_OpHandleOpaque>> op_handles;
};

AdapterRegistry& adapters() {
    static auto* reg = new AdapterRegistry();
    return *reg;
}

/* -------------------------------------------------------------------------
 * Boxed kernel & fallback callback registry
 * ------------------------------------------------------------------------- */

struct StableKernelEntry {
    TP_BoxedKernelFn fn = nullptr;
    void* user_data = nullptr;
};

struct KernelRegistry {
    std::shared_mutex mutex;
    std::unordered_map<std::string, std::array<StableKernelEntry, kDispatchKeyCount>> kernels;
    std::array<StableKernelEntry, kBackendKeyCount> fallbacks{};
};

KernelRegistry& kernel_registry() {
    static auto* reg = new KernelRegistry();
    return *reg;
}

void stable_boxed_trampoline(const OperatorHandle& handle, DispatchKey key, BoxedStack& stack) {
    StableKernelEntry entry{};
    {
        auto& reg = kernel_registry();
        std::shared_lock<std::shared_mutex> lock(reg.mutex);
        auto it = reg.kernels.find(handle.name());
        if (it != reg.kernels.end()) {
            entry = it->second[dispatchKeyIndex(key)];
        }
    }
    if (!entry.fn) {
        TP_THROW(NotImplementedError, "No stable boxed kernel registered for op: ",
                 handle.name(), " on key: ", toString(key));
    }
    TP_BoxedStackOpaque view{&stack, false};
    clear_last_error_msg();
    const TP_Status st = entry.fn(entry.user_data, handle.name(), to_c_dispatch_key(key), &view);
    if (st != TP_OK) {
        throw_from_status(st, "stable boxed kernel failed");
    }
}

void stable_boxed_fallback_trampoline(const OperatorHandle& handle, DispatchKey key, BoxedStack& stack) {
    StableKernelEntry entry{};
    {
        auto& reg = kernel_registry();
        std::shared_lock<std::shared_mutex> lock(reg.mutex);
        if (is_backend_key(key)) {
            entry = reg.fallbacks[dispatchKeyIndex(key)];
        }
    }
    if (!entry.fn) {
        TP_THROW(NotImplementedError, "No stable boxed fallback registered for backend: ",
                 toString(key));
    }
    TP_BoxedStackOpaque view{&stack, false};
    clear_last_error_msg();
    const TP_Status st = entry.fn(entry.user_data, handle.name(), to_c_dispatch_key(key), &view);
    if (st != TP_OK) {
        throw_from_status(st, "stable boxed fallback failed");
    }
}

/* -------------------------------------------------------------------------
 * BoxedStack slot helpers
 * ------------------------------------------------------------------------- */

template <typename T>
const T* try_read(const std::any& slot) noexcept {
    if (auto* v = std::any_cast<T>(&slot)) return v;
    if (auto* r = std::any_cast<std::reference_wrapper<const T>>(&slot)) return &r->get();
    if (auto* r = std::any_cast<std::reference_wrapper<T>>(&slot)) return &r->get();
    return nullptr;
}

template <typename T>
const std::optional<T>* try_read_opt(const std::any& slot) noexcept {
    return try_read<std::optional<T>>(slot);
}

BoxedStack& require_stack(TP_BoxedStack handle) {
    if (!handle || !handle->stack) {
        throw std::invalid_argument("TP_BoxedStack handle is null");
    }
    return *handle->stack;
}

const std::any& require_slot(TP_BoxedStack handle, size_t index) {
    auto& stack = require_stack(handle);
    if (index >= stack.size()) {
        TP_THROW(IndexError, "boxed stack index ", index, " out of range (size ", stack.size(), ")");
    }
    return stack[index];
}

Tensor& require_tensor(TP_Tensor handle) {
    if (!handle) throw std::invalid_argument("TP_Tensor handle is null");
    return handle->tensor;
}

Storage& require_storage(TP_Storage handle) {
    if (!handle) throw std::invalid_argument("TP_Storage handle is null");
    return handle->storage;
}

TP_Status copy_string_out(const std::string& s, char* out_buf, size_t buf_size, size_t* out_len) {
    if (out_len) *out_len = s.size();
    if (!out_buf) return TP_OK;
    if (buf_size < s.size() + 1) {
        set_last_error_msg("output string buffer too small");
        return TP_ERR_BUFFER_TOO_SMALL;
    }
    std::memcpy(out_buf, s.data(), s.size());
    out_buf[s.size()] = '\0';
    return TP_OK;
}

TP_ValueKind classify_slot(const std::any& slot) noexcept {
    if (!slot.has_value()) return TP_VAL_NONE;
    if (std::any_cast<std::reference_wrapper<Tensor>>(&slot)) return TP_VAL_TENSOR_MUT;
    if (try_read<Tensor>(slot)) return TP_VAL_TENSOR;
    if (auto* opt = try_read_opt<Tensor>(slot)) return opt->has_value() ? TP_VAL_TENSOR : TP_VAL_NONE;
    if (try_read<int64_t>(slot) || try_read<int>(slot)) return TP_VAL_INT64;
    if (auto* opt = try_read_opt<int64_t>(slot)) return opt->has_value() ? TP_VAL_INT64 : TP_VAL_NONE;
    if (try_read<double>(slot) || try_read<float>(slot)) return TP_VAL_DOUBLE;
    if (auto* opt = try_read_opt<double>(slot)) return opt->has_value() ? TP_VAL_DOUBLE : TP_VAL_NONE;
    if (try_read<bool>(slot)) return TP_VAL_BOOL;
    if (auto* opt = try_read_opt<bool>(slot)) return opt->has_value() ? TP_VAL_BOOL : TP_VAL_NONE;
    if (try_read<Scalar>(slot)) return TP_VAL_SCALAR;
    if (auto* opt = try_read_opt<Scalar>(slot)) return opt->has_value() ? TP_VAL_SCALAR : TP_VAL_NONE;
    if (try_read<DType>(slot)) return TP_VAL_DTYPE;
    if (auto* opt = try_read_opt<DType>(slot)) return opt->has_value() ? TP_VAL_DTYPE : TP_VAL_NONE;
    if (try_read<Device>(slot)) return TP_VAL_DEVICE;
    if (auto* opt = try_read_opt<Device>(slot)) return opt->has_value() ? TP_VAL_DEVICE : TP_VAL_NONE;
    if (try_read<std::string>(slot)) return TP_VAL_STRING;
    if (auto* opt = try_read_opt<std::string>(slot)) return opt->has_value() ? TP_VAL_STRING : TP_VAL_NONE;
    if (try_read<std::vector<int64_t>>(slot)) return TP_VAL_INT64_LIST;
    if (try_read<std::vector<double>>(slot)) return TP_VAL_DOUBLE_LIST;
    if (try_read<std::vector<bool>>(slot)) return TP_VAL_BOOL_LIST;
    if (try_read<std::vector<Tensor>>(slot)) return TP_VAL_TENSOR_LIST;
    if (try_read<std::vector<std::optional<Tensor>>>(slot)) return TP_VAL_OPT_TENSOR_LIST;
    return TP_VAL_UNKNOWN;
}

} // namespace

/* =========================================================================
 * extern "C" Stable ABI implementation
 * ========================================================================= */

extern "C" {

TP_Status tp_stable_abi_version(uint32_t* out_major, uint32_t* out_minor) {
    return run_guarded([&]() -> TP_Status {
        if (!out_major || !out_minor) {
            throw std::invalid_argument("out_major and out_minor must not be null");
        }
        *out_major = TP_STABLE_ABI_VERSION_MAJOR;
        *out_minor = TP_STABLE_ABI_VERSION_MINOR;
        return TP_OK;
    });
}

const char* tp_stable_last_error(void) {
    return tl_last_error.c_str();
}

void tp_stable_clear_error(void) {
    clear_last_error_msg();
}

void tp_stable_set_error(TP_Status /*code*/, const char* message) {
    set_last_error_msg(message);
}

TP_Status tp_stable_dtype_itemsize(TP_DType dtype, size_t* out_size) {
    return run_guarded([&]() -> TP_Status {
        if (!out_size) throw std::invalid_argument("out_size must not be null");
        DType dt{};
        if (!to_cpp_dtype(dtype, dt)) {
            throw std::invalid_argument("invalid TP_DType value");
        }
        *out_size = elementSize(dt);
        return TP_OK;
    });
}

/* -------------------------------------------------------------------------
 * Backend naming, allocator, device hooks, and profiler timers
 * ------------------------------------------------------------------------- */

TP_Status tp_stable_register_privateuse1_backend(const char* name) {
    return run_guarded([&]() -> TP_Status {
        if (!name || name[0] == '\0') {
            throw std::invalid_argument("backend name must be a non-empty string");
        }
        register_privateuse1_backend(std::string(name));
        return TP_OK;
    });
}

TP_Status tp_stable_is_privateuse1_backend_registered(int32_t* out_registered) {
    return run_guarded([&]() -> TP_Status {
        if (!out_registered) throw std::invalid_argument("out_registered must not be null");
        *out_registered = is_privateuse1_backend_registered() ? 1 : 0;
        return TP_OK;
    });
}

TP_Status tp_stable_get_privateuse1_backend(char* out_buf, size_t buf_size, size_t* out_len) {
    return run_guarded([&]() -> TP_Status {
        return copy_string_out(get_privateuse1_backend(), out_buf, buf_size, out_len);
    });
}

TP_Status tp_stable_set_allocator(
    TP_DeviceType device_type, const TP_AllocatorVTable* vtable, uint8_t priority) {
    return run_guarded([&]() -> TP_Status {
        DeviceType dt{};
        if (!to_cpp_device_type(device_type, dt)) {
            throw std::invalid_argument("invalid TP_DeviceType value");
        }
        constexpr size_t kMinSize =
            offsetof(TP_AllocatorVTable, allocate) + sizeof(vtable->allocate);
        auto copied = copy_versioned_vtable(vtable, kMinSize);
        if (!copied.allocate) {
            throw std::invalid_argument("TP_AllocatorVTable.allocate must not be null");
        }
        auto adapter = std::make_unique<StableAllocatorAdapter>(copied);
        Allocator* raw = adapter.get();
        {
            std::lock_guard<std::mutex> lock(adapters().mutex);
            adapters().allocators.push_back(std::move(adapter));
        }
        SetAllocator(dt, raw, priority);
        return TP_OK;
    });
}

TP_Status tp_stable_register_privateuse1_hooks(const TP_DeviceHooksVTable* vtable) {
    return run_guarded([&]() -> TP_Status {
        constexpr size_t kMinSize = sizeof(size_t);
        auto copied = copy_versioned_vtable(vtable, kMinSize);
        auto adapter = std::make_unique<StableDeviceHooksAdapter>(copied);
        PrivateUse1HooksInterface* raw = adapter.get();
        register_privateuse1_hooks(raw);
        {
            std::lock_guard<std::mutex> lock(adapters().mutex);
            adapters().hooks.push_back(std::move(adapter));
        }
        return TP_OK;
    });
}

TP_Status tp_stable_is_privateuse1_hooks_registered(int32_t* out_registered) {
    return run_guarded([&]() -> TP_Status {
        if (!out_registered) throw std::invalid_argument("out_registered must not be null");
        *out_registered = is_privateuse1_hooks_registered() ? 1 : 0;
        return TP_OK;
    });
}

TP_Status tp_stable_register_privateuse1_timer_hooks(const TP_DeviceTimerVTable* vtable) {
    return run_guarded([&]() -> TP_Status {
        if (vtable == nullptr) {
            prof::register_privateuse1_timer_hooks(nullptr);
            return TP_OK;
        }
        constexpr size_t kMinSize =
            offsetof(TP_DeviceTimerVTable, release) + sizeof(vtable->release);
        auto copied = copy_versioned_vtable(vtable, kMinSize);
        auto adapter = std::make_unique<StableDeviceTimerAdapter>(copied);
        const prof::DeviceTimerHooks* raw = adapter.get();
        prof::register_privateuse1_timer_hooks(raw);
        {
            std::lock_guard<std::mutex> lock(adapters().mutex);
            adapters().timers.push_back(std::move(adapter));
        }
        return TP_OK;
    });
}

/* -------------------------------------------------------------------------
 * Storage & Tensor lifecycle and introspection
 * ------------------------------------------------------------------------- */

TP_Status tp_stable_storage_create_allocated(
    size_t nbytes, TP_Device device, TP_Storage* out_storage) {
    return run_guarded([&]() -> TP_Status {
        if (!out_storage) throw std::invalid_argument("out_storage must not be null");
        Device dev{};
        if (!to_cpp_device(device, dev)) throw std::invalid_argument("invalid TP_Device");
        Allocator* alloc = getAllocator(dev.type());
        TP_CHECK(alloc != nullptr, "no allocator registered for device ", dev.toString());
        Storage storage(nbytes, alloc, dev);
        *out_storage = new TP_StorageOpaque{std::move(storage)};
        return TP_OK;
    });
}

TP_Status tp_stable_storage_create_from_external(
    void* data, void* ctx, TP_DeleterFn deleter,
    size_t nbytes, TP_Device device, TP_Storage* out_storage) {
    return run_guarded([&]() -> TP_Status {
        if (!out_storage) throw std::invalid_argument("out_storage must not be null");
        Device dev{};
        if (!to_cpp_device(device, dev)) throw std::invalid_argument("invalid TP_Device");
        DataPtr dp(data, ctx, deleter ? deleter : &deleteNothing, dev);
        Storage storage(std::move(dp), nbytes);
        *out_storage = new TP_StorageOpaque{std::move(storage)};
        return TP_OK;
    });
}

void tp_stable_storage_destroy(TP_Storage storage) {
    delete storage;
}

TP_Status tp_stable_storage_data(TP_Storage storage, void** out_data) {
    return run_guarded([&]() -> TP_Status {
        if (!out_data) throw std::invalid_argument("out_data must not be null");
        *out_data = require_storage(storage).data();
        return TP_OK;
    });
}

TP_Status tp_stable_storage_nbytes(TP_Storage storage, size_t* out_nbytes) {
    return run_guarded([&]() -> TP_Status {
        if (!out_nbytes) throw std::invalid_argument("out_nbytes must not be null");
        *out_nbytes = require_storage(storage).nbytes();
        return TP_OK;
    });
}

TP_Status tp_stable_storage_device(TP_Storage storage, TP_Device* out_device) {
    return run_guarded([&]() -> TP_Status {
        if (!out_device) throw std::invalid_argument("out_device must not be null");
        *out_device = to_c_device(require_storage(storage).device());
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_create_from_storage(
    TP_Storage storage, const int64_t* sizes, size_t ndim,
    const int64_t* strides_or_null, TP_DType dtype,
    int64_t storage_offset, TP_Tensor* out_tensor) {
    return run_guarded([&]() -> TP_Status {
        if (!out_tensor) throw std::invalid_argument("out_tensor must not be null");
        if (ndim > 0 && !sizes) throw std::invalid_argument("sizes must not be null when ndim > 0");
        if (storage_offset < 0) throw std::invalid_argument("storage_offset must be non-negative");
        DType dt{};
        if (!to_cpp_dtype(dtype, dt) || dt == DType::Undefined) {
            throw std::invalid_argument("invalid TP_DType for tensor creation");
        }
        std::vector<int64_t> sz(sizes, sizes + ndim);
        for (int64_t d : sz) {
            if (d < 0) TP_THROW(ValueError, "negative tensor dimension: ", d);
        }
        Storage st = require_storage(storage);
        Tensor t;
        if (strides_or_null != nullptr) {
            std::vector<int64_t> str(strides_or_null, strides_or_null + ndim);
            t = Tensor(std::move(st), sz, str, dt, static_cast<size_t>(storage_offset));
        } else if (storage_offset == 0) {
            t = Tensor(std::move(st), sz, dt);
        } else {
            std::vector<int64_t> str(ndim, 1);
            for (size_t i = ndim; i > 1; --i) {
                str[i - 2] = str[i - 1] * (sz[i - 1] > 0 ? sz[i - 1] : 1);
            }
            t = Tensor(std::move(st), sz, str, dt, static_cast<size_t>(storage_offset));
        }
        *out_tensor = new TP_TensorOpaque{std::move(t)};
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_empty(
    const int64_t* sizes, size_t ndim, TP_DType dtype,
    TP_Device device, TP_Tensor* out_tensor) {
    return run_guarded([&]() -> TP_Status {
        if (!out_tensor) throw std::invalid_argument("out_tensor must not be null");
        if (ndim > 0 && !sizes) throw std::invalid_argument("sizes must not be null when ndim > 0");
        DType dt{};
        if (!to_cpp_dtype(dtype, dt) || dt == DType::Undefined) {
            throw std::invalid_argument("invalid TP_DType for tensor_empty");
        }
        Device dev{};
        if (!to_cpp_device(device, dev)) throw std::invalid_argument("invalid TP_Device");
        std::vector<int64_t> sz(sizes, sizes + ndim);
        size_t numel = 1;
        for (int64_t d : sz) {
            if (d < 0) TP_THROW(ValueError, "negative tensor dimension: ", d);
            numel *= static_cast<size_t>(d);
        }
        Allocator* alloc = getAllocator(dev.type());
        TP_CHECK(alloc != nullptr, "no allocator registered for device ", dev.toString());
        Storage storage(numel * elementSize(dt), alloc, dev);
        Tensor t(std::move(storage), sz, dt);
        *out_tensor = new TP_TensorOpaque{std::move(t)};
        return TP_OK;
    });
}

void tp_stable_tensor_destroy(TP_Tensor tensor) {
    delete tensor;
}

TP_Status tp_stable_tensor_retain(TP_Tensor tensor, TP_Tensor* out_tensor) {
    return run_guarded([&]() -> TP_Status {
        if (!out_tensor) throw std::invalid_argument("out_tensor must not be null");
        *out_tensor = new TP_TensorOpaque{require_tensor(tensor)};
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_defined(TP_Tensor tensor, int32_t* out_defined) {
    return run_guarded([&]() -> TP_Status {
        if (!out_defined) throw std::invalid_argument("out_defined must not be null");
        *out_defined = (tensor && tensor->tensor.defined()) ? 1 : 0;
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_ndim(TP_Tensor tensor, int64_t* out_ndim) {
    return run_guarded([&]() -> TP_Status {
        if (!out_ndim) throw std::invalid_argument("out_ndim must not be null");
        *out_ndim = static_cast<int64_t>(require_tensor(tensor).dim());
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_sizes(
    TP_Tensor tensor, int64_t* out_sizes, size_t max_ndim, size_t* out_ndim) {
    return run_guarded([&]() -> TP_Status {
        const auto sz = require_tensor(tensor).shape();
        if (out_ndim) *out_ndim = sz.size();
        if (!out_sizes) return TP_OK;
        if (max_ndim < sz.size()) {
            set_last_error_msg("out_sizes buffer too small");
            return TP_ERR_BUFFER_TOO_SMALL;
        }
        for (size_t i = 0; i < sz.size(); ++i) out_sizes[i] = sz[i];
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_strides(
    TP_Tensor tensor, int64_t* out_strides, size_t max_ndim, size_t* out_ndim) {
    return run_guarded([&]() -> TP_Status {
        const auto str = require_tensor(tensor).strides();
        if (out_ndim) *out_ndim = str.size();
        if (!out_strides) return TP_OK;
        if (max_ndim < str.size()) {
            set_last_error_msg("out_strides buffer too small");
            return TP_ERR_BUFFER_TOO_SMALL;
        }
        for (size_t i = 0; i < str.size(); ++i) out_strides[i] = str[i];
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_numel(TP_Tensor tensor, int64_t* out_numel) {
    return run_guarded([&]() -> TP_Status {
        if (!out_numel) throw std::invalid_argument("out_numel must not be null");
        *out_numel = require_tensor(tensor).numel();
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_dtype(TP_Tensor tensor, TP_DType* out_dtype) {
    return run_guarded([&]() -> TP_Status {
        if (!out_dtype) throw std::invalid_argument("out_dtype must not be null");
        *out_dtype = to_c_dtype(require_tensor(tensor).dtype());
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_device(TP_Tensor tensor, TP_Device* out_device) {
    return run_guarded([&]() -> TP_Status {
        if (!out_device) throw std::invalid_argument("out_device must not be null");
        *out_device = to_c_device(require_tensor(tensor).device());
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_storage_offset(TP_Tensor tensor, int64_t* out_offset) {
    return run_guarded([&]() -> TP_Status {
        if (!out_offset) throw std::invalid_argument("out_offset must not be null");
        auto& t = require_tensor(tensor);
        TP_CHECK(t.defined(), "tensor is undefined");
        *out_offset = static_cast<int64_t>(t.unsafeGetTensorImpl()->storage_offset());
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_data_ptr(TP_Tensor tensor, void** out_data) {
    return run_guarded([&]() -> TP_Status {
        if (!out_data) throw std::invalid_argument("out_data must not be null");
        *out_data = require_tensor(tensor).data_ptr();
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_storage_data_ptr(TP_Tensor tensor, void** out_data) {
    return run_guarded([&]() -> TP_Status {
        if (!out_data) throw std::invalid_argument("out_data must not be null");
        auto& t = require_tensor(tensor);
        TP_CHECK(t.defined(), "tensor is undefined");
        *out_data = t.unsafeGetTensorImpl()->storage().data();
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_storage_nbytes(TP_Tensor tensor, size_t* out_nbytes) {
    return run_guarded([&]() -> TP_Status {
        if (!out_nbytes) throw std::invalid_argument("out_nbytes must not be null");
        auto& t = require_tensor(tensor);
        TP_CHECK(t.defined(), "tensor is undefined");
        *out_nbytes = t.unsafeGetTensorImpl()->storage().nbytes();
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_is_contiguous(TP_Tensor tensor, int32_t* out_contiguous) {
    return run_guarded([&]() -> TP_Status {
        if (!out_contiguous) throw std::invalid_argument("out_contiguous must not be null");
        *out_contiguous = require_tensor(tensor).is_contiguous() ? 1 : 0;
        return TP_OK;
    });
}

TP_Status tp_stable_tensor_item(TP_Tensor tensor, TP_Scalar* out_scalar) {
    return run_guarded([&]() -> TP_Status {
        if (!out_scalar) throw std::invalid_argument("out_scalar must not be null");
        *out_scalar = to_c_scalar(require_tensor(tensor).item());
        return TP_OK;
    });
}

/* -------------------------------------------------------------------------
 * BoxedStack API
 * ------------------------------------------------------------------------- */

TP_Status tp_stable_stack_create(TP_BoxedStack* out_stack) {
    return run_guarded([&]() -> TP_Status {
        if (!out_stack) throw std::invalid_argument("out_stack must not be null");
        auto* raw = new BoxedStack();
        try {
            *out_stack = new TP_BoxedStackOpaque{raw, true};
        } catch (...) {
            delete raw;
            throw;
        }
        return TP_OK;
    });
}

void tp_stable_stack_destroy(TP_BoxedStack stack) {
    if (!stack) return;
    if (stack->owned) {
        delete stack->stack;
        delete stack;
    }
}

TP_Status tp_stable_stack_size(TP_BoxedStack stack, size_t* out_size) {
    return run_guarded([&]() -> TP_Status {
        if (!out_size) throw std::invalid_argument("out_size must not be null");
        *out_size = require_stack(stack).size();
        return TP_OK;
    });
}

TP_Status tp_stable_stack_clear(TP_BoxedStack stack) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).clear();
        return TP_OK;
    });
}

TP_Status tp_stable_stack_arg_kind(TP_BoxedStack stack, size_t index, TP_ValueKind* out_kind) {
    return run_guarded([&]() -> TP_Status {
        if (!out_kind) throw std::invalid_argument("out_kind must not be null");
        *out_kind = classify_slot(require_slot(stack, index));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_is_none(TP_BoxedStack stack, size_t index, int32_t* out_is_none) {
    return run_guarded([&]() -> TP_Status {
        if (!out_is_none) throw std::invalid_argument("out_is_none must not be null");
        *out_is_none = (classify_slot(require_slot(stack, index)) == TP_VAL_NONE) ? 1 : 0;
        return TP_OK;
    });
}

TP_Status tp_stable_stack_return_input(TP_BoxedStack stack, size_t input_index) {
    return run_guarded([&]() -> TP_Status {
        auto& s = require_stack(stack);
        if (input_index >= s.size()) {
            TP_THROW(IndexError, "input_index ", input_index, " out of range (size ", s.size(), ")");
        }
        std::any kept = std::move(s[input_index]);
        s.clear();
        s.push_back(std::move(kept));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_get_tensor(TP_BoxedStack stack, size_t index, TP_Tensor* out_tensor) {
    return run_guarded([&]() -> TP_Status {
        if (!out_tensor) throw std::invalid_argument("out_tensor must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* t = try_read<Tensor>(slot)) {
            *out_tensor = new TP_TensorOpaque{*t};
            return TP_OK;
        }
        if (auto* opt = try_read_opt<Tensor>(slot); opt && opt->has_value()) {
            *out_tensor = new TP_TensorOpaque{**opt};
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold a Tensor");
    });
}

TP_Status tp_stable_stack_get_opt_tensor(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_Tensor* out_tensor) {
    return run_guarded([&]() -> TP_Status {
        if (!out_has_value || !out_tensor) {
            throw std::invalid_argument("out_has_value and out_tensor must not be null");
        }
        const auto& slot = require_slot(stack, index);
        if (auto* opt = try_read_opt<Tensor>(slot)) {
            if (!opt->has_value()) {
                *out_has_value = 0;
                *out_tensor = nullptr;
                return TP_OK;
            }
            *out_has_value = 1;
            *out_tensor = new TP_TensorOpaque{**opt};
            return TP_OK;
        }
        if (auto* t = try_read<Tensor>(slot)) {
            *out_has_value = 1;
            *out_tensor = new TP_TensorOpaque{*t};
            return TP_OK;
        }
        if (!slot.has_value()) {
            *out_has_value = 0;
            *out_tensor = nullptr;
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold an optional Tensor");
    });
}

TP_Status tp_stable_stack_get_int64(TP_BoxedStack stack, size_t index, int64_t* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_val) throw std::invalid_argument("out_val must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* v = try_read<int64_t>(slot)) { *out_val = *v; return TP_OK; }
        if (auto* v = try_read<int>(slot)) { *out_val = static_cast<int64_t>(*v); return TP_OK; }
        if (auto* opt = try_read_opt<int64_t>(slot); opt && opt->has_value()) {
            *out_val = **opt;
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold an int64");
    });
}

TP_Status tp_stable_stack_get_opt_int64(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, int64_t* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_has_value || !out_val) throw std::invalid_argument("output pointers must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* opt = try_read_opt<int64_t>(slot)) {
            *out_has_value = opt->has_value() ? 1 : 0;
            if (opt->has_value()) *out_val = **opt;
            return TP_OK;
        }
        if (auto* v = try_read<int64_t>(slot)) { *out_has_value = 1; *out_val = *v; return TP_OK; }
        if (auto* v = try_read<int>(slot)) { *out_has_value = 1; *out_val = static_cast<int64_t>(*v); return TP_OK; }
        if (!slot.has_value()) { *out_has_value = 0; return TP_OK; }
        throw std::invalid_argument("boxed stack slot does not hold an optional int64");
    });
}

TP_Status tp_stable_stack_get_double(TP_BoxedStack stack, size_t index, double* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_val) throw std::invalid_argument("out_val must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* v = try_read<double>(slot)) { *out_val = *v; return TP_OK; }
        if (auto* v = try_read<float>(slot)) { *out_val = static_cast<double>(*v); return TP_OK; }
        if (auto* opt = try_read_opt<double>(slot); opt && opt->has_value()) {
            *out_val = **opt;
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold a double");
    });
}

TP_Status tp_stable_stack_get_opt_double(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, double* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_has_value || !out_val) throw std::invalid_argument("output pointers must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* opt = try_read_opt<double>(slot)) {
            *out_has_value = opt->has_value() ? 1 : 0;
            if (opt->has_value()) *out_val = **opt;
            return TP_OK;
        }
        if (auto* v = try_read<double>(slot)) { *out_has_value = 1; *out_val = *v; return TP_OK; }
        if (auto* v = try_read<float>(slot)) { *out_has_value = 1; *out_val = static_cast<double>(*v); return TP_OK; }
        if (!slot.has_value()) { *out_has_value = 0; return TP_OK; }
        throw std::invalid_argument("boxed stack slot does not hold an optional double");
    });
}

TP_Status tp_stable_stack_get_bool(TP_BoxedStack stack, size_t index, int32_t* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_val) throw std::invalid_argument("out_val must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* v = try_read<bool>(slot)) { *out_val = *v ? 1 : 0; return TP_OK; }
        if (auto* opt = try_read_opt<bool>(slot); opt && opt->has_value()) {
            *out_val = **opt ? 1 : 0;
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold a bool");
    });
}

TP_Status tp_stable_stack_get_opt_bool(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, int32_t* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_has_value || !out_val) throw std::invalid_argument("output pointers must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* opt = try_read_opt<bool>(slot)) {
            *out_has_value = opt->has_value() ? 1 : 0;
            if (opt->has_value()) *out_val = **opt ? 1 : 0;
            return TP_OK;
        }
        if (auto* v = try_read<bool>(slot)) { *out_has_value = 1; *out_val = *v ? 1 : 0; return TP_OK; }
        if (!slot.has_value()) { *out_has_value = 0; return TP_OK; }
        throw std::invalid_argument("boxed stack slot does not hold an optional bool");
    });
}

TP_Status tp_stable_stack_get_scalar(TP_BoxedStack stack, size_t index, TP_Scalar* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_val) throw std::invalid_argument("out_val must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* v = try_read<Scalar>(slot)) { *out_val = to_c_scalar(*v); return TP_OK; }
        if (auto* opt = try_read_opt<Scalar>(slot); opt && opt->has_value()) {
            *out_val = to_c_scalar(**opt);
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold a Scalar");
    });
}

TP_Status tp_stable_stack_get_opt_scalar(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_Scalar* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_has_value || !out_val) throw std::invalid_argument("output pointers must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* opt = try_read_opt<Scalar>(slot)) {
            *out_has_value = opt->has_value() ? 1 : 0;
            if (opt->has_value()) *out_val = to_c_scalar(**opt);
            return TP_OK;
        }
        if (auto* v = try_read<Scalar>(slot)) {
            *out_has_value = 1;
            *out_val = to_c_scalar(*v);
            return TP_OK;
        }
        if (!slot.has_value()) { *out_has_value = 0; return TP_OK; }
        throw std::invalid_argument("boxed stack slot does not hold an optional Scalar");
    });
}

TP_Status tp_stable_stack_get_dtype(TP_BoxedStack stack, size_t index, TP_DType* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_val) throw std::invalid_argument("out_val must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* v = try_read<DType>(slot)) { *out_val = to_c_dtype(*v); return TP_OK; }
        if (auto* opt = try_read_opt<DType>(slot); opt && opt->has_value()) {
            *out_val = to_c_dtype(**opt);
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold a DType");
    });
}

TP_Status tp_stable_stack_get_opt_dtype(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_DType* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_has_value || !out_val) throw std::invalid_argument("output pointers must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* opt = try_read_opt<DType>(slot)) {
            *out_has_value = opt->has_value() ? 1 : 0;
            if (opt->has_value()) *out_val = to_c_dtype(**opt);
            return TP_OK;
        }
        if (auto* v = try_read<DType>(slot)) {
            *out_has_value = 1;
            *out_val = to_c_dtype(*v);
            return TP_OK;
        }
        if (!slot.has_value()) { *out_has_value = 0; return TP_OK; }
        throw std::invalid_argument("boxed stack slot does not hold an optional DType");
    });
}

TP_Status tp_stable_stack_get_device(TP_BoxedStack stack, size_t index, TP_Device* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_val) throw std::invalid_argument("out_val must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* v = try_read<Device>(slot)) { *out_val = to_c_device(*v); return TP_OK; }
        if (auto* opt = try_read_opt<Device>(slot); opt && opt->has_value()) {
            *out_val = to_c_device(**opt);
            return TP_OK;
        }
        throw std::invalid_argument("boxed stack slot does not hold a Device");
    });
}

TP_Status tp_stable_stack_get_opt_device(
    TP_BoxedStack stack, size_t index, int32_t* out_has_value, TP_Device* out_val) {
    return run_guarded([&]() -> TP_Status {
        if (!out_has_value || !out_val) throw std::invalid_argument("output pointers must not be null");
        const auto& slot = require_slot(stack, index);
        if (auto* opt = try_read_opt<Device>(slot)) {
            *out_has_value = opt->has_value() ? 1 : 0;
            if (opt->has_value()) *out_val = to_c_device(**opt);
            return TP_OK;
        }
        if (auto* v = try_read<Device>(slot)) {
            *out_has_value = 1;
            *out_val = to_c_device(*v);
            return TP_OK;
        }
        if (!slot.has_value()) { *out_has_value = 0; return TP_OK; }
        throw std::invalid_argument("boxed stack slot does not hold an optional Device");
    });
}

TP_Status tp_stable_stack_get_string(
    TP_BoxedStack stack, size_t index, char* out_buf, size_t buf_size, size_t* out_len) {
    return run_guarded([&]() -> TP_Status {
        const auto& slot = require_slot(stack, index);
        if (auto* v = try_read<std::string>(slot)) {
            return copy_string_out(*v, out_buf, buf_size, out_len);
        }
        if (auto* opt = try_read_opt<std::string>(slot); opt && opt->has_value()) {
            return copy_string_out(**opt, out_buf, buf_size, out_len);
        }
        throw std::invalid_argument("boxed stack slot does not hold a string");
    });
}

TP_Status tp_stable_stack_get_int64_list(
    TP_BoxedStack stack, size_t index, int64_t* out_vals, size_t max_len, size_t* out_len) {
    return run_guarded([&]() -> TP_Status {
        const auto& slot = require_slot(stack, index);
        const auto* vec = try_read<std::vector<int64_t>>(slot);
        if (!vec) throw std::invalid_argument("boxed stack slot does not hold an int64 list");
        if (out_len) *out_len = vec->size();
        if (!out_vals) return TP_OK;
        if (max_len < vec->size()) {
            set_last_error_msg("int64 list buffer too small");
            return TP_ERR_BUFFER_TOO_SMALL;
        }
        for (size_t i = 0; i < vec->size(); ++i) out_vals[i] = (*vec)[i];
        return TP_OK;
    });
}

TP_Status tp_stable_stack_get_tensor_list(
    TP_BoxedStack stack, size_t index, TP_Tensor* out_tensors, size_t max_len, size_t* out_len) {
    return run_guarded([&]() -> TP_Status {
        const auto& slot = require_slot(stack, index);
        const auto* vec = try_read<std::vector<Tensor>>(slot);
        if (!vec) throw std::invalid_argument("boxed stack slot does not hold a Tensor list");
        if (out_len) *out_len = vec->size();
        if (!out_tensors) return TP_OK;
        if (max_len < vec->size()) {
            set_last_error_msg("tensor list buffer too small");
            return TP_ERR_BUFFER_TOO_SMALL;
        }
        size_t created = 0;
        try {
            for (; created < vec->size(); ++created) {
                out_tensors[created] = new TP_TensorOpaque{(*vec)[created]};
            }
        } catch (...) {
            for (size_t j = 0; j < created; ++j) delete out_tensors[j];
            throw;
        }
        return TP_OK;
    });
}

/* Stack writers */

TP_Status tp_stable_stack_push_tensor(TP_BoxedStack stack, TP_Tensor tensor) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(require_tensor(tensor));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_tensor_mut(TP_BoxedStack stack, TP_Tensor tensor) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(std::ref(require_tensor(tensor)));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_opt_tensor(
    TP_BoxedStack stack, int32_t has_value, TP_Tensor tensor_or_null) {
    return run_guarded([&]() -> TP_Status {
        auto& s = require_stack(stack);
        if (has_value) {
            s.emplace_back(std::optional<Tensor>(require_tensor(tensor_or_null)));
        } else {
            s.emplace_back(std::optional<Tensor>(std::nullopt));
        }
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_int64(TP_BoxedStack stack, int64_t val) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(val);
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_opt_int64(TP_BoxedStack stack, int32_t has_value, int64_t val) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(
            has_value ? std::optional<int64_t>(val) : std::optional<int64_t>(std::nullopt));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_double(TP_BoxedStack stack, double val) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(val);
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_opt_double(TP_BoxedStack stack, int32_t has_value, double val) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(
            has_value ? std::optional<double>(val) : std::optional<double>(std::nullopt));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_bool(TP_BoxedStack stack, int32_t val) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(val != 0);
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_opt_bool(TP_BoxedStack stack, int32_t has_value, int32_t val) {
    return run_guarded([&]() -> TP_Status {
        require_stack(stack).emplace_back(
            has_value ? std::optional<bool>(val != 0) : std::optional<bool>(std::nullopt));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_scalar(TP_BoxedStack stack, TP_Scalar val) {
    return run_guarded([&]() -> TP_Status {
        Scalar sc;
        if (!to_cpp_scalar(val, sc)) throw std::invalid_argument("invalid TP_Scalar");
        require_stack(stack).emplace_back(std::move(sc));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_opt_scalar(TP_BoxedStack stack, int32_t has_value, TP_Scalar val) {
    return run_guarded([&]() -> TP_Status {
        if (has_value) {
            Scalar sc;
            if (!to_cpp_scalar(val, sc)) throw std::invalid_argument("invalid TP_Scalar");
            require_stack(stack).emplace_back(std::optional<Scalar>(std::move(sc)));
        } else {
            require_stack(stack).emplace_back(std::optional<Scalar>(std::nullopt));
        }
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_dtype(TP_BoxedStack stack, TP_DType val) {
    return run_guarded([&]() -> TP_Status {
        DType dt{};
        if (!to_cpp_dtype(val, dt)) throw std::invalid_argument("invalid TP_DType");
        require_stack(stack).emplace_back(dt);
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_opt_dtype(TP_BoxedStack stack, int32_t has_value, TP_DType val) {
    return run_guarded([&]() -> TP_Status {
        if (has_value) {
            DType dt{};
            if (!to_cpp_dtype(val, dt)) throw std::invalid_argument("invalid TP_DType");
            require_stack(stack).emplace_back(std::optional<DType>(dt));
        } else {
            require_stack(stack).emplace_back(std::optional<DType>(std::nullopt));
        }
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_device(TP_BoxedStack stack, TP_Device val) {
    return run_guarded([&]() -> TP_Status {
        Device dev{};
        if (!to_cpp_device(val, dev)) throw std::invalid_argument("invalid TP_Device");
        require_stack(stack).emplace_back(dev);
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_opt_device(TP_BoxedStack stack, int32_t has_value, TP_Device val) {
    return run_guarded([&]() -> TP_Status {
        if (has_value) {
            Device dev{};
            if (!to_cpp_device(val, dev)) throw std::invalid_argument("invalid TP_Device");
            require_stack(stack).emplace_back(std::optional<Device>(dev));
        } else {
            require_stack(stack).emplace_back(std::optional<Device>(std::nullopt));
        }
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_string(TP_BoxedStack stack, const char* str) {
    return run_guarded([&]() -> TP_Status {
        if (!str) throw std::invalid_argument("str must not be null");
        require_stack(stack).emplace_back(std::string(str));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_int64_list(TP_BoxedStack stack, const int64_t* vals, size_t len) {
    return run_guarded([&]() -> TP_Status {
        if (len > 0 && !vals) throw std::invalid_argument("vals must not be null when len > 0");
        std::vector<int64_t> vec(vals, vals + len);
        require_stack(stack).emplace_back(std::move(vec));
        return TP_OK;
    });
}

TP_Status tp_stable_stack_push_tensor_list(
    TP_BoxedStack stack, const TP_Tensor* tensors, size_t len) {
    return run_guarded([&]() -> TP_Status {
        if (len > 0 && !tensors) throw std::invalid_argument("tensors must not be null when len > 0");
        std::vector<Tensor> vec;
        vec.reserve(len);
        for (size_t i = 0; i < len; ++i) vec.push_back(require_tensor(tensors[i]));
        require_stack(stack).emplace_back(std::move(vec));
        return TP_OK;
    });
}

/* -------------------------------------------------------------------------
 * Dispatcher & Host Fallback
 * ------------------------------------------------------------------------- */

TP_Status tp_stable_find_op(const char* op_name, TP_OpHandle* out_handle) {
    return run_guarded([&]() -> TP_Status {
        if (!op_name || op_name[0] == '\0') {
            throw std::invalid_argument("op_name must be a non-empty string");
        }
        if (!out_handle) throw std::invalid_argument("out_handle must not be null");
        std::lock_guard<std::mutex> lock(adapters().mutex);
        auto& slot = adapters().op_handles[op_name];
        if (!slot) {
            slot = std::make_unique<TP_OpHandleOpaque>(
                TP_OpHandleOpaque{Dispatcher::singleton().findHandle(op_name)});
        }
        *out_handle = slot.get();
        return TP_OK;
    });
}

TP_Status tp_stable_op_name(TP_OpHandle handle, const char** out_name) {
    return run_guarded([&]() -> TP_Status {
        if (!handle || !out_name) throw std::invalid_argument("handle and out_name must not be null");
        *out_name = handle->handle.name();
        return TP_OK;
    });
}

TP_Status tp_stable_has_kernel(const char* op_name, TP_DispatchKey key, int32_t* out_has_kernel) {
    return run_guarded([&]() -> TP_Status {
        if (!op_name || !out_has_kernel) {
            throw std::invalid_argument("op_name and out_has_kernel must not be null");
        }
        DispatchKey cpp_key{};
        if (!to_cpp_dispatch_key(key, cpp_key)) {
            throw std::invalid_argument("invalid TP_DispatchKey");
        }
        *out_has_kernel = Dispatcher::singleton().has_kernel(op_name, cpp_key) ? 1 : 0;
        return TP_OK;
    });
}

TP_Status tp_stable_register_boxed_kernel(
    const char* op_name, TP_DispatchKey key, TP_BoxedKernelFn kernel, void* user_data) {
    return run_guarded([&]() -> TP_Status {
        if (!op_name || op_name[0] == '\0') {
            throw std::invalid_argument("op_name must be a non-empty string");
        }
        if (!kernel) {
            throw std::invalid_argument("kernel callback must not be null");
        }
        DispatchKey cpp_key{};
        if (!to_cpp_dispatch_key(key, cpp_key)) {
            throw std::invalid_argument("invalid TP_DispatchKey");
        }
        {
            auto& reg = kernel_registry();
            std::unique_lock<std::shared_mutex> lock(reg.mutex);
            reg.kernels[op_name][dispatchKeyIndex(cpp_key)] = StableKernelEntry{kernel, user_data};
        }
        Dispatcher::singleton().registerBoxedKernel(op_name, cpp_key, &stable_boxed_trampoline);
        return TP_OK;
    });
}

TP_Status tp_stable_set_boxed_fallback(
    TP_DispatchKey backend, TP_BoxedKernelFn kernel, void* user_data) {
    return run_guarded([&]() -> TP_Status {
        DispatchKey cpp_key{};
        if (!to_cpp_dispatch_key(backend, cpp_key) || !is_backend_key(cpp_key)) {
            throw std::invalid_argument("backend must be a valid backend TP_DispatchKey");
        }
        {
            auto& reg = kernel_registry();
            std::unique_lock<std::shared_mutex> lock(reg.mutex);
            reg.fallbacks[dispatchKeyIndex(cpp_key)] = StableKernelEntry{kernel, user_data};
        }
        Dispatcher::singleton().setBoxedFallback(
            cpp_key, kernel ? &stable_boxed_fallback_trampoline : nullptr);
        return TP_OK;
    });
}

TP_Status tp_stable_call_boxed(
    TP_OpHandle handle, TP_DispatchKey key, TP_BoxedStack stack, uint32_t flags) {
    return run_guarded([&]() -> TP_Status {
        if (!handle) throw std::invalid_argument("TP_OpHandle must not be null");
        DispatchKey cpp_key{};
        if (!to_cpp_dispatch_key(key, cpp_key)) {
            throw std::invalid_argument("invalid TP_DispatchKey");
        }
        auto& s = require_stack(stack);
        DispatchKeySet excluded;
        if (flags & TP_CALL_EXCLUDE_AUTOGRAD) excluded |= DispatchKeySet::autograd_keys();
        if (flags & TP_CALL_EXCLUDE_AUTOCAST) excluded |= DispatchKeySet::autocast_keys();
        if (flags & TP_CALL_EXCLUDE_VMAP) excluded |= DispatchKeySet::vmap_keys();
        if (!excluded.empty()) {
            impl::ExcludeDispatchKeyGuard guard(excluded);
            Dispatcher::singleton().callBoxedForDispatchKey(handle->handle, cpp_key, s);
        } else {
            Dispatcher::singleton().callBoxedForDispatchKey(handle->handle, cpp_key, s);
        }
        return TP_OK;
    });
}

TP_Status tp_stable_register_host_fallbacks(TP_DispatchKey backend, int32_t* out_count) {
    return run_guarded([&]() -> TP_Status {
        DispatchKey cpp_key{};
        if (!to_cpp_dispatch_key(backend, cpp_key) || !is_backend_key(cpp_key)) {
            throw std::invalid_argument("backend must be a valid backend TP_DispatchKey");
        }
        const int count = cpu_fallback::register_host_fallbacks(cpp_key);
        if (out_count) *out_count = static_cast<int32_t>(count);
        return TP_OK;
    });
}

} // extern "C"
