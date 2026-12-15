#ifndef TENSORPLAY_STABLE_CPP_API_H
#define TENSORPLAY_STABLE_CPP_API_H

/*
 * Header-only C++17 convenience layer over TensorPlay's Stable C ABI.
 *
 * This header intentionally includes ONLY <tensorplay/stable/c_api.h> and
 * standard C++ library headers.  No internal p10 header or C++ ABI layout
 * crosses the shared-library boundary, so plugins compiled with a different
 * C++ standard, compiler version, or STL implementation remain binary
 * compatible with libp10.
 */

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tensorplay/stable/c_api.h>

namespace tensorplay {
namespace stable {

class Error : public std::runtime_error {
public:
    Error(TP_Status code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    TP_Status status() const noexcept { return code_; }

private:
    TP_Status code_;
};

inline void check(TP_Status status) {
    if (status == TP_OK) return;
    const char* msg = tp_stable_last_error();
    throw Error(status, (msg && msg[0] != '\0') ? msg : "TensorPlay stable ABI error");
}

inline std::pair<uint32_t, uint32_t> abi_version() {
    uint32_t major = 0, minor = 0;
    check(tp_stable_abi_version(&major, &minor));
    return {major, minor};
}

inline size_t dtype_itemsize(TP_DType dtype) {
    size_t size = 0;
    check(tp_stable_dtype_itemsize(dtype, &size));
    return size;
}

inline TP_Device make_device(TP_DeviceType type, int64_t index = -1) noexcept {
    TP_Device d{};
    d.type = type;
    d.index = index;
    return d;
}

inline TP_Scalar make_scalar_bool(bool v) noexcept {
    TP_Scalar s{};
    s.tag = TP_SCALAR_BOOL;
    s.value.i = v ? 1 : 0;
    return s;
}

inline TP_Scalar make_scalar_int64(int64_t v) noexcept {
    TP_Scalar s{};
    s.tag = TP_SCALAR_INT64;
    s.value.i = v;
    return s;
}

inline TP_Scalar make_scalar_double(double v) noexcept {
    TP_Scalar s{};
    s.tag = TP_SCALAR_FLOAT64;
    s.value.f = v;
    return s;
}

inline double scalar_to_double(const TP_Scalar& s) {
    switch (s.tag) {
        case TP_SCALAR_FLOAT64: return s.value.f;
        case TP_SCALAR_INT64: return static_cast<double>(s.value.i);
        case TP_SCALAR_UINT64: return static_cast<double>(s.value.u);
        case TP_SCALAR_BOOL: return s.value.i ? 1.0 : 0.0;
        default:
            throw Error(TP_ERR_TYPE, "cannot convert scalar to double");
    }
}

class Storage {
public:
    Storage() noexcept = default;
    explicit Storage(TP_Storage raw) noexcept : raw_(raw) {}

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    Storage(Storage&& other) noexcept : raw_(other.raw_) { other.raw_ = nullptr; }
    Storage& operator=(Storage&& other) noexcept {
        if (this != &other) {
            reset();
            raw_ = other.raw_;
            other.raw_ = nullptr;
        }
        return *this;
    }

    ~Storage() { reset(); }

    void reset() noexcept {
        if (raw_) {
            tp_stable_storage_destroy(raw_);
            raw_ = nullptr;
        }
    }

    static Storage allocate(size_t nbytes, TP_Device device) {
        TP_Storage raw = nullptr;
        check(tp_stable_storage_create_allocated(nbytes, device, &raw));
        return Storage(raw);
    }

    static Storage from_external(
        void* data, void* ctx, TP_DeleterFn deleter, size_t nbytes, TP_Device device) {
        TP_Storage raw = nullptr;
        check(tp_stable_storage_create_from_external(data, ctx, deleter, nbytes, device, &raw));
        return Storage(raw);
    }

    TP_Storage raw() const noexcept { return raw_; }
    explicit operator bool() const noexcept { return raw_ != nullptr; }

    void* data() const {
        void* ptr = nullptr;
        check(tp_stable_storage_data(raw_, &ptr));
        return ptr;
    }

    size_t nbytes() const {
        size_t n = 0;
        check(tp_stable_storage_nbytes(raw_, &n));
        return n;
    }

    TP_Device device() const {
        TP_Device d{};
        check(tp_stable_storage_device(raw_, &d));
        return d;
    }

private:
    TP_Storage raw_ = nullptr;
};

class Tensor {
public:
    Tensor() noexcept = default;
    explicit Tensor(TP_Tensor raw) noexcept : raw_(raw) {}

    Tensor(const Tensor& other) {
        if (other.raw_) {
            check(tp_stable_tensor_retain(other.raw_, &raw_));
        }
    }

    Tensor& operator=(const Tensor& other) {
        if (this != &other) {
            TP_Tensor retained = nullptr;
            if (other.raw_) {
                check(tp_stable_tensor_retain(other.raw_, &retained));
            }
            reset();
            raw_ = retained;
        }
        return *this;
    }

    Tensor(Tensor&& other) noexcept : raw_(other.raw_) { other.raw_ = nullptr; }
    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            reset();
            raw_ = other.raw_;
            other.raw_ = nullptr;
        }
        return *this;
    }

    ~Tensor() { reset(); }

    void reset() noexcept {
        if (raw_) {
            tp_stable_tensor_destroy(raw_);
            raw_ = nullptr;
        }
    }

    static Tensor empty(const std::vector<int64_t>& sizes, TP_DType dtype, TP_Device device) {
        TP_Tensor raw = nullptr;
        check(tp_stable_tensor_empty(sizes.data(), sizes.size(), dtype, device, &raw));
        return Tensor(raw);
    }

    static Tensor from_storage(
        const Storage& storage,
        const std::vector<int64_t>& sizes,
        TP_DType dtype,
        int64_t storage_offset = 0) {
        TP_Tensor raw = nullptr;
        check(tp_stable_tensor_create_from_storage(
            storage.raw(), sizes.data(), sizes.size(), nullptr, dtype, storage_offset, &raw));
        return Tensor(raw);
    }

    static Tensor from_storage(
        const Storage& storage,
        const std::vector<int64_t>& sizes,
        const std::vector<int64_t>& strides,
        TP_DType dtype,
        int64_t storage_offset = 0) {
        TP_Tensor raw = nullptr;
        check(tp_stable_tensor_create_from_storage(
            storage.raw(), sizes.data(), sizes.size(), strides.data(), dtype, storage_offset, &raw));
        return Tensor(raw);
    }

    TP_Tensor raw() const noexcept { return raw_; }
    explicit operator bool() const noexcept { return defined(); }

    bool defined() const {
        if (!raw_) return false;
        int32_t d = 0;
        check(tp_stable_tensor_defined(raw_, &d));
        return d != 0;
    }

    int64_t ndim() const {
        int64_t n = 0;
        check(tp_stable_tensor_ndim(raw_, &n));
        return n;
    }

    std::vector<int64_t> sizes() const {
        size_t n = 0;
        check(tp_stable_tensor_sizes(raw_, nullptr, 0, &n));
        std::vector<int64_t> out(n);
        if (n > 0) check(tp_stable_tensor_sizes(raw_, out.data(), n, &n));
        return out;
    }

    std::vector<int64_t> strides() const {
        size_t n = 0;
        check(tp_stable_tensor_strides(raw_, nullptr, 0, &n));
        std::vector<int64_t> out(n);
        if (n > 0) check(tp_stable_tensor_strides(raw_, out.data(), n, &n));
        return out;
    }

    int64_t numel() const {
        int64_t n = 0;
        check(tp_stable_tensor_numel(raw_, &n));
        return n;
    }

    TP_DType dtype() const {
        TP_DType dt = TP_DTYPE_UNDEFINED;
        check(tp_stable_tensor_dtype(raw_, &dt));
        return dt;
    }

    TP_Device device() const {
        TP_Device d{};
        check(tp_stable_tensor_device(raw_, &d));
        return d;
    }

    int64_t storage_offset() const {
        int64_t off = 0;
        check(tp_stable_tensor_storage_offset(raw_, &off));
        return off;
    }

    void* data_ptr() const {
        void* p = nullptr;
        check(tp_stable_tensor_data_ptr(raw_, &p));
        return p;
    }

    template <typename T>
    T* data_ptr() const {
        return static_cast<T*>(data_ptr());
    }

    void* storage_data_ptr() const {
        void* p = nullptr;
        check(tp_stable_tensor_storage_data_ptr(raw_, &p));
        return p;
    }

    size_t storage_nbytes() const {
        size_t n = 0;
        check(tp_stable_tensor_storage_nbytes(raw_, &n));
        return n;
    }

    bool is_contiguous() const {
        int32_t c = 0;
        check(tp_stable_tensor_is_contiguous(raw_, &c));
        return c != 0;
    }

    TP_Scalar item() const {
        TP_Scalar s{};
        check(tp_stable_tensor_item(raw_, &s));
        return s;
    }

private:
    TP_Tensor raw_ = nullptr;
};

class BoxedStackView {
public:
    explicit BoxedStackView(TP_BoxedStack raw) noexcept : raw_(raw) {}

    TP_BoxedStack raw() const noexcept { return raw_; }

    size_t size() const {
        size_t n = 0;
        check(tp_stable_stack_size(raw_, &n));
        return n;
    }

    void clear() { check(tp_stable_stack_clear(raw_)); }

    TP_ValueKind kind(size_t index) const {
        TP_ValueKind k = TP_VAL_UNKNOWN;
        check(tp_stable_stack_arg_kind(raw_, index, &k));
        return k;
    }

    bool is_none(size_t index) const {
        int32_t n = 0;
        check(tp_stable_stack_is_none(raw_, index, &n));
        return n != 0;
    }

    void return_input(size_t input_index) {
        check(tp_stable_stack_return_input(raw_, input_index));
    }

    Tensor get_tensor(size_t index) const {
        TP_Tensor t = nullptr;
        check(tp_stable_stack_get_tensor(raw_, index, &t));
        return Tensor(t);
    }

    std::optional<Tensor> get_opt_tensor(size_t index) const {
        int32_t has = 0;
        TP_Tensor t = nullptr;
        check(tp_stable_stack_get_opt_tensor(raw_, index, &has, &t));
        if (!has) return std::nullopt;
        return Tensor(t);
    }

    int64_t get_int64(size_t index) const {
        int64_t v = 0;
        check(tp_stable_stack_get_int64(raw_, index, &v));
        return v;
    }

    std::optional<int64_t> get_opt_int64(size_t index) const {
        int32_t has = 0;
        int64_t v = 0;
        check(tp_stable_stack_get_opt_int64(raw_, index, &has, &v));
        if (!has) return std::nullopt;
        return v;
    }

    double get_double(size_t index) const {
        double v = 0.0;
        check(tp_stable_stack_get_double(raw_, index, &v));
        return v;
    }

    std::optional<double> get_opt_double(size_t index) const {
        int32_t has = 0;
        double v = 0.0;
        check(tp_stable_stack_get_opt_double(raw_, index, &has, &v));
        if (!has) return std::nullopt;
        return v;
    }

    bool get_bool(size_t index) const {
        int32_t v = 0;
        check(tp_stable_stack_get_bool(raw_, index, &v));
        return v != 0;
    }

    std::optional<bool> get_opt_bool(size_t index) const {
        int32_t has = 0;
        int32_t v = 0;
        check(tp_stable_stack_get_opt_bool(raw_, index, &has, &v));
        if (!has) return std::nullopt;
        return v != 0;
    }

    TP_Scalar get_scalar(size_t index) const {
        TP_Scalar v{};
        check(tp_stable_stack_get_scalar(raw_, index, &v));
        return v;
    }

    std::optional<TP_Scalar> get_opt_scalar(size_t index) const {
        int32_t has = 0;
        TP_Scalar v{};
        check(tp_stable_stack_get_opt_scalar(raw_, index, &has, &v));
        if (!has) return std::nullopt;
        return v;
    }

    TP_DType get_dtype(size_t index) const {
        TP_DType v = TP_DTYPE_UNDEFINED;
        check(tp_stable_stack_get_dtype(raw_, index, &v));
        return v;
    }

    std::optional<TP_DType> get_opt_dtype(size_t index) const {
        int32_t has = 0;
        TP_DType v = TP_DTYPE_UNDEFINED;
        check(tp_stable_stack_get_opt_dtype(raw_, index, &has, &v));
        if (!has) return std::nullopt;
        return v;
    }

    TP_Device get_device(size_t index) const {
        TP_Device v{};
        check(tp_stable_stack_get_device(raw_, index, &v));
        return v;
    }

    std::optional<TP_Device> get_opt_device(size_t index) const {
        int32_t has = 0;
        TP_Device v{};
        check(tp_stable_stack_get_opt_device(raw_, index, &has, &v));
        if (!has) return std::nullopt;
        return v;
    }

    std::string get_string(size_t index) const {
        size_t len = 0;
        check(tp_stable_stack_get_string(raw_, index, nullptr, 0, &len));
        std::string out(len, '\0');
        if (len > 0) check(tp_stable_stack_get_string(raw_, index, &out[0], len + 1, &len));
        return out;
    }

    std::vector<int64_t> get_int64_list(size_t index) const {
        size_t len = 0;
        check(tp_stable_stack_get_int64_list(raw_, index, nullptr, 0, &len));
        std::vector<int64_t> out(len);
        if (len > 0) check(tp_stable_stack_get_int64_list(raw_, index, out.data(), len, &len));
        return out;
    }

    std::vector<Tensor> get_tensor_list(size_t index) const {
        size_t len = 0;
        check(tp_stable_stack_get_tensor_list(raw_, index, nullptr, 0, &len));
        std::vector<TP_Tensor> raws(len, nullptr);
        if (len > 0) check(tp_stable_stack_get_tensor_list(raw_, index, raws.data(), len, &len));
        std::vector<Tensor> out;
        out.reserve(len);
        for (TP_Tensor t : raws) out.emplace_back(t);
        return out;
    }

    void push_tensor(const Tensor& t) { check(tp_stable_stack_push_tensor(raw_, t.raw())); }
    void push_tensor_mut(Tensor& t) { check(tp_stable_stack_push_tensor_mut(raw_, t.raw())); }
    void push_opt_tensor(const std::optional<Tensor>& t) {
        check(tp_stable_stack_push_opt_tensor(raw_, t ? 1 : 0, t ? t->raw() : nullptr));
    }
    void push_int64(int64_t v) { check(tp_stable_stack_push_int64(raw_, v)); }
    void push_opt_int64(std::optional<int64_t> v) {
        check(tp_stable_stack_push_opt_int64(raw_, v ? 1 : 0, v.value_or(0)));
    }
    void push_double(double v) { check(tp_stable_stack_push_double(raw_, v)); }
    void push_opt_double(std::optional<double> v) {
        check(tp_stable_stack_push_opt_double(raw_, v ? 1 : 0, v.value_or(0.0)));
    }
    void push_bool(bool v) { check(tp_stable_stack_push_bool(raw_, v ? 1 : 0)); }
    void push_opt_bool(std::optional<bool> v) {
        check(tp_stable_stack_push_opt_bool(raw_, v ? 1 : 0, v.value_or(false) ? 1 : 0));
    }
    void push_scalar(TP_Scalar v) { check(tp_stable_stack_push_scalar(raw_, v)); }
    void push_opt_scalar(std::optional<TP_Scalar> v) {
        TP_Scalar empty{};
        check(tp_stable_stack_push_opt_scalar(raw_, v ? 1 : 0, v.value_or(empty)));
    }
    void push_dtype(TP_DType v) { check(tp_stable_stack_push_dtype(raw_, v)); }
    void push_opt_dtype(std::optional<TP_DType> v) {
        check(tp_stable_stack_push_opt_dtype(raw_, v ? 1 : 0, v.value_or(TP_DTYPE_UNDEFINED)));
    }
    void push_device(TP_Device v) { check(tp_stable_stack_push_device(raw_, v)); }
    void push_opt_device(std::optional<TP_Device> v) {
        TP_Device empty = make_device(TP_DEVICE_CPU, -1);
        check(tp_stable_stack_push_opt_device(raw_, v ? 1 : 0, v.value_or(empty)));
    }
    void push_string(const std::string& v) { check(tp_stable_stack_push_string(raw_, v.c_str())); }
    void push_int64_list(const std::vector<int64_t>& v) {
        check(tp_stable_stack_push_int64_list(raw_, v.data(), v.size()));
    }
    void push_tensor_list(const std::vector<Tensor>& v) {
        std::vector<TP_Tensor> raws;
        raws.reserve(v.size());
        for (const auto& t : v) raws.push_back(t.raw());
        check(tp_stable_stack_push_tensor_list(raw_, raws.data(), raws.size()));
    }

protected:
    TP_BoxedStack raw_ = nullptr;
};

class BoxedStack : public BoxedStackView {
public:
    BoxedStack() : BoxedStackView(nullptr) {
        check(tp_stable_stack_create(&raw_));
    }

    BoxedStack(const BoxedStack&) = delete;
    BoxedStack& operator=(const BoxedStack&) = delete;

    BoxedStack(BoxedStack&& other) noexcept : BoxedStackView(other.raw_) {
        other.raw_ = nullptr;
    }

    BoxedStack& operator=(BoxedStack&& other) noexcept {
        if (this != &other) {
            if (raw_) tp_stable_stack_destroy(raw_);
            raw_ = other.raw_;
            other.raw_ = nullptr;
        }
        return *this;
    }

    ~BoxedStack() {
        if (raw_) {
            tp_stable_stack_destroy(raw_);
            raw_ = nullptr;
        }
    }
};

class OpHandle {
public:
    OpHandle() noexcept = default;
    explicit OpHandle(TP_OpHandle raw) noexcept : raw_(raw) {}

    static OpHandle find(const char* op_name) {
        TP_OpHandle h = nullptr;
        check(tp_stable_find_op(op_name, &h));
        return OpHandle(h);
    }

    TP_OpHandle raw() const noexcept { return raw_; }

    const char* name() const {
        const char* n = nullptr;
        check(tp_stable_op_name(raw_, &n));
        return n;
    }

    void call_boxed(
        TP_DispatchKey key,
        BoxedStackView& stack,
        uint32_t flags = TP_CALL_DEFAULT) const {
        check(tp_stable_call_boxed(raw_, key, stack.raw(), flags));
    }

private:
    TP_OpHandle raw_ = nullptr;
};

/* Adapt a C++ kernel `void fn(const char* op_name, TP_DispatchKey key, BoxedStackView& stack)`
 * into a C ABI callback that translates any C++ exception into TP_Status + tp_stable_set_error. */
template <void (*Kernel)(const char*, TP_DispatchKey, BoxedStackView&)>
inline TP_Status kernel_trampoline(
    void*, const char* op_name, TP_DispatchKey key, TP_BoxedStack raw_stack) noexcept {
    try {
        BoxedStackView stack(raw_stack);
        Kernel(op_name, key, stack);
        return TP_OK;
    } catch (const Error& e) {
        tp_stable_set_error(e.status(), e.what());
        return e.status();
    } catch (const std::invalid_argument& e) {
        tp_stable_set_error(TP_ERR_INVALID_ARGUMENT, e.what());
        return TP_ERR_INVALID_ARGUMENT;
    } catch (const std::bad_alloc& e) {
        tp_stable_set_error(TP_ERR_OUT_OF_MEMORY, e.what());
        return TP_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown C++ exception in stable ABI kernel");
        return TP_ERR_UNKNOWN;
    }
}

template <void (*Kernel)(const char*, TP_DispatchKey, BoxedStackView&)>
inline void register_boxed_kernel(const char* op_name, TP_DispatchKey key) {
    check(tp_stable_register_boxed_kernel(
        op_name, key, &kernel_trampoline<Kernel>, nullptr));
}

template <void (*Fallback)(const char*, TP_DispatchKey, BoxedStackView&)>
inline void set_boxed_fallback(TP_DispatchKey backend) {
    check(tp_stable_set_boxed_fallback(
        backend, &kernel_trampoline<Fallback>, nullptr));
}

inline int32_t register_host_fallbacks(TP_DispatchKey backend) {
    int32_t count = 0;
    check(tp_stable_register_host_fallbacks(backend, &count));
    return count;
}

inline void register_privateuse1_backend(const char* name) {
    check(tp_stable_register_privateuse1_backend(name));
}

inline std::string get_privateuse1_backend() {
    size_t len = 0;
    check(tp_stable_get_privateuse1_backend(nullptr, 0, &len));
    std::string out(len, '\0');
    if (len > 0) check(tp_stable_get_privateuse1_backend(&out[0], len + 1, &len));
    return out;
}

} /* namespace stable */
} /* namespace tensorplay */

#endif /* TENSORPLAY_STABLE_CPP_API_H */
