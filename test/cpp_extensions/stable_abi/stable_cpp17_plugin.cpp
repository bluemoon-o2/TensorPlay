/*
 * Out-of-tree C++17 TensorPlay backend ("stablecpp") built strictly against
 * the header-only C++ Stable ABI wrapper (<tensorplay/stable/cpp_api.h>).
 *
 * Compiled with `-std=c++17` against a `-std=c++20` libp10.so with ZERO
 * internal p10 headers included and ZERO C++ symbol imports from libp10.so.
 */

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <tensorplay/stable/cpp_api.h>

namespace stablecpp {

namespace st = tensorplay::stable;

constexpr int64_t kDeviceCount = 2;
thread_local int64_t g_current_device = 0;
int64_t g_native_mul_calls = 0;
st::OpHandle g_copy_op;

void release_aligned(void* ctx) {
    std::free(ctx);
}

TP_Status allocate_bytes(
    void*, size_t nbytes, TP_Device device,
    void** out_ptr, void** out_ctx, TP_DeleterFn* out_deleter) {
    int64_t idx = device.index < 0 ? g_current_device : device.index;
    if (idx < 0 || idx >= kDeviceCount) {
        tp_stable_set_error(TP_ERR_INDEX, "stablecpp: device index out of range");
        return TP_ERR_INDEX;
    }
    if (nbytes == 0) {
        *out_ptr = nullptr;
        *out_ctx = nullptr;
        *out_deleter = nullptr;
        return TP_OK;
    }
    size_t aligned = ((nbytes + 63u) / 64u) * 64u;
    void* p = nullptr;
    if (posix_memalign(&p, 64u, aligned) != 0 || !p) {
        tp_stable_set_error(TP_ERR_OUT_OF_MEMORY, "stablecpp: out of memory");
        return TP_ERR_OUT_OF_MEMORY;
    }
    *out_ptr = p;
    *out_ctx = p;
    *out_deleter = &release_aligned;
    return TP_OK;
}

int32_t is_available(void*) { return 1; }
int64_t device_count(void*) { return kDeviceCount; }
int64_t current_device(void*) { return g_current_device; }

TP_Status set_device(void*, int64_t index) {
    if (index < 0 || index >= kDeviceCount) {
        tp_stable_set_error(TP_ERR_INDEX, "stablecpp: invalid device index");
        return TP_ERR_INDEX;
    }
    g_current_device = index;
    return TP_OK;
}

TP_Status copy_bytes(void*, void* dst, TP_Device, const void* src, TP_Device, size_t nbytes) {
    if (nbytes > 0) std::memcpy(dst, src, nbytes);
    return TP_OK;
}

TP_Status memory_info(void*, int64_t index, size_t* out_free, size_t* out_total) {
    if (index < 0 || index >= kDeviceCount) {
        tp_stable_set_error(TP_ERR_INDEX, "stablecpp: invalid device index");
        return TP_ERR_INDEX;
    }
    *out_free = size_t(1) << 30;
    *out_total = size_t(1) << 30;
    return TP_OK;
}

int32_t timer_current_device(void*) { return static_cast<int32_t>(g_current_device); }
void* timer_record(void*, int32_t) {
    return new uint64_t(static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()));
}
int32_t timer_elapsed_ms(void*, void* s, void* e, float* ms) {
    auto sv = *static_cast<uint64_t*>(s);
    auto ev = *static_cast<uint64_t*>(e);
    *ms = static_cast<float>(static_cast<double>(ev >= sv ? ev - sv : 0u) * 1e-6);
    return 1;
}
void timer_release(void*, void* ev) { delete static_cast<uint64_t*>(ev); }

st::Tensor host_alias(const st::Tensor& t) {
    st::Storage view = st::Storage::from_external(
        t.storage_data_ptr(), nullptr, nullptr, t.storage_nbytes(),
        st::make_device(TP_DEVICE_CPU, -1));
    return st::Tensor::from_storage(
        view, t.sizes(), t.strides(), t.dtype(), t.storage_offset());
}

void empty_common(
    st::BoxedStackView& stack, size_t size_idx, size_t dtype_idx, size_t dev_idx, size_t pin_idx) {
    auto sizes = stack.get_int64_list(size_idx);
    TP_DType dtype = stack.get_opt_dtype(dtype_idx).value_or(TP_DTYPE_FLOAT32);
    if (dtype == TP_DTYPE_UNDEFINED) dtype = TP_DTYPE_FLOAT32;
    auto opt_dev = stack.get_opt_device(dev_idx);
    int64_t idx = (opt_dev && opt_dev->index >= 0) ? opt_dev->index : g_current_device;
    if (stack.get_opt_bool(pin_idx).value_or(false)) {
        throw st::Error(TP_ERR_RUNTIME, "stablecpp tensors cannot be pinned");
    }
    st::Tensor out = st::Tensor::empty(sizes, dtype, st::make_device(TP_DEVICE_PRIVATEUSE1, idx));
    stack.clear();
    stack.push_tensor(out);
}

void empty_kernel(const char*, TP_DispatchKey, st::BoxedStackView& stack) {
    empty_common(stack, 0, 1, 2, 3);
}

void empty_mf_kernel(const char*, TP_DispatchKey, st::BoxedStackView& stack) {
    empty_common(stack, 0, 1, 3, 4);
}

void copy_kernel(const char*, TP_DispatchKey, st::BoxedStackView& stack) {
    st::Tensor self = stack.get_tensor(0);
    st::Tensor src = stack.get_tensor(1);
    if (self.numel() > 0) {
        st::Tensor dst_h = self.device().type == TP_DEVICE_PRIVATEUSE1 ? host_alias(self) : self;
        st::Tensor src_h = src.device().type == TP_DEVICE_PRIVATEUSE1 ? host_alias(src) : src;
        st::BoxedStack sub;
        sub.push_tensor_mut(dst_h);
        sub.push_tensor(src_h);
        sub.push_bool(false);
        g_copy_op.call_boxed(TP_DISPATCH_CPU, sub, TP_CALL_EXCLUDE_AUTOGRAD);
    }
    stack.return_input(0);
}

void item_kernel(const char*, TP_DispatchKey, st::BoxedStackView& stack) {
    st::Tensor host = host_alias(stack.get_tensor(0));
    TP_Scalar v = host.item();
    stack.clear();
    stack.push_scalar(v);
}

void mul_scalar_kernel(const char*, TP_DispatchKey, st::BoxedStackView& stack) {
    st::Tensor self = stack.get_tensor(0);
    double factor = st::scalar_to_double(stack.get_scalar(1));
    if (self.dtype() == TP_DTYPE_FLOAT32 && self.is_contiguous()) {
        st::Tensor out = st::Tensor::empty(self.sizes(), TP_DTYPE_FLOAT32, self.device());
        const float* in_ptr = self.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        const int64_t n = self.numel();
        const float f = static_cast<float>(factor);
        for (int64_t i = 0; i < n; ++i) out_ptr[i] = in_ptr[i] * f;
        ++g_native_mul_calls;
        stack.clear();
        stack.push_tensor(out);
        return;
    }
    st::Tensor hs = host_alias(self);
    st::BoxedStack sub;
    sub.push_tensor(hs);
    sub.push_scalar(st::make_scalar_double(factor));
    st::OpHandle::find("mul.Scalar").call_boxed(TP_DISPATCH_CPU, sub, TP_CALL_EXCLUDE_AUTOGRAD);
    st::Tensor hout = sub.get_tensor(0);
    st::Tensor dout = st::Tensor::empty(hout.sizes(), hout.dtype(), self.device());
    st::Tensor dalias = host_alias(dout);
    st::BoxedStack csub;
    csub.push_tensor_mut(dalias);
    csub.push_tensor(hout);
    csub.push_bool(false);
    g_copy_op.call_boxed(TP_DISPATCH_CPU, csub, TP_CALL_EXCLUDE_AUTOGRAD);
    stack.clear();
    stack.push_tensor(dout);
}

[[maybe_unused]] const bool kInit = []() {
    TP_AllocatorVTable alloc{};
    alloc.struct_size = sizeof(alloc);
    alloc.allocate = &allocate_bytes;
    st::check(tp_stable_set_allocator(TP_DEVICE_PRIVATEUSE1, &alloc, 0));

    TP_DeviceHooksVTable hooks{};
    hooks.struct_size = sizeof(hooks);
    hooks.is_available = &is_available;
    hooks.device_count = &device_count;
    hooks.current_device = &current_device;
    hooks.set_device = &set_device;
    hooks.copy_bytes = &copy_bytes;
    hooks.memory_info = &memory_info;
    st::check(tp_stable_register_privateuse1_hooks(&hooks));

    TP_DeviceTimerVTable timer{};
    timer.struct_size = sizeof(timer);
    timer.current_device = &timer_current_device;
    timer.record = &timer_record;
    timer.elapsed_ms = &timer_elapsed_ms;
    timer.release = &timer_release;
    st::check(tp_stable_register_privateuse1_timer_hooks(&timer));

    g_copy_op = st::OpHandle::find("copy_");
    st::register_boxed_kernel<&empty_kernel>("empty", TP_DISPATCH_PRIVATEUSE1);
    st::register_boxed_kernel<&empty_mf_kernel>("empty.memory_format", TP_DISPATCH_PRIVATEUSE1);
    st::register_boxed_kernel<&copy_kernel>("copy_", TP_DISPATCH_PRIVATEUSE1);
    st::register_boxed_kernel<&item_kernel>("item", TP_DISPATCH_PRIVATEUSE1);
    st::register_boxed_kernel<&mul_scalar_kernel>("mul.Scalar", TP_DISPATCH_PRIVATEUSE1);
    st::register_host_fallbacks(TP_DISPATCH_PRIVATEUSE1);
    return true;
}();

} // namespace stablecpp

extern "C" TP_STABLE_API int64_t stablecpp_native_mul_calls(void) {
    return stablecpp::g_native_mul_calls;
}
