// Tests for the versioned Stable C ABI (tensorplay/stable/c_api.h) and its
// header-only C++ convenience layer (tensorplay/stable/cpp_api.h).
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "Dispatcher.h"
#include "Exception.h"
#include "Tensor.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "tensorplay/stable/c_api.h"
#include "tensorplay/stable/cpp_api.h"

namespace {

struct DeleterCounter {
    std::atomic<int> calls{0};
    void* ptr = nullptr;
};

void counting_deleter(void* ctx) {
    auto* c = static_cast<DeleterCounter*>(ctx);
    c->calls.fetch_add(1, std::memory_order_relaxed);
    delete[] static_cast<float*>(c->ptr);
}

TEST(StableABITest, VersionAndDTypeItemsize) {
    uint32_t major = 0, minor = 0;
    ASSERT_EQ(tp_stable_abi_version(&major, &minor), TP_OK);
    EXPECT_EQ(major, TP_STABLE_ABI_VERSION_MAJOR);
    EXPECT_EQ(minor, TP_STABLE_ABI_VERSION_MINOR);

    size_t sz = 0;
    ASSERT_EQ(tp_stable_dtype_itemsize(TP_DTYPE_FLOAT32, &sz), TP_OK);
    EXPECT_EQ(sz, 4u);
    ASSERT_EQ(tp_stable_dtype_itemsize(TP_DTYPE_INT64, &sz), TP_OK);
    EXPECT_EQ(sz, 8u);
    ASSERT_EQ(tp_stable_dtype_itemsize(TP_DTYPE_FLOAT16, &sz), TP_OK);
    EXPECT_EQ(sz, 2u);
    ASSERT_EQ(tp_stable_dtype_itemsize(TP_DTYPE_FLOAT8_E4M3FN, &sz), TP_OK);
    EXPECT_EQ(sz, 1u);

    EXPECT_EQ(tp_stable_dtype_itemsize(static_cast<TP_DType>(9999), &sz), TP_ERR_INVALID_ARGUMENT);
    EXPECT_STRNE(tp_stable_last_error(), "");
}

TEST(StableABITest, StorageAndTensorLifecycleAndIntrospection) {
    DeleterCounter counter;
    float* buf = new float[12];
    for (int i = 0; i < 12; ++i) buf[i] = static_cast<float>(i * 2 + 1);
    counter.ptr = buf;

    TP_Device cpu{TP_DEVICE_CPU, -1};
    TP_Storage storage = nullptr;
    ASSERT_EQ(tp_stable_storage_create_from_external(
                  buf, &counter, &counting_deleter, 12 * sizeof(float), cpu, &storage),
              TP_OK);
    ASSERT_NE(storage, nullptr);

    void* sdata = nullptr;
    size_t snbytes = 0;
    TP_Device sdev{};
    ASSERT_EQ(tp_stable_storage_data(storage, &sdata), TP_OK);
    EXPECT_EQ(sdata, buf);
    ASSERT_EQ(tp_stable_storage_nbytes(storage, &snbytes), TP_OK);
    EXPECT_EQ(snbytes, 12 * sizeof(float));
    ASSERT_EQ(tp_stable_storage_device(storage, &sdev), TP_OK);
    EXPECT_EQ(sdev.type, TP_DEVICE_CPU);

    int64_t sizes[2] = {2, 3};
    int64_t strides[2] = {3, 1};
    TP_Tensor tensor = nullptr;
    ASSERT_EQ(tp_stable_tensor_create_from_storage(
                  storage, sizes, 2, strides, TP_DTYPE_FLOAT32, 2, &tensor),
              TP_OK);
    // Drop our explicit storage handle; tensor keeps storage alive.
    tp_stable_storage_destroy(storage);
    EXPECT_EQ(counter.calls.load(), 0);

    int32_t defined = 0;
    int64_t ndim = 0, numel = 0, offset = 0;
    TP_DType dtype = TP_DTYPE_UNDEFINED;
    TP_Device dev{};
    int32_t contig = 0;
    ASSERT_EQ(tp_stable_tensor_defined(tensor, &defined), TP_OK);
    EXPECT_EQ(defined, 1);
    ASSERT_EQ(tp_stable_tensor_ndim(tensor, &ndim), TP_OK);
    EXPECT_EQ(ndim, 2);
    ASSERT_EQ(tp_stable_tensor_numel(tensor, &numel), TP_OK);
    EXPECT_EQ(numel, 6);
    ASSERT_EQ(tp_stable_tensor_dtype(tensor, &dtype), TP_OK);
    EXPECT_EQ(dtype, TP_DTYPE_FLOAT32);
    ASSERT_EQ(tp_stable_tensor_device(tensor, &dev), TP_OK);
    EXPECT_EQ(dev.type, TP_DEVICE_CPU);
    ASSERT_EQ(tp_stable_tensor_storage_offset(tensor, &offset), TP_OK);
    EXPECT_EQ(offset, 2);
    ASSERT_EQ(tp_stable_tensor_is_contiguous(tensor, &contig), TP_OK);
    EXPECT_EQ(contig, 1);

    // Two-call sizing and buffer-too-small check.
    size_t got_ndim = 0;
    int64_t small_buf[1] = {0};
    EXPECT_EQ(tp_stable_tensor_sizes(tensor, small_buf, 1, &got_ndim), TP_ERR_BUFFER_TOO_SMALL);
    EXPECT_EQ(got_ndim, 2u);
    int64_t out_sizes[2] = {0, 0};
    int64_t out_strides[2] = {0, 0};
    ASSERT_EQ(tp_stable_tensor_sizes(tensor, out_sizes, 2, &got_ndim), TP_OK);
    EXPECT_EQ(out_sizes[0], 2);
    EXPECT_EQ(out_sizes[1], 3);
    ASSERT_EQ(tp_stable_tensor_strides(tensor, out_strides, 2, &got_ndim), TP_OK);
    EXPECT_EQ(out_strides[0], 3);
    EXPECT_EQ(out_strides[1], 1);

    // data_ptr honors storage_offset, storage_data_ptr returns base.
    void* tdata = nullptr;
    void* tbase = nullptr;
    size_t tnbytes = 0;
    ASSERT_EQ(tp_stable_tensor_data_ptr(tensor, &tdata), TP_OK);
    ASSERT_EQ(tp_stable_tensor_storage_data_ptr(tensor, &tbase), TP_OK);
    ASSERT_EQ(tp_stable_tensor_storage_nbytes(tensor, &tnbytes), TP_OK);
    EXPECT_EQ(tbase, buf);
    EXPECT_EQ(tdata, buf + 2);
    EXPECT_EQ(tnbytes, 12 * sizeof(float));

    TP_Tensor retained = nullptr;
    ASSERT_EQ(tp_stable_tensor_retain(tensor, &retained), TP_OK);
    tp_stable_tensor_destroy(tensor);
    EXPECT_EQ(counter.calls.load(), 0);
    tp_stable_tensor_destroy(retained);
    EXPECT_EQ(counter.calls.load(), 1);
}

TEST(StableABITest, BoxedStackRoundTripAndCallNativeOp) {
    TP_BoxedStack stack = nullptr;
    ASSERT_EQ(tp_stable_stack_create(&stack), TP_OK);

    int64_t dims[2] = {2, 2};
    TP_Device cpu{TP_DEVICE_CPU, -1};
    TP_Tensor a = nullptr, b = nullptr;
    ASSERT_EQ(tp_stable_tensor_empty(dims, 2, TP_DTYPE_FLOAT32, cpu, &a), TP_OK);
    ASSERT_EQ(tp_stable_tensor_empty(dims, 2, TP_DTYPE_FLOAT32, cpu, &b), TP_OK);
    void* pa = nullptr;
    void* pb = nullptr;
    ASSERT_EQ(tp_stable_tensor_data_ptr(a, &pa), TP_OK);
    ASSERT_EQ(tp_stable_tensor_data_ptr(b, &pb), TP_OK);
    float* fa = static_cast<float*>(pa);
    float* fb = static_cast<float*>(pb);
    for (int i = 0; i < 4; ++i) {
        fa[i] = 2.0f;
        fb[i] = 3.0f;
    }

    ASSERT_EQ(tp_stable_stack_push_tensor(stack, a), TP_OK);
    ASSERT_EQ(tp_stable_stack_push_tensor(stack, b), TP_OK);

    TP_OpHandle matmul = nullptr;
    ASSERT_EQ(tp_stable_find_op("matmul", &matmul), TP_OK);
    const char* op_name = nullptr;
    ASSERT_EQ(tp_stable_op_name(matmul, &op_name), TP_OK);
    EXPECT_STREQ(op_name, "matmul");

    ASSERT_EQ(tp_stable_call_boxed(matmul, TP_DISPATCH_CPU, stack, TP_CALL_EXCLUDE_AUTOGRAD), TP_OK);
    size_t out_size = 0;
    ASSERT_EQ(tp_stable_stack_size(stack, &out_size), TP_OK);
    ASSERT_EQ(out_size, 1u);

    TP_Tensor out = nullptr;
    ASSERT_EQ(tp_stable_stack_get_tensor(stack, 0, &out), TP_OK);
    void* pout = nullptr;
    ASSERT_EQ(tp_stable_tensor_data_ptr(out, &pout), TP_OK);
    const float* fout = static_cast<const float*>(pout);
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(fout[i], 12.0f);

    // Exercise optionals, scalars, strings, and lists.
    ASSERT_EQ(tp_stable_stack_clear(stack), TP_OK);
    ASSERT_EQ(tp_stable_stack_push_opt_int64(stack, 0, 0), TP_OK);
    ASSERT_EQ(tp_stable_stack_push_opt_int64(stack, 1, 42), TP_OK);
    TP_Scalar sc{};
    sc.tag = TP_SCALAR_FLOAT64;
    sc.value.f = 3.5;
    ASSERT_EQ(tp_stable_stack_push_scalar(stack, sc), TP_OK);
    ASSERT_EQ(tp_stable_stack_push_string(stack, "hello"), TP_OK);
    int64_t list_in[3] = {7, 8, 9};
    ASSERT_EQ(tp_stable_stack_push_int64_list(stack, list_in, 3), TP_OK);

    int32_t is_none = 0, has = 0;
    int64_t ival = 0;
    ASSERT_EQ(tp_stable_stack_is_none(stack, 0, &is_none), TP_OK);
    EXPECT_EQ(is_none, 1);
    ASSERT_EQ(tp_stable_stack_get_opt_int64(stack, 0, &has, &ival), TP_OK);
    EXPECT_EQ(has, 0);
    ASSERT_EQ(tp_stable_stack_get_opt_int64(stack, 1, &has, &ival), TP_OK);
    EXPECT_EQ(has, 1);
    EXPECT_EQ(ival, 42);

    TP_Scalar sc_out{};
    ASSERT_EQ(tp_stable_stack_get_scalar(stack, 2, &sc_out), TP_OK);
    EXPECT_EQ(sc_out.tag, TP_SCALAR_FLOAT64);
    EXPECT_DOUBLE_EQ(sc_out.value.f, 3.5);

    char str_buf[16];
    size_t str_len = 0;
    ASSERT_EQ(tp_stable_stack_get_string(stack, 3, str_buf, sizeof(str_buf), &str_len), TP_OK);
    EXPECT_EQ(str_len, 5u);
    EXPECT_STREQ(str_buf, "hello");

    int64_t list_out[3] = {0, 0, 0};
    size_t list_len = 0;
    ASSERT_EQ(tp_stable_stack_get_int64_list(stack, 4, list_out, 3, &list_len), TP_OK);
    EXPECT_EQ(list_len, 3u);
    EXPECT_EQ(list_out[0], 7);
    EXPECT_EQ(list_out[1], 8);
    EXPECT_EQ(list_out[2], 9);

    EXPECT_EQ(tp_stable_stack_get_int64(stack, 99, &ival), TP_ERR_INDEX);

    tp_stable_tensor_destroy(out);
    tp_stable_tensor_destroy(a);
    tp_stable_tensor_destroy(b);
    tp_stable_stack_destroy(stack);
}

TP_Status add_bias_kernel(void* user_data, const char*, TP_DispatchKey, TP_BoxedStack stack) {
    const int64_t bias = *static_cast<const int64_t*>(user_data);
    int64_t x = 0;
    TP_Status st = tp_stable_stack_get_int64(stack, 0, &x);
    if (st != TP_OK) return st;
    if (x < 0) {
        tp_stable_set_error(TP_ERR_VALUE, "negative input rejected by stable kernel");
        return TP_ERR_VALUE;
    }
    st = tp_stable_stack_clear(stack);
    if (st != TP_OK) return st;
    return tp_stable_stack_push_int64(stack, x + bias);
}

TP_Status inplace_scale_kernel(void*, const char*, TP_DispatchKey, TP_BoxedStack stack) {
    TP_Tensor self = nullptr;
    double factor = 0.0;
    TP_Status st = tp_stable_stack_get_tensor(stack, 0, &self);
    if (st != TP_OK) return st;
    st = tp_stable_stack_get_double(stack, 1, &factor);
    if (st != TP_OK) {
        tp_stable_tensor_destroy(self);
        return st;
    }
    int64_t n = 0;
    void* ptr = nullptr;
    tp_stable_tensor_numel(self, &n);
    tp_stable_tensor_data_ptr(self, &ptr);
    float* f = static_cast<float*>(ptr);
    for (int64_t i = 0; i < n; ++i) f[i] *= static_cast<float>(factor);
    tp_stable_tensor_destroy(self);
    return tp_stable_stack_return_input(stack, 0);
}

TEST(StableABITest, RegisterBoxedKernelBorrowAndErrorPropagation) {
    static int64_t bias = 100;
    const char* op = "test::stable_add_bias";
    ASSERT_EQ(tp_stable_register_boxed_kernel(op, TP_DISPATCH_CPU, &add_bias_kernel, &bias), TP_OK);

    int32_t has = 0;
    ASSERT_EQ(tp_stable_has_kernel(op, TP_DISPATCH_CPU, &has), TP_OK);
    EXPECT_EQ(has, 1);

    using Stub = tensorplay::DispatchStub<int64_t, int64_t>;
    EXPECT_EQ(Stub::call(op, tensorplay::DispatchKey::CPU, 23), 123);
    EXPECT_THROW(Stub::call(op, tensorplay::DispatchKey::CPU, -1), tensorplay::ValueError);

    // In-place borrow return identity.
    const char* inplace_op = "test::stable_inplace_scale";
    ASSERT_EQ(tp_stable_register_boxed_kernel(
                  inplace_op, TP_DISPATCH_CPU, &inplace_scale_kernel, nullptr),
              TP_OK);
    tensorplay::Tensor t = tensorplay::tpx::ops::ones(
        {4}, tensorplay::DType::Float32, tensorplay::Device(tensorplay::DeviceType::CPU));
    using InplaceStub = tensorplay::DispatchStub<tensorplay::Tensor&, tensorplay::Tensor&, double>;
    tensorplay::Tensor& ret = InplaceStub::call(inplace_op, tensorplay::DispatchKey::CPU, t, 4.0);
    EXPECT_EQ(&ret, &t);
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(t.data_ptr<float>()[i], 4.0f);
}

void cpp_wrapper_double_kernel(
    const char*, TP_DispatchKey, tensorplay::stable::BoxedStackView& stack) {
    int64_t v = stack.get_int64(0);
    if (v == 999) throw tensorplay::stable::Error(TP_ERR_NOT_IMPLEMENTED, "999 unsupported");
    stack.clear();
    stack.push_int64(v * 2);
}

TEST(StableABITest, CppHeaderOnlyWrapperAndVTableValidation) {
    namespace st = tensorplay::stable;
    auto [major, minor] = st::abi_version();
    EXPECT_EQ(major, TP_STABLE_ABI_VERSION_MAJOR);
    EXPECT_EQ(minor, TP_STABLE_ABI_VERSION_MINOR);

    st::register_boxed_kernel<&cpp_wrapper_double_kernel>(
        "test::stable_cpp_double", TP_DISPATCH_CPU);
    using Stub = tensorplay::DispatchStub<int64_t, int64_t>;
    EXPECT_EQ(Stub::call("test::stable_cpp_double", tensorplay::DispatchKey::CPU, 21), 42);
    EXPECT_THROW(Stub::call("test::stable_cpp_double", tensorplay::DispatchKey::CPU, 999),
                 tensorplay::NotImplementedError);

    // Undersized vtable must be rejected cleanly.
    TP_AllocatorVTable bad_alloc{};
    bad_alloc.struct_size = 1;
    EXPECT_NE(tp_stable_set_allocator(TP_DEVICE_PRIVATEUSE1, &bad_alloc, 0), TP_OK);

    TP_DeviceHooksVTable bad_hooks{};
    bad_hooks.struct_size = 0;
    EXPECT_NE(tp_stable_register_privateuse1_hooks(&bad_hooks), TP_OK);

    TP_DeviceTimerVTable bad_timer{};
    bad_timer.struct_size = 4;
    EXPECT_NE(tp_stable_register_privateuse1_timer_hooks(&bad_timer), TP_OK);
}

} // namespace
