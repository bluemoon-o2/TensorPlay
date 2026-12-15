// Stack contracts for native kernels and backend-wide fallbacks.
#include <gtest/gtest.h>

#include <atomic>
#include <thread>

#include "Dispatcher.h"
#include "Tensor.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

using namespace tensorplay;
namespace ops = tensorplay::tpx::ops;

namespace {

struct RestoreFallback {
    DispatchKey key;
    BoxedKernelFunction previous;
    ~RestoreFallback() { Dispatcher::singleton().setBoxedFallback(key, previous); }
};

void redispatch_cpu(const OperatorHandle& handle, DispatchKey key, BoxedStack& stack) {
    EXPECT_EQ(key, DispatchKey::PrivateUse1);
    auto& d = Dispatcher::singleton();
    EXPECT_EQ(d.findHandle(handle.name()).name(), handle.name());
    d.callBoxedForDispatchKey(handle, DispatchKey::CPU, stack);
}

TEST(BoxedDispatchTest, NativeKernelConsumesValuesAndBorrows) {
    auto& d = Dispatcher::singleton();
    Tensor a = ops::ones({2, 2}, DType::Float32, Device(DeviceType::CPU));
    BoxedStack stack{std::cref(a), a};
    d.callBoxedForDispatchKey(d.findHandle("matmul"), DispatchKey::CPU, stack);
    ASSERT_EQ(stack.size(), 1u);
    auto& result = boxed::read<Tensor>(stack.front());
    EXPECT_EQ(result.shape(), Size({2, 2}));
    EXPECT_EQ(result.data_ptr<float>()[0], 2.0f);
    EXPECT_EQ(a.data_ptr<float>()[0], 1.0f);
}

TEST(BoxedDispatchTest, MultipleOutputsAndVoid) {
    auto& d = Dispatcher::singleton();
    const std::string name = "test::boxed_split";
    d.registerKernel(name, DispatchKey::CPU, +[](int n) {
        return std::make_tuple(n + 1, n > 0);
    });
    auto h = d.findHandle(name);
    BoxedStack stack{4};
    d.callBoxedForDispatchKey(h, DispatchKey::CPU, stack);
    ASSERT_EQ(stack.size(), 2u);
    EXPECT_EQ(boxed::read<int>(stack[0]), 5);
    EXPECT_TRUE(boxed::read<bool>(stack[1]));
    d.registerKernel(name, DispatchKey::CPU, +[](int& n) { ++n; });
    int n = 12;
    stack = {std::ref(n)};
    d.callBoxedForDispatchKey(h, DispatchKey::CPU, stack);
    EXPECT_TRUE(stack.empty());
    EXPECT_EQ(n, 13);
}

TEST(BoxedDispatchTest, InplaceResultAliasesOriginalObject) {
    auto& d = Dispatcher::singleton();
    const std::string name = "test::boxed_inplace";
    auto h = d.findHandle(name);
    d.registerKernel(name, DispatchKey::CPU, +[](int& n, int inc) -> int& {
        n += inc;
        return n;
    });
    auto key = DispatchKey::PrivateUse1;
    RestoreFallback restore{key, d.setBoxedFallback(key, redispatch_cpu)};
    int n = 4;
    auto& result = DispatchStub<int&, int&, int>::call(h, key, n, 3);
    EXPECT_EQ(&result, &n);
    EXPECT_EQ(n, 7);
    BoxedStack owned{n, 1};
    EXPECT_THROW(d.callBoxedForDispatchKey(h, key, owned), std::invalid_argument);
    BoxedStack borrowed{std::ref(n), 5};
    d.callBoxedForDispatchKey(h, key, borrowed);
    ASSERT_EQ(borrowed.size(), 1u);
    EXPECT_EQ(&boxed::mutable_ref<int>(borrowed.front()), &n);
    EXPECT_EQ(n, 12);
}

TEST(BoxedDispatchTest, GenericFallbackHandlesMoreThanOneSignature) {
    auto& d = Dispatcher::singleton();
    auto key = DispatchKey::PrivateUse1;
    RestoreFallback restore{key, d.setBoxedFallback(key, redispatch_cpu)};
    d.registerKernel("test::boxed_pair", DispatchKey::CPU, +[](int n) {
        return std::make_tuple(n, n == 5);
    });
    d.registerKernel("test::boxed_write", DispatchKey::CPU, +[](int& n) { n += 5; });
    int number = 0;
    DispatchStub<void, int&>::call("test::boxed_write", key, number);
    using Pair = std::tuple<int, bool>;
    auto pair = DispatchStub<Pair, int>::call("test::boxed_pair", key, number);
    EXPECT_EQ(pair, std::make_tuple(5, true));

    Tensor a = ops::ones({3, 3}, DType::Float32, Device(DeviceType::CPU));
    auto h = d.findHandle("matmul");
    ASSERT_FALSE(d.has_kernel(h.name(), key));
    ASSERT_FALSE(d.has_kernel(h.name(), DispatchKey::Composite));
    auto product = DispatchStub<Tensor, const Tensor&, const Tensor&>::call(h, key, a, a);
    EXPECT_EQ(product.data_ptr<float>()[0], 3.0f);
}

TEST(BoxedDispatchTest, SnapshotKeepsTheAdapterWithItsKernel) {
    auto& d = Dispatcher::singleton();
    const std::string name = "test::boxed_snapshot";
    auto key = DispatchKey::CPU;
    auto first = +[](int n) { return n + 1; };
    auto second = +[](const int& n) { return n + 2; };
    d.registerKernel(name, key, first);
    auto handle = d.findHandle(name);
    std::atomic<bool> start{false};
    std::thread writer([&] {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        for (int i = 0; i < 2048; ++i) {
            d.registerKernel(name, key, second);
            d.registerKernel(name, key, first);
        }
    });
    start.store(true, std::memory_order_release);
    for (int i = 0; i < 4096; ++i) {
        BoxedStack stack{i};
        d.callBoxedForDispatchKey(handle, key, stack);
        int value = boxed::read<int>(stack.front());
        EXPECT_TRUE(value == i + 1 || value == i + 2);
    }
    writer.join();
}

TEST(BoxedDispatchTest, BackendThenCompositeThenFallback) {
    auto& d = Dispatcher::singleton();
    const std::string name = "test::boxed_overrides";
    auto h = d.findHandle(name);
    auto key = DispatchKey::PrivateUse1;
    RestoreFallback restore{key, d.setBoxedFallback(key, redispatch_cpu)};
    using Stub = DispatchStub<int, int>;
    d.registerKernel(name, DispatchKey::CPU, +[](int n) { return n + 1; });
    EXPECT_EQ(Stub::call(h, key, 10), 11);
    EXPECT_FALSE(d.has_kernel(name, key));
    d.registerKernel(name, DispatchKey::Composite, +[](int n) { return n + 2; });
    EXPECT_EQ(Stub::call(h, key, 10), 12);
    d.registerBoxedKernel(name, key, [](const auto&, auto, BoxedStack& stack) {
        stack.at(0) = boxed::read<int>(stack.at(0)) + 3;
    });
    EXPECT_TRUE(d.has_kernel(name, key));
    EXPECT_EQ(d.signature(name, key), nullptr);
    EXPECT_EQ(d.direct_kernel(name, key), nullptr);
    EXPECT_EQ(Stub::call(h, key, 10), 13);
    BoxedStack stack{20};
    d.callBoxedForDispatchKey(h, key, stack);
    EXPECT_EQ(boxed::read<int>(stack.at(0)), 23);
    d.registerKernel(name, key, +[](int n) { return n + 4; });
    EXPECT_EQ(Stub::call(h, key, 10), 14);
    EXPECT_EQ(d.boxedKernel(h, key), nullptr);
    d.registerBoxedKernel(name, DispatchKey::Composite, [](const auto&, auto, BoxedStack& s) {
        s.at(0) = 15;
    });
    EXPECT_EQ(Stub::call(h, DispatchKey::Meta, 10), 15);
    EXPECT_EQ(Stub::call(h, key, 10), 14);
}

TEST(BoxedDispatchTest, RejectsInvalidCallsBeforeCasting) {
    auto& d = Dispatcher::singleton();
    const std::string name = "test::boxed_invalid";
    auto h = d.findHandle(name);
    auto key = DispatchKey::CPU;
    auto fn = +[](int n) { return n; };
    BoxedStack stack;
    EXPECT_THROW(d.callBoxedForDispatchKey(h, key, stack), NotImplementedError);
    EXPECT_THROW(d.setBoxedFallback(DispatchKey::Composite, redispatch_cpu), std::invalid_argument);
    EXPECT_THROW(d.registerBoxedKernel(name, DispatchKey::Python, redispatch_cpu), std::invalid_argument);
    d.registerKernel(name, key, fn);
    EXPECT_THROW(d.callBoxedForDispatchKey(h, key, stack), std::invalid_argument);
    stack.emplace_back(3.0);
    EXPECT_THROW(d.callBoxedForDispatchKey(h, key, stack), std::invalid_argument);
    stack = {3};
    d.registerKernel(name, key, reinterpret_cast<KernelFunction>(fn));
    EXPECT_THROW(d.callBoxedForDispatchKey(h, key, stack), std::invalid_argument);
    d.registerBoxedKernel(name, key, [](const auto&, auto, BoxedStack& s) { s.clear(); });
    using Stub = DispatchStub<int, int>;
    EXPECT_THROW(Stub::call(h, key, 1), std::invalid_argument);
    d.registerBoxedKernel(name, key, [](const auto&, auto, BoxedStack& s) {
        static int unrelated = 0;
        s = {std::ref(unrelated)};
    });
    using Inplace = DispatchStub<int&, int&>;
    int value = 0;
    EXPECT_THROW(Inplace::call(h, key, value), std::invalid_argument);
}

} // namespace
