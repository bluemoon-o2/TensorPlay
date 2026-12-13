// Dispatcher behavior: registration lookup, backend dispatch, error paths.

#include <gtest/gtest.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "Dispatcher.h"
#include "Exception.h"
#include "FileCheck.h"
#include "Tensor.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

using namespace tensorplay;
namespace ops = tensorplay::tpx::ops;

TEST(DispatchTest, RegisteredOpHasKernel) {
    auto handle = Dispatcher::singleton().findHandle("uniform_");
    KernelFunction kernel = handle.getKernel(DispatchKey::CPU);
    EXPECT_NE(kernel, nullptr);
}

TEST(DispatchTest, UnregisteredOpHasNoKernel) {
    auto handle = Dispatcher::singleton().findHandle("no_such_op_exists_at_all");
    KernelFunction kernel = handle.getKernel(DispatchKey::CPU);
    EXPECT_EQ(kernel, nullptr);
}

TEST(DispatchTest, CompositeFallsBackToCompositeKey) {
    // An op registered only under the Composite key is resolvable from a
    // backend key through the composite fallthrough.
    auto handle = Dispatcher::singleton().findHandle("isin_Tensor_Tensor");
    KernelFunction composite_kernel = handle.getKernel(DispatchKey::Composite);
    if (composite_kernel != nullptr) {
        KernelFunction cpu_kernel = handle.getKernel(DispatchKey::CPU);
        EXPECT_NE(cpu_kernel, nullptr);
    }
}

TEST(DispatchTest, SparseDeviceKeysRoundTripThroughLayers) {
    EXPECT_EQ(toBackendKey(DispatchKey::AutogradSparseCPU),
              DispatchKey::SparseCPU);
    EXPECT_EQ(toBackendKey(DispatchKey::AutocastSparseCUDA),
              DispatchKey::SparseCUDA);
    EXPECT_EQ(toBackendKey(DispatchKey::VmapSparse), DispatchKey::Sparse);
}

TEST(DispatchTest, MissingKernelThrowsWithDiagnostic) {
    // Calling an op with no kernel on any key raises with an actionable
    // message naming the op and the backend.
    Tensor t = ops::ones({2}, DType::Float32, Device(DeviceType::CPU));
    bool threw = false;
    try {
        DispatchStub<Tensor&, Tensor&>::call("no_such_op_exists_at_all",
                                            DispatchKey::CPU, t);
    } catch (const NotImplementedError& e) {
        threw = true;
        FileCheck().check("Kernel not found for op")->run(e.msg());
        FileCheck().check("no_such_op_exists_at_all")->run(e.msg());
    }
    EXPECT_TRUE(threw);
}

TEST(DispatchTest, OpCallThroughGeneratedWrapper) {
    // The generated wrappers resolve through the dispatcher at runtime.
    Tensor t = ops::ones({2, 2}, DType::Float32, Device(DeviceType::CPU));
    Tensor r = ops::matmul(t, t);
    EXPECT_EQ(r.shape(), Size({2, 2}));
}

TEST(DispatchTest, InspectingAnUnknownNameDoesNotRegisterIt) {
    auto& d = Dispatcher::singleton();
    const auto count = d.operator_names().size();
    const std::string name = "test::absent_operator";
    EXPECT_EQ(d.signature(name, DispatchKey::CPU), nullptr);
    EXPECT_EQ(d.direct_kernel(name, DispatchKey::CPU), nullptr);
    EXPECT_FALSE(d.has_kernel(name, DispatchKey::CPU));
    EXPECT_EQ(d.operator_names().size(), count);
}

TEST(DispatchTest, ConcurrentGrowthPreservesHandlesAndLateRegistrations) {
    auto& d = Dispatcher::singleton();
    const auto count = d.operator_names().size();
    const std::string prefix = "test::growth_" + std::to_string(count) + "_";
    constexpr int n = 8192;
    std::vector<std::string> names;
    names.reserve(n);
    for (int i = 0; i < n; ++i) names.push_back(prefix + std::to_string(i));

    const auto first = d.findHandle(names.front().c_str());
    ASSERT_EQ(first.getKernel(DispatchKey::CPU), nullptr);
    const auto increment = +[](int value) { return value + 1; };
    const auto decrement = +[](int value) { return value - 1; };
    std::atomic<bool> start{false};
    std::atomic<bool> failed{false};
    auto writer = [&](DispatchKey key, int (*fn)(int), bool reverse) {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        for (int i = 0; i < n; ++i) {
            const auto& name = names[reverse ? n - 1 - i : i];
            d.registerKernel(name, key, fn);
            if (d.direct_kernel(name, key) != reinterpret_cast<KernelFunction>(fn) ||
                d.findHandle(name).getKernel(key) != reinterpret_cast<KernelFunction>(fn) ||
                d.findHandle(names.front()).name() != first.name()) {
                failed.store(true);
            }
        }
    };
    std::thread a(writer, DispatchKey::CPU, increment, false);
    std::thread b(writer, DispatchKey::Composite, decrement, true);
    start.store(true, std::memory_order_release);
    for (const auto& name : names) {
        if (d.findHandle(name.c_str()).name() != name) failed.store(true);
    }
    a.join();
    b.join();
    ASSERT_FALSE(failed.load());
    ASSERT_EQ(d.operator_names().size(), count + n);
    EXPECT_EQ((DispatchStub<int, int>::call(first, DispatchKey::CPU, 7)), 8);
    EXPECT_EQ((DispatchStub<int, int>::call(first, DispatchKey::Meta, 7)), 6);
    for (const auto& name : names) {
        auto handle = d.findHandle(name);
        ASSERT_EQ(handle.getKernel(DispatchKey::CPU), reinterpret_cast<KernelFunction>(increment));
        ASSERT_EQ(handle.getKernel(DispatchKey::Meta), reinterpret_cast<KernelFunction>(decrement));
        ASSERT_EQ(d.direct_kernel(name, DispatchKey::Meta), nullptr);
        ASSERT_TRUE(d.signature(name, DispatchKey::CPU));
        ASSERT_TRUE(*d.signature(name, DispatchKey::CPU) == typeid(int (*)(int)));
    }
}
