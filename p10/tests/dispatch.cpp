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

TEST(DispatchTest, OrthogonalKeyAlgebraAnd128BitKeySet) {
    // Orthogonal decomposition & composition round-trips.
    EXPECT_EQ(toBackendComponent(DispatchKey::AutogradCUDA), BackendComponent::CUDA);
    EXPECT_EQ(toFunctionality(DispatchKey::AutogradCUDA), Functionality::Autograd);
    EXPECT_EQ(composeDispatchKey(Functionality::Autograd, BackendComponent::CUDA),
              DispatchKey::AutogradCUDA);
    EXPECT_EQ(composeDispatchKey(Functionality::SparseCsr, BackendComponent::CUDA),
              DispatchKey::SparseCsrCUDA);
    EXPECT_EQ(composeDispatchKey(Functionality::Functionalize),
              DispatchKey::Functionalize);

    // 128-bit DispatchKeySet spans both low (<64) and high (>=64) keys cleanly.
    DispatchKeySet ks;
    ks.add(DispatchKey::CUDA);
    ks.add(DispatchKey::Conjugate);
    ks.add(DispatchKey::AutogradCUDA);
    ks.add(DispatchKey::Functionalize);
    EXPECT_TRUE(ks.has(DispatchKey::CUDA));
    EXPECT_TRUE(ks.has(DispatchKey::Conjugate));
    EXPECT_TRUE(ks.has(DispatchKey::Functionalize));
    EXPECT_EQ(ks.highest_priority_key(), DispatchKey::Functionalize);

    // Removing AutogradCUDA never strips CUDA (zero aliasing footgun).
    auto stripped = ks - DispatchKeySet::autograd_keys();
    EXPECT_FALSE(stripped.has(DispatchKey::AutogradCUDA));
    EXPECT_TRUE(stripped.has(DispatchKey::CUDA));
    EXPECT_TRUE(stripped.has(DispatchKey::Conjugate));
    EXPECT_EQ(stripped.highest_priority_key(), DispatchKey::Functionalize);

    stripped.remove(DispatchKey::Functionalize);
    EXPECT_EQ(stripped.highest_priority_key(), DispatchKey::Conjugate);
    EXPECT_EQ((stripped - DispatchKeySet::view_keys()).highest_priority_key(),
              DispatchKey::CUDA);
}

TEST(DispatchTest, CompositeExplicitVsImplicitAutogradHierarchy) {
    auto& d = Dispatcher::singleton();
    const std::string op_explicit = "test::composite_explicit_only";
    const std::string op_implicit = "test::composite_implicit_only";
    auto fn_exp = +[](int x) { return x + 10; };
    auto fn_imp = +[](int x) { return x + 20; };

    d.registerKernel(op_explicit, DispatchKey::CompositeExplicitAutograd, fn_exp);
    d.registerKernel(op_implicit, DispatchKey::CompositeImplicitAutograd, fn_imp);

    auto h_exp = d.findHandle(op_explicit);
    auto h_imp = d.findHandle(op_implicit);

    // Explicit serves backends, NOT Autograd*.
    EXPECT_EQ(h_exp.getKernel(DispatchKey::CPU), reinterpret_cast<KernelFunction>(fn_exp));
    EXPECT_EQ(h_exp.getKernel(DispatchKey::AutogradCPU), nullptr);

    // Implicit serves BOTH backends and Autograd*.
    EXPECT_EQ(h_imp.getKernel(DispatchKey::CPU), reinterpret_cast<KernelFunction>(fn_imp));
    EXPECT_EQ(h_imp.getKernel(DispatchKey::AutogradCPU), reinterpret_cast<KernelFunction>(fn_imp));
    EXPECT_EQ((DispatchStub<int, int>::call(h_imp, DispatchKey::AutogradCPU, 5)), 25);
}

TEST(DispatchTest, OperatorSchemaMetadataPopulated) {
    auto& d = Dispatcher::singleton();
    EXPECT_GT(d.schema_count(), 2000u);
    const OperatorSchema* add_schema = d.schema("add.Tensor");
    ASSERT_NE(add_schema, nullptr);
    EXPECT_EQ(add_schema->base_name, "add");
    EXPECT_EQ(add_schema->overload_name, "Tensor");
    EXPECT_FALSE(add_schema->is_inplace);

    const OperatorSchema* add_inplace = d.schema("add_.Tensor");
    ASSERT_NE(add_inplace, nullptr);
    EXPECT_TRUE(add_inplace->is_inplace);
    EXPECT_TRUE(add_inplace->has_aliasing);
}
