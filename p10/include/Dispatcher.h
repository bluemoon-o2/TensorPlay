#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#if defined(__GLIBC__)
#include <execinfo.h>
#endif
#include <mutex>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <unordered_map>
#include <vector>
#include "BoxedKernel.h"
#include "DispatchKey.h"
#include "Device.h"
#include "Exception.h"
#include "Macros.h"
#include "DynamicLayerDispatch.h"

#include <iostream>

namespace tensorplay {

namespace autocast {
// Declared here (defined in autocast_mode.cpp) so the dispatch choke point can
// consult autocast state without pulling autocast_mode.h -- and its Tensor.h
// dependency -- into every dispatcher user.
P10_API bool is_enabled(DispatchKey autocast_key);

// Whether a call site may route through ``autocast_key`` now: autocast is on
// for that backend and the key is not excluded on this thread (a Python
// dispatch mode handler runs with every layer above the Python key
// excluded).  Call sites that pass their own kernel ABI for the autocast key
// must gate on this, not on is_enabled alone.
inline bool dispatch_enabled(DispatchKey autocast_key) {
    return is_enabled(autocast_key) &&
           !impl::tls_local_dispatch_key_set().excluded.has(autocast_key);
}
} // namespace autocast

// Helper to determine the backend dispatch key for a device
inline DispatchKey computeDispatchKey(const Device& device) {
    if (device.is_cuda()) return DispatchKey::CUDA;
    if (device.is_vulkan()) return DispatchKey::Vulkan;
    if (device.is_meta()) return DispatchKey::Meta;
    if (device.is_mps()) return DispatchKey::MPS;
    if (device.is_privateuse1()) return DispatchKey::PrivateUse1;
    return DispatchKey::CPU;
}

// Generic kernel function pointer type (type-erased)
using KernelFunction = void*;

constexpr std::size_t kDispatchKeyCount =
    static_cast<std::size_t>(DispatchKey::EndOfKeys);

inline constexpr std::size_t dispatchKeyIndex(DispatchKey key) noexcept {
    return static_cast<std::size_t>(key);
}

// First-class operator schema metadata stored directly on the DispatchTable.
// Provides alias/mutability/view/argument introspection without a side table.
struct P10_API SchemaArg {
    std::string name;
    std::string type_name;
    bool is_tensor = false;
    bool is_mutable = false;
    bool is_optional = false;
    bool is_list = false;
};

struct P10_API OperatorSchema {
    std::string name;           // Full operator name, e.g. "add.Tensor"
    std::string base_name;      // Base op name, e.g. "add"
    std::string overload_name;  // Overload suffix, e.g. "Tensor" or ""
    std::vector<SchemaArg> args;
    bool is_inplace = false;
    bool is_out = false;
    bool is_view = false;
    bool has_aliasing = false;
};

// Immutable per-slot snapshot published atomically (RCU-style) so boxed and
// metadata reads never acquire a mutex on the hot path.
struct P10_API DispatchSlot {
    KernelFunction kernel = nullptr;
    const std::type_info* signature = nullptr;
    BoxedKernelFunction boxed_kernel = nullptr;
    boxed::detail::Adapter adapter = nullptr;
};

// A stable operator table.  Registration is serialized by Dispatcher, while
// reads in both unboxed and boxed hot paths are wait-free atomic loads.
struct P10_API DispatchTable {
    explicit DispatchTable(std::string name) : name(std::move(name)) {
        for (auto& kernel : kernels) {
            kernel.store(nullptr, std::memory_order_relaxed);
        }
        for (auto& slot : slots) {
            slot.store(nullptr, std::memory_order_relaxed);
        }
    }

    DispatchTable(const DispatchTable&) = delete;
    DispatchTable& operator=(const DispatchTable&) = delete;

    const DispatchSlot* slot(DispatchKey key) const noexcept {
        const auto idx = dispatchKeyIndex(key);
        if (idx >= kDispatchKeyCount) return nullptr;
        return slots[idx].load(std::memory_order_acquire);
    }

    std::string name;
    std::array<std::atomic<KernelFunction>, kDispatchKeyCount> kernels;
    std::array<std::atomic<const DispatchSlot*>, kDispatchKeyCount> slots;
    std::atomic<const OperatorSchema*> schema{nullptr};
};

class P10_API OperatorHandle {
public:
    OperatorHandle() noexcept = default;

    KernelFunction getKernel(DispatchKey key) const noexcept {
        if (!table_ || dispatchKeyIndex(key) >= kDispatchKeyCount) {
            return nullptr;
        }
        const auto idx = dispatchKeyIndex(key);
        auto kernel = table_->kernels[idx].load(std::memory_order_acquire);
        if (TP_LIKELY(kernel != nullptr)) {
            return kernel;
        }
        // Direct boxed registration on this exact key shadows composite fallthrough.
        if (const auto* direct_slot = table_->slots[idx].load(std::memory_order_acquire)) {
            if (direct_slot->boxed_kernel != nullptr) return nullptr;
        }
        // Composite fallthrough hierarchy:
        //  - Backend keys: CompositeExplicitAutograd -> CompositeExplicitAutogradNonFunctional
        //                  -> Composite -> CompositeImplicitAutograd
        //  - Autograd keys: CompositeImplicitAutograd (decomposes before autograd)
        auto try_composite = [this](DispatchKey ck) noexcept -> KernelFunction {
            const auto cidx = dispatchKeyIndex(ck);
            if (auto k = table_->kernels[cidx].load(std::memory_order_acquire)) return k;
            return nullptr;
        };
        auto has_boxed = [this](DispatchKey ck) noexcept -> bool {
            const auto* s = table_->slots[dispatchKeyIndex(ck)].load(std::memory_order_acquire);
            return s != nullptr && s->boxed_kernel != nullptr;
        };
        if (is_backend_key(key)) {
            constexpr std::array<DispatchKey, 4> kBackendComposites = {
                DispatchKey::CompositeExplicitAutograd,
                DispatchKey::CompositeExplicitAutogradNonFunctional,
                DispatchKey::Composite,
                DispatchKey::CompositeImplicitAutograd,
            };
            for (DispatchKey ck : kBackendComposites) {
                if (auto k = try_composite(ck)) return k;
                if (has_boxed(ck)) return nullptr;
            }
        } else if (is_autograd_key(key)) {
            if (auto k = try_composite(DispatchKey::CompositeImplicitAutograd)) return k;
        }
        return nullptr;
    }

    const OperatorSchema* schema() const noexcept {
        return table_ ? table_->schema.load(std::memory_order_acquire) : nullptr;
    }

    const char* name() const noexcept {
        return table_ ? table_->name.c_str() : "<undefined>";
    }

    explicit operator bool() const noexcept { return table_ != nullptr; }

private:
    friend class Dispatcher;

    explicit OperatorHandle(const DispatchTable* table) noexcept : table_(table) {}

    const DispatchTable* table_ = nullptr;
};

class P10_API Dispatcher {
public:
    static Dispatcher& singleton();
    ~Dispatcher();

    // Register a kernel for a specific operator and dispatch key.  The
    // typed overload records the kernel's exact signature and boxed adapter.
    void registerKernel(const std::string& op_name, DispatchKey key, KernelFunction kernel,
                        const std::type_info* signature = nullptr);
    template <typename Return, typename... Args>
    void registerKernel(const std::string& op_name, DispatchKey key, Return (*kernel)(Args...)) {
        registerTypedKernel(op_name, key, reinterpret_cast<KernelFunction>(kernel),
                            &typeid(Return (*)(Args...)), boxed::detail::adapter<Return, Args...>());
    }

    // Full-layer boxed kernel & per-key catch-all fallback registration.
    // Supported on ANY valid DispatchKey (backend, composite, autograd,
    // autocast, vmap, functionalize, view keys, python, etc.).
    void registerBoxedKernel(const std::string& op_name, DispatchKey key, BoxedKernelFunction kernel);
    BoxedKernelFunction setBoxedFallback(DispatchKey key, BoxedKernelFunction kernel);
    BoxedKernelFunction boxedKernel(const OperatorHandle& handle, DispatchKey key) const;
    BoxedKernelFunction boxedFallback(DispatchKey key) const noexcept;

    // Wait-free boxed dispatch to an explicit key (no TLS layers added so a
    // fallback or transform can redispatch cleanly to another key).
    void callBoxedForDispatchKey(const OperatorHandle& handle, DispatchKey key, BoxedStack& stack) const;

    // Full priority-walk boxed dispatch respecting TLS include/exclude sets
    // and passthrough mode keys.
    void callBoxed(const OperatorHandle& handle, DispatchKey key, BoxedStack& stack) const;

    // Operator schema registration and lock-free query.
    void registerSchema(OperatorSchema schema);
    const OperatorSchema* schema(const std::string& op_name) const;
    std::size_t schema_count() const;

    // Signature recorded for ``op_name`` under ``key`` (null when unknown).
    const std::type_info* signature(const std::string& op_name, DispatchKey key) const;

    // Get the kernel for a specific operator and dispatch key
    KernelFunction getKernel(const std::string& op_name, DispatchKey key);

    // Resolve an operator once and use the returned handle for subsequent
    // calls.  Hits are lock-free.
    OperatorHandle findHandle(const std::string& op_name);
    OperatorHandle findHandle(const char* op_name);

    // Introspection for debugging tools: all registered operator names.
    std::vector<std::string> operator_names() const;

    // KernelFunction for a key WITHOUT composite fallback (null when the
    // key has no direct registration).  Purely for dump/introspection use.
    KernelFunction direct_kernel(const std::string& op_name, DispatchKey key) const;

    // Only a non-null kernel (typed or boxed) in this exact slot counts.
    // Probing an unknown name does not create an operator.
    bool has_kernel(const std::string& op_name, DispatchKey key) const;

private:
    Dispatcher();
    void registerTypedKernel(const std::string& name, DispatchKey key, KernelFunction kernel,
                             const std::type_info* signature, boxed::detail::Adapter adapter);

    // Keep the registry and its growth policy out of callers' object layouts.
    struct Registry;
    std::unique_ptr<Registry> registry_;
};

// Helper for type-safe dispatch
template<typename Return, typename... Args>
class DispatchStub {
public:
    static Return call(const OperatorHandle& handle, DispatchKey key, Args... args) {
        const auto local = impl::tls_local_dispatch_key_set();
        // Ultra-fast eager path: no TLS overrides active and key is a direct
        // backend or autograd key -> skip bitset construction & key scanning,
        // execute a single atomic acquire load + indirect call.
        if (TP_LIKELY(local.is_empty() && (is_backend_key(key) || is_autograd_key(key)))) {
            if (auto kernel_void = handle.getKernel(key)) [[likely]] {
                using FuncType = Return(*)(Args...);
                auto kernel = reinterpret_cast<FuncType>(kernel_void);
                if constexpr (std::is_void_v<Return>) {
                    kernel(std::forward<Args>(args)...);
                    return;
                } else {
                    return kernel(std::forward<Args>(args)...);
                }
            }
        }

        auto keys = key == DispatchKey::EndOfKeys
            ? DispatchKeySet() : DispatchKeySet::make(key);
        const DispatchKey backend = toBackendKey(key);
        if (is_backend_key(backend)) keys.add(backend);
        keys = (keys | local.included) - local.excluded;

        DispatchKey selected = DispatchKey::EndOfKeys;
        KernelFunction kernel_void = nullptr;
        BoxedKernelFunction boxed_fn = nullptr;
        auto& dispatcher = Dispatcher::singleton();

        for (;;) {
            selected = keys.highest_priority_key();
            if (selected == DispatchKey::DynamicLayerFrontMode) {
                transform::DynamicLayerFrontGuard guard;
                return call(handle, key, std::forward<Args>(args)...);
            }
            if (selected == DispatchKey::DynamicLayerBackMode) {
                transform::DynamicLayerBackGuard guard;
                if (guard.at_base()) {
                    (transform::check_no_batched_argument(args), ...);
                }
                return call(handle, key, std::forward<Args>(args)...);
            }
            if (selected == DispatchKey::EndOfKeys) {
                break;
            }
            // Enforce autocast exclusion contract before lookup.
            if (is_autocast_key(selected) && !autocast::is_enabled(selected)) [[unlikely]] {
                TP_THROW(NotImplementedError, "Autocast kernel dispatched while autocast is disabled for op: " +
                    std::string(handle.name()) + " on key: " + toString(selected));
            }
            kernel_void = handle.getKernel(selected);
            if (kernel_void != nullptr) {
                break;
            }
            boxed_fn = dispatcher.boxedKernel(handle, selected);
            if (boxed_fn != nullptr) {
                break;
            }
            // Optional mode/view/transform layers fall through transparently
            // when neither a kernel nor a per-key boxed fallback is installed.
            if (is_passthrough_mode_key(selected)) {
                keys.remove(selected);
                continue;
            }
            break;
        }

        if (kernel_void != nullptr) {
            using FuncType = Return(*)(Args...);
            auto kernel = reinterpret_cast<FuncType>(kernel_void);
            if constexpr (std::is_void_v<Return>) {
                kernel(std::forward<Args>(args)...);
                return;
            } else {
                return kernel(std::forward<Args>(args)...);
            }
        }
        if (boxed_fn != nullptr) {
            return boxed::detail::call_boxed<Return, Args...>(boxed_fn, handle, selected, args...);
        }

        if (getenv("TP_TRACE_KERNEL_MISS") != nullptr) {
            fprintf(stderr, "[kernel-miss] op=%s key=%d\n",
                    handle.name(), static_cast<int>(selected));
#if defined(__GLIBC__)
            void* bt[32];
            int n = backtrace(bt, 32);
            backtrace_symbols_fd(bt, n, 2);
#endif
        }
        TP_THROW(NotImplementedError, "Kernel not found for op: " +
            std::string(handle.name()) + " on backend: " + toString(selected));
    }

    static Return call(const std::string& op_name, DispatchKey key, Args... args) {
        return call(Dispatcher::singleton().findHandle(op_name), key,
                    std::forward<Args>(args)...);
    }
};

// Macro for registration (DEPRECATED: Use TENSORPLAY_LIBRARY_IMPL instead)
#define TENSORPLAY_REGISTER_KERNEL(OP_NAME, KEY, FUNC) \
    static struct Register##OP_NAME##KEY { \
        Register##OP_NAME##KEY() { \
            ::tensorplay::Dispatcher::singleton().registerKernel(#OP_NAME, ::tensorplay::DispatchKey::KEY, +FUNC); \
        } \
    } register_##OP_NAME##KEY;

// --------------------------------------------------------------------------
// Library API (Optimization for bulk registration)
// --------------------------------------------------------------------------

class Library {
public:
    explicit Library(DispatchKey key) : key_(key) {}
    
    // Type-safe registration helper
    template<typename Func>
    Library& impl(const std::string& name, Func func) {
        // Unary + decays a captureless lambda to its function pointer, so
        // lambdas and named functions register through the same typed path.
        Dispatcher::singleton().registerKernel(name, key_, +func);
        return *this;
    }

private:
    DispatchKey key_;
};

// The trigger object runs one translation unit's registrations at load time.
// It sits in an anonymous namespace so that its constructor has internal
// linkage: a constructor defined inside a class at namespace scope is a single
// vague-linkage symbol, so when two units name the same library a linker that
// keeps one copy of it runs that one copy's registrations in place of every
// other unit's, and the other units' kernels go unregistered.
#define TENSORPLAY_LIBRARY_IMPL(KEY, NAME) \
    static void TP_CONCAT(tensorplay_library_init_, NAME)(::tensorplay::Library&); \
    namespace { \
    struct TP_CONCAT(TensorPlayLibraryInit_, NAME) { \
        TP_CONCAT(TensorPlayLibraryInit_, NAME)() { \
            ::tensorplay::Library lib(::tensorplay::DispatchKey::KEY); \
            TP_CONCAT(tensorplay_library_init_, NAME)(lib); \
        } \
    } TP_CONCAT(tensorplay_library_init_instance_, NAME); \
    } \
    static void TP_CONCAT(tensorplay_library_init_, NAME)(::tensorplay::Library& m)


} // namespace tensorplay
