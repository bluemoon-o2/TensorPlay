#include "Dispatcher.h"

#include <functional>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace tensorplay {

struct Dispatcher::Registry {
    // Writers add one slot at a time under the registry mutex. A published
    // slot is never moved, cleared or reused. A reader needs only acquire
    // loads, even when a new set of slots is being populated.
    struct Index {
        explicit Index(std::size_t capacity)
            : mask(capacity - 1),
              slots(std::make_unique<std::atomic<DispatchTable*>[]>(capacity)) {}

        const std::size_t mask;
        std::unique_ptr<std::atomic<DispatchTable*>[]> slots;
        std::unique_ptr<Index> previous;

        DispatchTable* find(std::string_view name) const noexcept {
            auto pos = std::hash<std::string_view>{}(name) & mask;
            for (;;) {
                auto* table = slots[pos].load(std::memory_order_acquire);
                if (!table || table->name == name) return table;
                pos = (pos + 1) & mask;
            }
        }

        void insert(DispatchTable* table) noexcept {
            auto pos = std::hash<std::string_view>{}(table->name) & mask;
            while (slots[pos].load(std::memory_order_relaxed)) {
                pos = (pos + 1) & mask;
            }
            slots[pos].store(table, std::memory_order_release);
        }
    };

    std::mutex mutex;
    std::vector<std::unique_ptr<DispatchTable>> tables;
    std::unique_ptr<Index> current = std::make_unique<Index>(4096);
    std::atomic<const Index*> published{current.get()};
    std::array<std::atomic<BoxedKernelFunction>, kBackendKeyCount> fallbacks{};

    DispatchTable* find(std::string_view name) const noexcept {
        return published.load(std::memory_order_acquire)->find(name);
    }

    // Recheck after taking the lock. A miss may have raced an insertion or
    // seen an older index. Initialize a new table before publishing its name.
    template <class Update>
    DispatchTable* update(std::string_view name, Update apply) {
        std::lock_guard<std::mutex> lock(mutex);
        if (auto* table = current->find(name)) {
            apply(*table);
            return table;
        }
        const auto capacity = current->mask + 1;
        if (tables.size() >= capacity / 2) {
            auto next = std::make_unique<Index>(capacity * 2);
            for (const auto& table : tables) next->insert(table.get());
            // A reader may still be probing any earlier generation. Doubling
            // keeps all retired slot arrays together smaller than the live one.
            next->previous = std::move(current);
            current = std::move(next);
            published.store(current.get(), std::memory_order_release);
        }
        auto fresh = std::make_unique<DispatchTable>(std::string(name));
        apply(*fresh);
        auto* table = fresh.get();
        tables.push_back(std::move(fresh));
        current->insert(table);
        return table;
    }

    DispatchTable* resolve(std::string_view name) {
        if (auto* table = find(name)) return table;
        return update(name, [](DispatchTable&) {});
    }
};

Dispatcher& Dispatcher::singleton() {
    static Dispatcher* instance = new Dispatcher();
    return *instance;
}

Dispatcher::Dispatcher() : registry_(std::make_unique<Registry>()) {}
Dispatcher::~Dispatcher() = default;

void Dispatcher::registerKernel(const std::string& op_name, DispatchKey key, KernelFunction kernel,
                                const std::type_info* signature) {
    registerTypedKernel(op_name, key, kernel, signature, nullptr);
}

void Dispatcher::registerTypedKernel(const std::string& op_name, DispatchKey key,
                                     KernelFunction kernel, const std::type_info* signature,
                                     boxed::detail::Adapter adapter) {
    const auto index = dispatchKeyIndex(key);
    if (index >= kDispatchKeyCount) {
        throw std::invalid_argument("invalid dispatch key for operator: " + op_name);
    }
    registry_->update(op_name, [&](DispatchTable& table) {
        table.adapters[index] = adapter;
        table.signatures[index].store(signature, std::memory_order_release);
        table.kernels[index].store(kernel, std::memory_order_release);
        table.boxed_kernels[index].store(nullptr, std::memory_order_release);
    });
}

void Dispatcher::registerBoxedKernel(const std::string& op_name, DispatchKey key,
                                     BoxedKernelFunction kernel) {
    if (!is_backend_key(key) && key != DispatchKey::Composite) {
        throw std::invalid_argument("boxed kernels require a backend or composite key");
    }
    const auto index = dispatchKeyIndex(key);
    registry_->update(op_name, [&](DispatchTable& table) {
        table.adapters[index] = nullptr;
        table.signatures[index].store(nullptr, std::memory_order_release);
        table.boxed_kernels[index].store(kernel, std::memory_order_release);
        table.kernels[index].store(nullptr, std::memory_order_release);
    });
}

BoxedKernelFunction Dispatcher::setBoxedFallback(DispatchKey backend, BoxedKernelFunction kernel) {
    if (!is_backend_key(backend)) {
        throw std::invalid_argument("boxed fallback requires a backend key");
    }
    return registry_->fallbacks[dispatchKeyIndex(backend)].exchange(kernel, std::memory_order_acq_rel);
}

BoxedKernelFunction Dispatcher::boxedKernel(const OperatorHandle& handle, DispatchKey key) const {
    if (!handle || (!is_backend_key(key) && key != DispatchKey::Composite)) return nullptr;
    const auto index = dispatchKeyIndex(key);
    const auto& table = *handle.table_;
    if (table.kernels[index].load(std::memory_order_acquire)) return nullptr;
    auto fn = table.boxed_kernels[index].load(std::memory_order_acquire);
    if (fn || key == DispatchKey::Composite) return fn;
    constexpr auto composite = dispatchKeyIndex(DispatchKey::Composite);
    if (table.kernels[composite].load(std::memory_order_acquire)) return nullptr;
    fn = table.boxed_kernels[composite].load(std::memory_order_acquire);
    return fn ? fn : registry_->fallbacks[index].load(std::memory_order_acquire);
}

void Dispatcher::callBoxedForDispatchKey(const OperatorHandle& handle, DispatchKey key,
                                         BoxedStack& stack) const {
    if (!handle || (!is_backend_key(key) && key != DispatchKey::Composite)) {
        throw std::invalid_argument("boxed dispatch requires an operator and a backend or composite key");
    }
    KernelFunction kernel;
    boxed::detail::Adapter adapter;
    BoxedKernelFunction fn;
    {
        // Snapshot both parts of the call together. The callback may itself
        // register operators or redispatch and must run outside this lock.
        std::lock_guard<std::mutex> lock(registry_->mutex);
        const auto& table = *handle.table_;
        auto index = dispatchKeyIndex(key);
        if (!table.kernels[index].load(std::memory_order_relaxed) &&
            !table.boxed_kernels[index].load(std::memory_order_relaxed)) {
            index = dispatchKeyIndex(DispatchKey::Composite);
        }
        kernel = table.kernels[index].load(std::memory_order_relaxed);
        adapter = table.adapters[index];
        fn = table.boxed_kernels[index].load(std::memory_order_relaxed);
    }
    if (kernel) {
        if (!adapter) {
            throw std::invalid_argument(std::string("no boxed adapter for operator ") + handle.name());
        }
        return adapter(kernel, stack);
    }
    if (!fn && is_backend_key(key)) {
        fn = registry_->fallbacks[dispatchKeyIndex(key)].load(std::memory_order_acquire);
    }
    if (!fn) {
        TP_THROW(NotImplementedError, "Kernel not found for op: ", handle.name(),
                 " on backend: ", toString(key));
    }
    fn(handle, key, stack);
}

const std::type_info* Dispatcher::signature(const std::string& op_name, DispatchKey key) const {
    if (dispatchKeyIndex(key) >= kDispatchKeyCount) return nullptr;
    auto* table = registry_->find(op_name);
    return table ? table->signatures[dispatchKeyIndex(key)].load(std::memory_order_acquire)
                 : nullptr;
}

KernelFunction Dispatcher::getKernel(const std::string& op_name, DispatchKey key) {
    return findHandle(op_name).getKernel(key);
}

OperatorHandle Dispatcher::findHandle(const std::string& op_name) {
    return OperatorHandle(registry_->resolve(op_name));
}

OperatorHandle Dispatcher::findHandle(const char* op_name) {
    return OperatorHandle(registry_->resolve(op_name));
}

std::vector<std::string> Dispatcher::operator_names() const {
    std::lock_guard<std::mutex> lock(registry_->mutex);
    std::vector<std::string> names;
    names.reserve(registry_->tables.size());
    for (const auto& table : registry_->tables) {
        names.push_back(table->name);
    }
    return names;
}

KernelFunction Dispatcher::direct_kernel(const std::string& op_name, DispatchKey key) const {
    if (dispatchKeyIndex(key) >= kDispatchKeyCount) return nullptr;
    auto* table = registry_->find(op_name);
    return table ? table->kernels[dispatchKeyIndex(key)].load(std::memory_order_acquire)
                 : nullptr;
}

bool Dispatcher::has_kernel(const std::string& op_name, DispatchKey key) const {
    const auto index = dispatchKeyIndex(key);
    if (index >= kDispatchKeyCount) return false;
    auto* table = registry_->find(op_name);
    return table && (table->kernels[index].load(std::memory_order_acquire) ||
                     table->boxed_kernels[index].load(std::memory_order_acquire));
}

} // namespace tensorplay
