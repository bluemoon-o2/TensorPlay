#include "Dispatcher.h"

#include <array>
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
    // Process-lifetime RCU storage for immutable DispatchSlot and OperatorSchema
    // snapshots so concurrent readers never lock or observe torn state.
    std::vector<std::unique_ptr<DispatchSlot>> slot_arena;
    std::vector<std::unique_ptr<OperatorSchema>> schema_arena;
    std::unique_ptr<Index> current = std::make_unique<Index>(4096);
    std::atomic<const Index*> published{current.get()};
    // Full-layer per-key boxed fallbacks (one slot per DispatchKey).
    std::array<std::atomic<BoxedKernelFunction>, kDispatchKeyCount> fallbacks{};

    DispatchTable* find(std::string_view name) const noexcept {
        return published.load(std::memory_order_acquire)->find(name);
    }

    const DispatchSlot* alloc_slot_locked(DispatchSlot value) {
        auto ptr = std::make_unique<DispatchSlot>(value);
        const DispatchSlot* raw = ptr.get();
        slot_arena.push_back(std::move(ptr));
        return raw;
    }

    const OperatorSchema* alloc_schema_locked(OperatorSchema value) {
        auto ptr = std::make_unique<OperatorSchema>(std::move(value));
        const OperatorSchema* raw = ptr.get();
        schema_arena.push_back(std::move(ptr));
        return raw;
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

namespace {

// Wait-free slot lookup with composite fallthrough matching OperatorHandle::getKernel.
const DispatchSlot* resolve_slot_with_composite(const DispatchTable& table,
                                                DispatchKey key) noexcept {
    if (const auto* s = table.slot(key)) {
        if (s->kernel != nullptr || s->boxed_kernel != nullptr) {
            return s;
        }
    }
    if (is_backend_key(key)) {
        constexpr std::array<DispatchKey, 4> kBackendComposites = {
            DispatchKey::CompositeExplicitAutograd,
            DispatchKey::CompositeExplicitAutogradNonFunctional,
            DispatchKey::Composite,
            DispatchKey::CompositeImplicitAutograd,
        };
        for (DispatchKey ck : kBackendComposites) {
            if (const auto* cs = table.slot(ck)) {
                if (cs->kernel != nullptr || cs->boxed_kernel != nullptr) {
                    return cs;
                }
            }
        }
    } else if (is_autograd_key(key)) {
        if (const auto* cs = table.slot(DispatchKey::CompositeImplicitAutograd)) {
            if (cs->kernel != nullptr || cs->boxed_kernel != nullptr) {
                return cs;
            }
        }
    }
    return nullptr;
}

} // namespace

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
        const DispatchSlot* snap = registry_->alloc_slot_locked(
            DispatchSlot{kernel, signature, nullptr, adapter});
        // Publish atomic slot snapshot before/with fast-path kernel pointer.
        table.slots[index].store(snap, std::memory_order_release);
        table.kernels[index].store(kernel, std::memory_order_release);
    });
}

void Dispatcher::registerBoxedKernel(const std::string& op_name, DispatchKey key,
                                     BoxedKernelFunction kernel) {
    const auto index = dispatchKeyIndex(key);
    if (index >= kDispatchKeyCount) {
        throw std::invalid_argument("invalid dispatch key for boxed kernel: " + op_name);
    }
    registry_->update(op_name, [&](DispatchTable& table) {
        const DispatchSlot* snap = registry_->alloc_slot_locked(
            DispatchSlot{nullptr, nullptr, kernel, nullptr});
        table.slots[index].store(snap, std::memory_order_release);
        table.kernels[index].store(nullptr, std::memory_order_release);
    });
}

BoxedKernelFunction Dispatcher::setBoxedFallback(DispatchKey key, BoxedKernelFunction kernel) {
    const auto index = dispatchKeyIndex(key);
    if (index >= kDispatchKeyCount) {
        throw std::invalid_argument("invalid dispatch key for boxed fallback");
    }
    return registry_->fallbacks[index].exchange(kernel, std::memory_order_acq_rel);
}

BoxedKernelFunction Dispatcher::boxedFallback(DispatchKey key) const noexcept {
    const auto index = dispatchKeyIndex(key);
    if (index >= kDispatchKeyCount) return nullptr;
    return registry_->fallbacks[index].load(std::memory_order_acquire);
}

BoxedKernelFunction Dispatcher::boxedKernel(const OperatorHandle& handle, DispatchKey key) const {
    const auto index = dispatchKeyIndex(key);
    if (!handle || index >= kDispatchKeyCount) return nullptr;
    const auto& table = *handle.table_;
    if (const auto* s = resolve_slot_with_composite(table, key)) {
        if (s->kernel != nullptr) return nullptr;
        if (s->boxed_kernel != nullptr) return s->boxed_kernel;
    }
    return registry_->fallbacks[index].load(std::memory_order_acquire);
}

void Dispatcher::callBoxedForDispatchKey(const OperatorHandle& handle, DispatchKey key,
                                         BoxedStack& stack) const {
    const auto index = dispatchKeyIndex(key);
    if (!handle || index >= kDispatchKeyCount) {
        throw std::invalid_argument("boxed dispatch requires a valid operator and dispatch key");
    }
    // 100% wait-free: read the atomically published DispatchSlot snapshot with
    // zero mutex acquisition.
    const auto& table = *handle.table_;
    if (const auto* s = resolve_slot_with_composite(table, key)) {
        if (s->kernel != nullptr) {
            if (!s->adapter) {
                throw std::invalid_argument(
                    std::string("no boxed adapter for operator ") + handle.name());
            }
            return s->adapter(s->kernel, stack);
        }
        if (s->boxed_kernel != nullptr) {
            return s->boxed_kernel(handle, key, stack);
        }
    }
    if (auto fb = registry_->fallbacks[index].load(std::memory_order_acquire)) {
        return fb(handle, key, stack);
    }
    TP_THROW(NotImplementedError, "Kernel not found for op: ", handle.name(),
             " on backend: ", toString(key));
}

void Dispatcher::callBoxed(const OperatorHandle& handle, DispatchKey key,
                           BoxedStack& stack) const {
    if (!handle) {
        throw std::invalid_argument("boxed dispatch requires a valid operator handle");
    }
    const auto local = impl::tls_local_dispatch_key_set();
    if (TP_LIKELY(local.is_empty() && (is_backend_key(key) || is_autograd_key(key)))) {
        return callBoxedForDispatchKey(handle, key, stack);
    }

    auto keys = key == DispatchKey::EndOfKeys
        ? DispatchKeySet() : DispatchKeySet::make(key);
    const DispatchKey backend = toBackendKey(key);
    if (is_backend_key(backend)) keys.add(backend);
    keys = (keys | local.included) - local.excluded;

    for (;;) {
        const DispatchKey selected = keys.highest_priority_key();
        if (selected == DispatchKey::DynamicLayerFrontMode) {
            transform::DynamicLayerFrontGuard guard;
            return callBoxed(handle, key, stack);
        }
        if (selected == DispatchKey::DynamicLayerBackMode) {
            transform::DynamicLayerBackGuard guard;
            return callBoxed(handle, key, stack);
        }
        if (selected == DispatchKey::EndOfKeys) {
            break;
        }
        if (is_autocast_key(selected) && !autocast::is_enabled(selected)) [[unlikely]] {
            TP_THROW(NotImplementedError, "Autocast kernel dispatched while autocast is disabled for op: ",
                     handle.name(), " on key: ", toString(selected));
        }
        const auto& table = *handle.table_;
        const auto idx = dispatchKeyIndex(selected);
        if (const auto* s = resolve_slot_with_composite(table, selected)) {
            if (s->kernel != nullptr) {
                if (!s->adapter) {
                    throw std::invalid_argument(
                        std::string("no boxed adapter for operator ") + handle.name());
                }
                return s->adapter(s->kernel, stack);
            }
            if (s->boxed_kernel != nullptr) {
                return s->boxed_kernel(handle, selected, stack);
            }
        }
        if (auto fb = registry_->fallbacks[idx].load(std::memory_order_acquire)) {
            return fb(handle, selected, stack);
        }
        if (is_passthrough_mode_key(selected)) {
            keys.remove(selected);
            continue;
        }
        TP_THROW(NotImplementedError, "Kernel not found for op: ", handle.name(),
                 " on backend: ", toString(selected));
    }
    TP_THROW(NotImplementedError, "Kernel not found for op: ", handle.name(),
             " on backend: ", toString(key));
}

void Dispatcher::registerSchema(OperatorSchema schema) {
    if (schema.name.empty()) {
        throw std::invalid_argument("operator schema name must not be empty");
    }
    const std::string op_name = schema.name;
    registry_->update(op_name, [&](DispatchTable& table) {
        const OperatorSchema* published = registry_->alloc_schema_locked(std::move(schema));
        table.schema.store(published, std::memory_order_release);
    });
}

const OperatorSchema* Dispatcher::schema(const std::string& op_name) const {
    auto* table = registry_->find(op_name);
    return table ? table->schema.load(std::memory_order_acquire) : nullptr;
}

std::size_t Dispatcher::schema_count() const {
    std::lock_guard<std::mutex> lock(registry_->mutex);
    std::size_t count = 0;
    for (const auto& table : registry_->tables) {
        if (table->schema.load(std::memory_order_acquire) != nullptr) ++count;
    }
    return count;
}

const std::type_info* Dispatcher::signature(const std::string& op_name, DispatchKey key) const {
    if (dispatchKeyIndex(key) >= kDispatchKeyCount) return nullptr;
    auto* table = registry_->find(op_name);
    if (!table) return nullptr;
    const auto* s = table->slot(key);
    return s ? s->signature : nullptr;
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
    if (!table) return false;
    if (table->kernels[index].load(std::memory_order_acquire) != nullptr) return true;
    const auto* s = table->slots[index].load(std::memory_order_acquire);
    return s != nullptr && s->boxed_kernel != nullptr;
}

} // namespace tensorplay
