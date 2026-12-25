#include "CpuFallback.h"
#include "tensorplay/ops/HostFallbackSchemas.h"

#include <algorithm>
#include <iterator>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace tensorplay {
namespace cpu_fallback {
namespace detail {

std::atomic<bool> host_call_counting{false};

namespace {

std::mutex& counts_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<std::string, int64_t>& counts() {
    static auto* table = new std::unordered_map<std::string, int64_t>;
    return *table;
}

template <typename T>
void stage_slot(BoxedValue& slot, Home& home) {
    slot = Staged<T>::stage(boxed::read<T>(slot), home);
}

// Keep the caller's stack intact until redispatch and all copies succeed.
// Borrowed outputs must point to the caller's tensor objects, even when
// several distinct inputs share storage.
void host_fallback(const OperatorHandle& handle, DispatchKey, BoxedStack& stack) {
    const std::string_view name(handle.name());
    const auto* schema = std::lower_bound(
        std::begin(host_schemas), std::end(host_schemas), name,
        [](const HostSchema& entry, std::string_view op) { return entry.name < op; });
    TP_CHECK(schema != std::end(host_schemas) && schema->name == name &&
                 schema->args.size() == stack.size(),
             "invalid host fallback arguments for ", handle.name());
    if (host_call_counting.load(std::memory_order_relaxed)) count_host_call(handle.name());

    Home home;
    Written written;
    BoxedStack staged = stack;
    std::vector<std::pair<Tensor*, Tensor>> borrows;
    borrows.reserve(stack.size());
    size_t index = 0;
    for (HostArg kind : schema->args) {
        auto& slot = staged[index++];
        switch (kind) {
            case HostArg::Plain: break;
            case HostArg::Device: stage_slot<Device>(slot, home); break;
            case HostArg::OptionalDevice: stage_slot<std::optional<Device>>(slot, home); break;
            case HostArg::Tensor: stage_slot<Tensor>(slot, home); break;
            case HostArg::OptionalTensor: stage_slot<std::optional<Tensor>>(slot, home); break;
            case HostArg::List: stage_slot<std::vector<Tensor>>(slot, home); break;
            case HostArg::OptionalList:
                stage_slot<std::vector<std::optional<Tensor>>>(slot, home);
                break;
            case HostArg::WriteTensor: {
                Tensor& original = boxed::mutable_ref<Tensor>(slot);
                auto& copy = borrows.emplace_back(&original, to_host(original, home)).second;
                written.add(original, copy);
                slot = std::ref(copy);
                break;
            }
            case HostArg::WriteList: {
                const auto& original = boxed::read<std::vector<Tensor>>(slot);
                auto copies = Staged<std::vector<Tensor>>::stage(original, home);
                for (size_t i = 0; i < original.size(); ++i) written.add(original[i], copies[i]);
                slot = std::move(copies);
                break;
            }
        }
    }

    {
        impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys() |
                                            DispatchKeySet::autocast_keys() |
                                            DispatchKeySet::vmap_keys());
        Dispatcher::singleton().callBoxedForDispatchKey(handle, DispatchKey::CPU, staged);
    }
    {
        impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys());
        written.write_back();
    }
    for (auto& slot : staged) {
        if (auto* ref = boxed::any_cast<std::reference_wrapper<Tensor>>(&slot)) {
            auto it = std::find_if(borrows.begin(), borrows.end(), [&](const auto& pair) {
                return &pair.second == &ref->get();
            });
            TP_CHECK(it != borrows.end(), "unexpected host fallback alias for ", handle.name());
            slot = std::ref(*it->first);
        } else if (auto* tensor = boxed::any_cast<Tensor>(&slot)) {
            *tensor = tensor_to_home(*tensor, home, written);
        } else if (auto* list = boxed::any_cast<std::vector<Tensor>>(&slot)) {
            *list = result_to_home(std::move(*list), home, written);
        }
    }
    stack.swap(staged);
}

} // namespace

void count_host_call(const char* name) {
    std::lock_guard<std::mutex> lock(counts_mutex());
    ++counts()[name];
}

} // namespace detail

void set_host_call_counting(bool enabled) {
    detail::host_call_counting.store(enabled, std::memory_order_relaxed);
}

std::vector<std::pair<std::string, int64_t>> host_call_counts() {
    std::lock_guard<std::mutex> lock(detail::counts_mutex());
    std::vector<std::pair<std::string, int64_t>> out(detail::counts().begin(),
                                                     detail::counts().end());
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    return out;
}

void reset_host_call_counts() {
    std::lock_guard<std::mutex> lock(detail::counts_mutex());
    detail::counts().clear();
}

int register_host_fallbacks(DispatchKey key) {
    TP_CHECK(is_backend_key(key) && key != DispatchKey::CPU,
             "register_host_fallbacks: ", toString(key), " is not a device backend key");
    int count = 0;
    auto& dispatcher = Dispatcher::singleton();
    for (const auto& schema : detail::host_schemas) {
        const std::string name(schema.name);
        if (!dispatcher.has_kernel(name, key) &&
            !dispatcher.has_kernel(name, DispatchKey::Composite) &&
            !dispatcher.has_kernel(name, DispatchKey::CompositeExplicitAutograd) &&
            !dispatcher.has_kernel(name, DispatchKey::CompositeExplicitAutogradNonFunctional) &&
            !dispatcher.has_kernel(name, DispatchKey::CompositeImplicitAutograd) &&
            dispatcher.has_kernel(name, DispatchKey::CPU)) {
            dispatcher.registerBoxedKernel(name, key, detail::host_fallback);
            ++count;
        }
    }
    return count;
}

namespace {
// Populate first-class OperatorSchema metadata on the Dispatcher at load time
// from the generated HostFallbackSchemas table so schema introspection, alias
// and mutability queries work out of the box across thousands of operators.
struct RegisterGeneratedSchemas {
    RegisterGeneratedSchemas() {
        auto& dispatcher = Dispatcher::singleton();
        for (const auto& entry : detail::host_schemas) {
            OperatorSchema schema;
            schema.name = entry.name;
            const auto dot = schema.name.find('.');
            if (dot == std::string::npos) {
                schema.base_name = schema.name;
            } else {
                schema.base_name = schema.name.substr(0, dot);
                schema.overload_name = schema.name.substr(dot + 1);
            }
            schema.is_inplace = !schema.base_name.empty() && schema.base_name.back() == '_';
            schema.is_out = (schema.overload_name == "out" ||
                             (schema.overload_name.size() >= 4 &&
                              schema.overload_name.compare(schema.overload_name.size() - 4, 4, "_out") == 0));
            schema.args.reserve(entry.args.size());
            size_t arg_idx = 0;
            for (detail::HostArg kind : entry.args) {
                SchemaArg arg;
                arg.name = "arg" + std::to_string(arg_idx++);
                switch (kind) {
                    case detail::HostArg::Plain:
                        arg.type_name = "ScalarOrPlain";
                        break;
                    case detail::HostArg::Tensor:
                        arg.type_name = "Tensor";
                        arg.is_tensor = true;
                        break;
                    case detail::HostArg::WriteTensor:
                        arg.type_name = "Tensor(a!)";
                        arg.is_tensor = true;
                        arg.is_mutable = true;
                        schema.has_aliasing = true;
                        break;
                    case detail::HostArg::OptionalTensor:
                        arg.type_name = "Tensor?";
                        arg.is_tensor = true;
                        arg.is_optional = true;
                        break;
                    case detail::HostArg::List:
                        arg.type_name = "Tensor[]";
                        arg.is_tensor = true;
                        arg.is_list = true;
                        break;
                    case detail::HostArg::WriteList:
                        arg.type_name = "Tensor(a!)[]";
                        arg.is_tensor = true;
                        arg.is_mutable = true;
                        arg.is_list = true;
                        schema.has_aliasing = true;
                        break;
                    case detail::HostArg::OptionalList:
                        arg.type_name = "Tensor?[]";
                        arg.is_tensor = true;
                        arg.is_optional = true;
                        arg.is_list = true;
                        break;
                    case detail::HostArg::Device:
                        arg.type_name = "Device";
                        break;
                    case detail::HostArg::OptionalDevice:
                        arg.type_name = "Device?";
                        arg.is_optional = true;
                        break;
                }
                schema.args.push_back(std::move(arg));
            }
            dispatcher.registerSchema(std::move(schema));
        }
    }
} register_generated_schemas;
} // namespace

} // namespace cpu_fallback
} // namespace tensorplay
