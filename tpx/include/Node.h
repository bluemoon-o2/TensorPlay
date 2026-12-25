#pragma once
#include <atomic>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <typeinfo>
#include <string>
#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)
#include <cxxabi.h>
#endif
#include "Macros.h"
#include "Edge.h"
#include "Scalar.h"
#include "Tensor.h"
#include "AnomalyMode.h"

namespace tensorplay {
namespace tpx {

using Tensor = tensorplay::Tensor;
using variable_list = std::vector<Tensor>;
using edge_list = std::vector<Edge>;

// nodes the gradients arriving from consumers correspond to the node's
// forward OUTPUTS, so their zero-fill metadata is captured at output-attach
// time (PyNode::attach_outputs) rather than derived from next_edges.
struct OutputSlotMeta {
    std::vector<int64_t> shape;
    DType dtype{DType::Undefined};
    DeviceType device_type = DeviceType::CPU;
    int64_t device_index = -1;
    bool valid = false;
};

// Thread-local monotonically increasing sequence number, assigned at Node
inline uint64_t get_and_increment_sequence_nr() {
    static thread_local uint64_t counter = 0;
    return counter++;
}

#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)
// backward nodes as e.g. "MulBackward0", never namespace-qualified).
inline std::string demangle_node_name(const char* mangled);
#endif

namespace detail {

inline void hash_combine_u64(uint64_t& seed, uint64_t v) noexcept {
    v += 0x9e3779b97f4a7c15ULL;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    v ^= (v >> 31);
    seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

inline void hash_saved_attr(uint64_t& h, bool v) noexcept {
    hash_combine_u64(h, v ? 1ULL : 0ULL);
}

inline void hash_saved_attr(uint64_t& h, int64_t v) noexcept {
    hash_combine_u64(h, static_cast<uint64_t>(v));
}

inline void hash_saved_attr(uint64_t& h, uint64_t v) noexcept {
    hash_combine_u64(h, v);
}

inline void hash_saved_attr(uint64_t& h, double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    hash_combine_u64(h, bits);
}

inline void hash_saved_attr(uint64_t& h, DType v) noexcept {
    hash_combine_u64(h, static_cast<uint64_t>(static_cast<int>(v)));
}

inline void hash_saved_attr(uint64_t& h, const Device& v) noexcept {
    hash_combine_u64(h, static_cast<uint64_t>(static_cast<int>(v.type())));
    hash_combine_u64(h, static_cast<uint64_t>(v.index()));
}

inline void hash_saved_attr(uint64_t& h, const SymInt& v) {
    if (auto concrete = v.maybe_as_int()) {
        hash_combine_u64(h, 1ULL);
        hash_combine_u64(h, static_cast<uint64_t>(*concrete));
    } else {
        hash_combine_u64(h, 2ULL);
        hash_combine_u64(h, static_cast<uint64_t>(v.as_int_unchecked()));
    }
}

inline void hash_saved_attr(uint64_t& h, const Scalar& v) {
    const DType dt = v.dtype();
    hash_saved_attr(h, dt);
    if (dt == DType::Undefined) return;
    if (v.isBoolean()) {
        hash_saved_attr(h, v.to<bool>());
    } else if (v.isIntegral(false)) {
        hash_saved_attr(h, v.to<int64_t>());
    } else if (v.isFloatingPoint()) {
        hash_saved_attr(h, v.toDouble());
    } else if (v.isComplex()) {
        const auto c = v.to<std::complex<double>>();
        hash_saved_attr(h, c.real());
        hash_saved_attr(h, c.imag());
    }
}

inline void hash_saved_attr(uint64_t& h, const std::string& v) noexcept {
    hash_combine_u64(h, static_cast<uint64_t>(v.size()));
    for (unsigned char ch : v) {
        hash_combine_u64(h, static_cast<uint64_t>(ch));
    }
}

template <typename T>
inline void hash_saved_attr(uint64_t& h, const std::vector<T>& vec) {
    hash_combine_u64(h, static_cast<uint64_t>(vec.size()));
    for (const auto& item : vec) {
        hash_saved_attr(h, item);
    }
}

template <typename T>
inline void hash_saved_attr(uint64_t& h, const std::optional<T>& opt) {
    if (opt.has_value()) {
        hash_combine_u64(h, 1ULL);
        hash_saved_attr(h, *opt);
    } else {
        hash_combine_u64(h, 0ULL);
    }
}

} // namespace detail

class TENSORPLAY_API Node : public std::enable_shared_from_this<Node> {
public:
    // gradients before apply(), post-hooks may rewrite the outputs after.
    using PreHookFn = std::function<variable_list(variable_list&&)>;
    using PostHookFn = std::function<variable_list(const variable_list&, variable_list&&)>;

    Node()
        : sequence_nr_(get_and_increment_sequence_nr()),
          materialize_grads_(true),
          is_view_fn_(false),
          multi_output_view_(false) {
        init_anomaly_metadata();
    }
    explicit Node(uint64_t sequence_nr)
        : sequence_nr_(sequence_nr),
          materialize_grads_(true),
          is_view_fn_(false),
          multi_output_view_(false) {
        init_anomaly_metadata();
    }

    // Lock-free embedded slot caching this node's live Python wrapper.
    void* load_pyobj() const noexcept {
        return pyobj_slot_.load(std::memory_order_acquire);
    }
    bool cas_pyobj_slot(void*& expected, void* desired) const noexcept {
        return pyobj_slot_.compare_exchange_strong(
            expected, desired, std::memory_order_acq_rel, std::memory_order_acquire);
    }
    void clear_pyobj_slot_if(void* obj) const noexcept {
        void* expected = obj;
        pyobj_slot_.compare_exchange_strong(
            expected, nullptr, std::memory_order_acq_rel, std::memory_order_relaxed);
    }

    bool has_extra_state() const noexcept { return extra_ != nullptr; }

    // undefined input gradients through as-is instead of zero-filling them
    // from the edge's recorded InputMetadata.
    bool materialize_grads() const { return materialize_grads_; }
    void set_materialize_grads(bool v) { materialize_grads_ = v; }

    // view wrappers / tpx::as_strided so in-place ops can reject mutations
    // of views of leaf variables (check_inplace, VariableTypeUtils.h).
    bool is_view_fn() const { return is_view_fn_; }
    void set_view_fn(bool v) { is_view_fn_ = v; }

    // views returned by multi-output ops (unbind/split/chunk) can never be
    // modified in-place; check_inplace reports them with forward_op_name().
    bool is_multi_output_view() const { return multi_output_view_; }
    void set_multi_output_view(bool v) { multi_output_view_ = v; }
    const std::string& forward_op_name() const {
        static const std::string kEmpty;
        return extra_ ? extra_->forward_op_name : kEmpty;
    }
    void set_forward_op_name(std::string n) {
        ensure_extra().forward_op_name = std::move(n);
    }

    // Backward-input (output-slot) metadata, filled by custom-function nodes
    // at attach time; empty for generated derivative nodes.
    const std::vector<OutputSlotMeta>& output_metas() const {
        static const std::vector<OutputSlotMeta> kEmpty;
        return extra_ ? extra_->output_metas : kEmpty;
    }
    std::vector<OutputSlotMeta>& output_metas() {
        return ensure_extra().output_metas;
    }

    virtual variable_list apply(variable_list&& inputs) = 0;

    // anomaly-mode error messages.
    virtual std::string name() const {
#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)
        return demangle_node_name(typeid(*this).name());
#else
        std::string full = typeid(*this).name();
        for (const char* prefix : {"struct ", "class "}) {
            if (full.rfind(prefix, 0) == 0) {
                full.erase(0, std::char_traits<char>::length(prefix));
                break;
            }
        }
        const auto pos = full.rfind("::");
        return pos == std::string::npos ? full : full.substr(pos + 2);
#endif
    }

    void add_next_edge(Edge edge) {
        update_topological_nr(edge);
        next_edges_.push_back(std::move(edge));
    }

    void add_next_edge_list(std::vector<Edge> edges) {
        for (const Edge& edge : edges) {
            update_topological_nr(edge);
        }
        next_edges_.insert(next_edges_.end(), std::make_move_iterator(edges.begin()), std::make_move_iterator(edges.end()));
    }

    const std::vector<Edge>& next_edges() const { return next_edges_; }

    // Whether the gradient for forward input `i` is wanted by the backward
    // pass running this node: its edge leads somewhere and, when grad() asked
    // for only some inputs, what lies behind the edge is on the way to one of
    // them.  A formula is evaluated only for the inputs this answers yes for,
    // so an input nobody asked about never reaches a formula that would
    // refuse it.
    bool should_compute_output(size_t i) const;

    // The stream this node consumes its inputs on: the recorded stream of
    // the first input edge that carries one, preferring an accelerator
    // device when present.  The engine switches the evaluating worker to this
    // stream so kernels read gradients produced on the caller's stream.
    std::optional<Stream> stream() const {
        std::optional<Stream> first;
        for (const auto& edge : next_edges_) {
            if (!edge.stream.has_value()) continue;
            const auto& s = *edge.stream;
            if (s.device_type() == DeviceType::CUDA ||
                s.device_type() == DeviceType::Vulkan) {
                return s;
            }
            if (!first.has_value()) {
                first = s;
            }
        }
        return first;
    }

    // Number of gradient inputs this node expects, indexed by input_nr.
    virtual size_t num_inputs() const { return next_edges_.size(); }

    // Virtual so generated/hand-written nodes can also free the forward
    // tensors they saved (SavedVariable::reset_data) when the graph is
    // not kept.  The edges stay: a second pass over a graph that saved
    // nothing still reaches its leaves, and one that saved something fails
    // when it unpacks.
    virtual void release_variables() {}

    // Appends every live tensor saved by this node (activations, weights,
    // masks) to `out` in deterministic field order without consuming or
    // releasing saved state.  Subclasses that save tensors override this.
    virtual void collect_saved_tensors(std::vector<Tensor>& out) const {
        (void)out;
    }

    // Convenience accessor returning all live saved tensors for this node.
    std::vector<Tensor> saved_tensors() const {
        std::vector<Tensor> out;
        collect_saved_tensors(out);
        return out;
    }

    // Deterministic 64-bit digest of this node's non-tensor saved attributes
    // (scalars, dims, shapes, flags, dtypes).  Used to distinguish nodes of
    // the same class with different saved configuration in compiled caches.
    virtual uint64_t saved_attributes_hash() const { return 0; }

    // Whether any tensor pre-hook, retains-grad hook, node pre-hook, or node
    // post-hook is attached to this node.
    bool has_hooks() const {
        if (!const_tensor_pre_hooks().empty()) return true;
        if (!has_extra_state()) return false;
        return !extra_->pre_hooks.empty() ||
               !extra_->post_hooks.empty() ||
               !extra_->retains_grad_hooks.empty();
    }

    uint64_t sequence_nr() const { return sequence_nr_; }
    void set_sequence_nr(uint64_t nr) { sequence_nr_ = nr; }

    uint64_t topological_nr() const { return topological_nr_; }

    // Hook registration (thread-safe enough for graph-construction time; the
    // engine reads them during backward while the graph is immutable).
    void add_pre_hook(PreHookFn hook) { ensure_extra().pre_hooks.push_back(std::move(hook)); }
    void add_post_hook(PostHookFn hook) { ensure_extra().post_hooks.push_back(std::move(hook)); }
    // Hooks a tensor registered on the gradient this node receives; the
    // engine runs them before the node's own pre-hooks.  A leaf's
    // accumulator answers with the leaf's own hook list.
    virtual std::vector<PreHookFn>& tensor_pre_hooks() {
        return ensure_extra().tensor_pre_hooks;
    }
    virtual const std::vector<PreHookFn>& const_tensor_pre_hooks() const {
        static const std::vector<PreHookFn> kEmpty;
        return extra_ ? extra_->tensor_pre_hooks : kEmpty;
    }
    void add_tensor_pre_hook(PreHookFn hook) {
        tensor_pre_hooks().push_back(std::move(hook));
    }
    const std::vector<PreHookFn>& pre_hooks() const {
        static const std::vector<PreHookFn> kEmpty;
        return extra_ ? extra_->pre_hooks : kEmpty;
    }
    // One hook per output slot whose tensor retains its gradient
    // (retain_grad); the engine runs them after the tensor hooks, so the
    // retained gradient is the one those hooks hand on, and before the
    // node's own pre-hooks.
    std::unordered_map<uint32_t, PreHookFn>& retains_grad_hooks() {
        return ensure_extra().retains_grad_hooks;
    }
    const std::unordered_map<uint32_t, PreHookFn>& retains_grad_hooks() const {
        static const std::unordered_map<uint32_t, PreHookFn> kEmpty;
        return extra_ ? extra_->retains_grad_hooks : kEmpty;
    }
    const std::vector<PostHookFn>& post_hooks() const {
        static const std::vector<PostHookFn> kEmpty;
        return extra_ ? extra_->post_hooks : kEmpty;
    }

    // Python objects behind the hooks, owned by the bindings layer.  Opaque
    // here: the engine only runs the closures.  The slot exists so the node's
    // Python wrapper can report those objects to the collector, which is what
    // makes a hook that captured its own node collectable.
    const std::shared_ptr<void>& py_hook_state() const {
        static const std::shared_ptr<void> kEmpty;
        return extra_ ? extra_->py_hook_state : kEmpty;
    }
    void set_py_hook_state(std::shared_ptr<void> state) {
        ensure_extra().py_hook_state = std::move(state);
    }

    // Debug metadata for anomaly mode, created lazily on first access.
    AnomalyMetadata* anomaly_metadata() {
        auto& extra = ensure_extra();
        if (!extra.anomaly_metadata) {
            extra.anomaly_metadata = std::make_unique<AnomalyMetadata>();
        }
        return extra.anomaly_metadata.get();
    }

private:
    // Cold per-node metadata allocated only when hooks, custom-function output
    // metadata, view op names, or anomaly stacks are attached.
    struct ExtraState {
        std::string forward_op_name;
        std::vector<OutputSlotMeta> output_metas;
        std::vector<PreHookFn> tensor_pre_hooks;
        std::vector<PreHookFn> pre_hooks;
        std::unordered_map<uint32_t, PreHookFn> retains_grad_hooks;
        std::vector<PostHookFn> post_hooks;
        std::shared_ptr<void> py_hook_state;
        std::unique_ptr<AnomalyMetadata> anomaly_metadata;
    };

    ExtraState& ensure_extra() {
        if (!extra_) {
            extra_ = std::make_unique<ExtraState>();
        }
        return *extra_;
    }

    // capture where (in which stack) this node was created and record the
    // node being evaluated (if any) as its parent.
    void init_anomaly_metadata() {
        if (AnomalyMode::is_enabled()) {
            anomaly_metadata()->store_stack();
            if (auto parent = get_current_evaluating_node()) {
                anomaly_metadata()->assign_parent(parent);
            }
        }
    }

    void update_topological_nr(const Edge& edge) {
        if (!edge.is_valid()) return;
        auto topo_nr = edge.function->topological_nr();
        if (topological_nr_ <= topo_nr) {
            topological_nr_ = topo_nr + 1;
        }
    }

protected:
    std::vector<Edge> next_edges_;
    uint64_t sequence_nr_ = 0;
    uint64_t topological_nr_ = 0;

private:
    mutable std::atomic<void*> pyobj_slot_{nullptr};
    std::unique_ptr<ExtraState> extra_;
    bool materialize_grads_ : 1;
    bool is_view_fn_ : 1;
    bool multi_output_view_ : 1;
};

static_assert(sizeof(Node) <= 96,
              "Keep hot autograd Node compact with cold metadata out-of-line");

#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)

inline std::string demangle_node_name(const char* mangled) {
    int status = 0;
    char* demangled = ::abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
    if (status != 0 || !demangled) return mangled;
    std::string full(demangled);
    free(demangled);
    // Keep only the unqualified class name.
    auto pos = full.rfind("::");
    return pos == std::string::npos ? full : full.substr(pos + 2);
}
#endif

} // namespace tpx
} // namespace tensorplay
