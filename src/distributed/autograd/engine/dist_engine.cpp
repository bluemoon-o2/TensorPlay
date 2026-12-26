#include "dist_engine.h"

#include "AccumulateGrad.h"
#include "Autograd.h"
#include "Engine.h"
#include "ManualNodes.h"
#include "context/container.h"
#include "functions/recvrpc_backward.h"

#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tensorplay::distributed::autograd {

namespace {

class GradModeGuard final {
public:
    explicit GradModeGuard(bool enabled)
        : previous_(tensorplay::GradMode::is_enabled()) {
        tensorplay::GradMode::set_enabled(enabled);
    }

    ~GradModeGuard() {
        tensorplay::GradMode::set_enabled(previous_);
    }

    GradModeGuard(const GradModeGuard&) = delete;
    GradModeGuard& operator=(const GradModeGuard&) = delete;

private:
    bool previous_;
};

struct RecvCapture final {
    std::shared_ptr<RecvRpcBackward> node;
    size_t start_slot = 0;
    size_t num_inputs = 0;
};

struct GraphCapturePlan final {
    tensorplay::tpx::edge_list output_edges;
    std::vector<std::pair<size_t, tensorplay::Tensor>> leaf_captures;
    std::vector<RecvCapture> recv_captures;
};

void collect_capture_targets(
    const std::shared_ptr<tensorplay::tpx::Node>& function,
    GraphCapturePlan& plan,
    std::unordered_set<tensorplay::tpx::Node*>& seen_nodes,
    std::unordered_set<const void*>& seen_leaves,
    std::unordered_set<tensorplay::tpx::Node*>& seen_recvs) {
    if (!function || !seen_nodes.insert(function.get()).second) {
        return;
    }
    if (auto* accumulate =
            dynamic_cast<tensorplay::tpx::AccumulateGrad*>(function.get())) {
        const auto variable = accumulate->value_;
        if (variable.defined() &&
            seen_leaves.insert(variable.unsafeGetTensorImpl().get()).second) {
            const size_t slot = plan.output_edges.size();
            plan.output_edges.emplace_back(function, 0);
            plan.leaf_captures.emplace_back(slot, variable);
        }
        return;
    }
    if (auto recv = std::dynamic_pointer_cast<RecvRpcBackward>(function)) {
        const size_t n = recv->num_inputs();
        if (n > 0 && seen_recvs.insert(recv.get()).second) {
            const size_t start_slot = plan.output_edges.size();
            for (size_t i = 0; i < n; ++i) {
                plan.output_edges.emplace_back(recv, static_cast<uint32_t>(i));
            }
            plan.recv_captures.push_back({std::move(recv), start_slot, n});
        }
        return;
    }
    for (const auto& edge : function->next_edges()) {
        collect_capture_targets(
            edge.function, plan, seen_nodes, seen_leaves, seen_recvs);
    }
}

GraphCapturePlan build_capture_plan(
    const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& roots) {
    GraphCapturePlan plan;
    std::unordered_set<tensorplay::tpx::Node*> seen_nodes;
    std::unordered_set<const void*> seen_leaves;
    std::unordered_set<tensorplay::tpx::Node*> seen_recvs;
    for (const auto& root : roots) {
        collect_capture_targets(
            root, plan, seen_nodes, seen_leaves, seen_recvs);
    }
    return plan;
}

// Runs the local portion of a distributed backward pass by capturing gradients
// at every reachable AccumulateGrad and RecvRpcBackward sink with
// accumulate_grad=false.  Leaf `.grad` tensors are never read or mutated and
// local post-accumulate-grad hooks are never fired, keeping concurrent
// distributed backward passes race-free and isolated from local autograd.
void execute_graph_into_context(
    const ContextPtr& context,
    const tensorplay::tpx::edge_list& root_edges,
    const tensorplay::tpx::variable_list& gradients,
    const std::vector<std::shared_ptr<tensorplay::tpx::Node>>& graph_roots,
    bool retain_graph) {
    const GraphCapturePlan plan = build_capture_plan(graph_roots);
    context->set_retain_graph(retain_graph);
    if (!plan.output_edges.empty()) {
        auto captured = tensorplay::tpx::Engine::get_default_engine().execute(
            root_edges,
            gradients,
            retain_graph,
            /*create_graph=*/false,
            /*accumulate_grad=*/false,
            plan.output_edges);
        for (const auto& [slot, variable] : plan.leaf_captures) {
            if (slot < captured.size() && captured[slot].defined()) {
                context->accumulate_grad(variable, captured[slot].detach());
            }
        }
        for (const auto& entry : plan.recv_captures) {
            tensorplay::tpx::variable_list recv_grads;
            recv_grads.reserve(entry.num_inputs);
            bool any_defined = false;
            for (size_t i = 0; i < entry.num_inputs; ++i) {
                const size_t slot = entry.start_slot + i;
                if (slot < captured.size() && captured[slot].defined()) {
                    any_defined = true;
                    recv_grads.push_back(captured[slot]);
                } else {
                    recv_grads.emplace_back();
                }
            }
            if (any_defined) {
                entry.node->apply(std::move(recv_grads));
            }
        }
    } else {
        // No AccumulateGrad or RecvRpcBackward sink is reachable from the
        // roots; execute normally for any non-leaf hooks without touching
        // leaf `.grad` storage.
        tensorplay::tpx::Engine::get_default_engine().execute(
            root_edges,
            gradients,
            retain_graph,
            /*create_graph=*/false,
            /*accumulate_grad=*/true,
            {});
    }
}

tensorplay::Tensor make_root_gradient(const tensorplay::Tensor& root) {
    tensorplay::Tensor gradient(
        std::vector<int64_t>{}, root.dtype(), root.device());
    gradient.fill_(1.0);
    return gradient;
}

}  // namespace

DistEngine& DistEngine::getInstance() {
    static DistEngine* engine = new DistEngine();
    return *engine;
}

void DistEngine::begin(int64_t context_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++active_contexts_[context_id];
}

void DistEngine::end(int64_t context_id) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto iterator = active_contexts_.find(context_id);
    if (iterator == active_contexts_.end()) {
        return;
    }
    if (iterator->second <= 1) {
        active_contexts_.erase(iterator);
    } else {
        --iterator->second;
    }
}

void DistEngine::execute(
    int64_t context_id,
    const tensorplay::tpx::variable_list& roots,
    bool retain_graph) {
    auto& container = DistAutogradContainer::instance();
    const auto context = container.retrieve(context_id);
    if (roots.empty()) {
        throw std::invalid_argument(
            "distributed autograd requires at least one root");
    }

    tensorplay::tpx::edge_list root_edges;
    tensorplay::tpx::variable_list gradients;
    std::vector<std::shared_ptr<tensorplay::tpx::Node>> graph_roots;
    root_edges.reserve(roots.size());
    gradients.reserve(roots.size());
    graph_roots.reserve(roots.size());
    for (const auto& root : roots) {
        if (!root.requires_grad()) {
            throw std::invalid_argument(
                "distributed autograd root does not require gradients");
        }
        if (root.numel() != 1) {
            throw std::invalid_argument(
                "distributed autograd roots must be scalar tensors");
        }
        const auto function = tensorplay::tpx::impl::grad_fn(root);
        if (!function) {
            throw std::invalid_argument(
                "distributed autograd root has no gradient function");
        }
        root_edges.emplace_back(
            function, tensorplay::tpx::impl::output_nr(root));
        gradients.push_back(make_root_gradient(root));
        graph_roots.push_back(std::move(function));
    }

    begin(context_id);
    BackwardPassCleanupGuard cleanup(context_id);
    ContextGuard context_guard(context_id);
    GradModeGuard grad_mode(false);
    execute_graph_into_context(
        context, root_edges, gradients, graph_roots, retain_graph);
    context->wait_outstanding_rpcs();
    context->clear_outstanding_rpcs();
}

void DistEngine::execute_send_function(
    const ContextPtr& context,
    const std::shared_ptr<SendRpcBackward>& function,
    bool retain_graph) {
    if (!context || !function) {
        throw std::invalid_argument(
            "distributed autograd send function is invalid");
    }
    const auto gradients = function->grads();
    if (gradients.empty()) {
        throw std::invalid_argument(
            "distributed autograd send function has no gradients");
    }
    for (const auto& gradient : gradients) {
        if (!gradient.defined()) {
            throw std::invalid_argument(
                "distributed autograd send gradient is undefined");
        }
    }

    begin(context->context_id());
    BackwardPassCleanupGuard cleanup(context->context_id());
    ContextGuard context_guard(context->context_id());
    GradModeGuard grad_mode(false);

    tensorplay::tpx::edge_list root_edges;
    root_edges.emplace_back(function, 0);
    execute_graph_into_context(
        context,
        root_edges,
        {tensorplay::Tensor()},
        {function},
        retain_graph);
    context->wait_outstanding_rpcs();
    context->clear_outstanding_rpcs();
}

size_t DistEngine::num_backward_passes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t result = 0;
    for (const auto& entry : active_contexts_) {
        if (entry.second != 0) {
            ++result;
        }
    }
    return result;
}

std::unordered_map<std::string, int64_t> DistEngine::get_debug_info() const {
    return {
        {"num_current_backward_passes",
         static_cast<int64_t>(num_backward_passes())},
        {"num_autograd_contexts",
         static_cast<int64_t>(DistAutogradContainer::instance().size())},
    };
}

}  // namespace tensorplay::distributed::autograd
