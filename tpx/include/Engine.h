#pragma once
#include <vector>
#include <memory>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <thread>
#include <optional>
#include <atomic>
#include <unordered_map>
#include <cstdint>
#include "Macros.h"
#include "Tensor.h"
#include "Edge.h"
#include "Node.h"
#include "InputBuffer.h"
#include "GraphTask.h"

namespace tensorplay {
namespace tpx {

// Thread-safe ready queue ordered by sequence_nr (max first), matching
// CPU work; the thread that initiates backward() drains the CPU queue itself.
class TENSORPLAY_API ReadyQueue {
public:
    struct NodeTask {
        std::shared_ptr<Node> fn_;
        InputBuffer input_buffer_;
        // The graph this task belongs to. Raw pointer: the initiating thread
        // blocks until every enqueued task has been evaluated, so the
        // GraphTask always outlives its tasks.
        GraphTask* graph_;

        NodeTask(std::shared_ptr<Node> fn, InputBuffer input_buffer, GraphTask* graph)
            : fn_(std::move(fn)), input_buffer_(std::move(input_buffer)), graph_(graph) {}

        // Max heap by sequence_nr. A wake-up marker carries no function and
        // never participates in ordering; it is consumed by the drain loop.
        bool operator<(const NodeTask& other) const {
            if (fn_ == nullptr || other.fn_ == nullptr) return false;
            return fn_->sequence_nr() < other.fn_->sequence_nr();
        }
    };

    // Pre-reserving the heap keeps the first graph's task churn from growing
    // the bucket repeatedly; queues are process-lifetime so the capacity
    // persists across all executions.
    void reserve(size_t n) { heap_.reserve(n); }

    void push(NodeTask task) {
        bool notify = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            heap_.push_back(std::move(task));
            sift_up(heap_.size() - 1);
            notify = waiters_ > 0;
        }
        if (notify) {
            cv_.notify_one();
        }
    }

    // Blocks until a task is available.  Completion wakes the owner by
    // pushing a marker task, so no timer polling is needed.
    NodeTask pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (heap_.empty()) {
            ++waiters_;
            cv_.wait(lock, [this] { return !heap_.empty(); });
            --waiters_;
        }
        // Take the last element; when it is the root (size == 1) no
        // reheapify is needed. Swapping rather than assigning keeps
        // self-move out of the picture (front == back at size 1).
        NodeTask task = std::move(heap_.back());
        heap_.pop_back();
        if (!heap_.empty()) {
            std::swap(heap_.front(), task);
            sift_down(0);
        }
        return task;
    }

private:
    // Flat binary max-heap over a vector (ordering by sequence_nr, max at
    // root).  The vector is reserved at construction, so steady-state
    // push/pop never allocates; a single mutex still guards it.
    void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) / 2;
            if (!(heap_[parent] < heap_[idx])) break;
            std::swap(heap_[parent], heap_[idx]);
            idx = parent;
        }
    }

    void sift_down(size_t idx) {
        const size_t n = heap_.size();
        for (;;) {
            size_t largest = idx;
            size_t l = 2 * idx + 1;
            size_t r = l + 1;
            if (l < n && heap_[largest] < heap_[l]) largest = l;
            if (r < n && heap_[largest] < heap_[r]) largest = r;
            if (largest == idx) break;
            std::swap(heap_[idx], heap_[largest]);
            idx = largest;
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    size_t waiters_ = 0;
    std::vector<NodeTask> heap_;
};

// Thread-local RAII guard that bypasses the compiled-autograd hook on the
// calling thread (used during trace capture, eager fallback, and re-entrant
// execution).
class TENSORPLAY_API CompiledAutogradBypassGuard {
public:
    CompiledAutogradBypassGuard();
    ~CompiledAutogradBypassGuard();
    CompiledAutogradBypassGuard(const CompiledAutogradBypassGuard&) = delete;
    CompiledAutogradBypassGuard& operator=(const CompiledAutogradBypassGuard&) = delete;

    static bool is_active();

private:
    bool prev_;
};

class TENSORPLAY_API Engine {
private:
public:
    using CompiledAutogradFn = std::function<variable_list(
        const edge_list& roots,
        const variable_list& inputs,
        bool keep_graph,
        bool create_graph,
        bool accumulate_grad,
        const edge_list& outputs)>;

    static Engine& get_default_engine();
    static bool current_graph_task_keep_graph();
    // Id of the pass running on this thread, or -1 outside a pass.
    static int64_t current_graph_task_id();
    // Whether the pass running on this thread will evaluate `fn`.
    static bool will_engine_execute(const Node* fn);

    // Registers (or clears when empty/null) the compiled-autograd hook
    // invoked at the top of Engine::execute.  Returns the previous hook.
    static CompiledAutogradFn set_compiled_autograd_hook(CompiledAutogradFn fn);
    // Lock-free fast check for whether a compiled-autograd hook is installed.
    static bool has_compiled_autograd_hook();

    ~Engine();

    // Executes the graph rooted at `roots` with the given `inputs`.
    // accumulate_grad == true corresponds to backward(), false to grad().
    // Returns the captured gradients for `outputs` (empty for backward()).
    variable_list execute(const edge_list& roots,
                          const variable_list& inputs,
                          bool keep_graph,
                          bool create_graph,
                          bool accumulate_grad,
                          const edge_list& outputs);

    // Executes the graph directly through the eager engine, bypassing any
    // installed compiled-autograd hook on this thread.
    variable_list execute_eager_bypass(const edge_list& roots,
                                       const variable_list& inputs,
                                       bool keep_graph,
                                       bool create_graph,
                                       bool accumulate_grad,
                                       const edge_list& outputs);

    void queue_callback(std::function<void()> callback);

private:
    Engine() = default;

    void compute_dependencies(Node* root, GraphTask& task, uint64_t min_topo_nr);

    // Evaluates one dequeued function and distributes its outputs. CPU
    // follow-ups go to the queue memoized on the graph; CUDA work goes to the
    // owning device's worker queue.
    void evaluate_function(GraphTask& task, Node* func, InputBuffer& inputs);

    // Routes a follow-up task to a device worker or to the graph's CPU queue.
    void enqueue_task(GraphTask& task, ReadyQueue::NodeTask&& node_task);

    // Entry point shared by device workers and the initiating thread.
    void execute_task(ReadyQueue::NodeTask&& task);

    ReadyQueue* queue_for_device(int device_index);

    void worker_main(ReadyQueue& queue);

    std::mutex queues_mutex_;
    // -1 -> CPU queue; >= 0 -> CUDA device index. Queues are leaked by design
    // (the engine is a process-lifetime singleton; workers may outlive users).
    std::unordered_map<int, ReadyQueue*> ready_queues_;
    std::unordered_map<int, std::thread> device_threads_;

    // Depth of nested execute() calls on this thread. Backed by a
    // file-local thread_local in Engine.cpp: MSVC forbids thread storage
    // duration on members of a dll-interface class.
    static int& nested_depth();
};

} // namespace tpx
} // namespace tensorplay
