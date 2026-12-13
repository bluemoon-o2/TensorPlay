#pragma once

#ifdef USE_CUDA

#include "NCCLContext.h"
#include "Tensor.h"

#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tensorplay::nccl {

struct GroupState;
struct CollectiveState;

// Output copies (including unpacking of coalesced results) are enqueued
// before the completion event, even when the caller discards the Work.
using OutputCopies = std::vector<std::pair<Tensor, Tensor>>;

struct Collective {
    enum class Kind {
        AllReduce, Broadcast, Reduce, AllGather, ReduceScatter, Gather, Scatter,
        Send, Recv, AllToAll, Barrier
    };

    Kind kind;
    Tensor input;
    Tensor output;
    ReduceOp reduction = ReduceOp::Sum;
    int peer = -1;
    std::vector<size_t> send_counts;
    std::vector<size_t> recv_counts;
};

class P10_API WorkNCCL {
public:
    bool isCompleted() const;
    bool wait(int64_t timeout_ms = -1) const;
    void blockCurrentStream() const;
    void abort() const;
    uint64_t sequenceNumber() const;
    int64_t timeoutMs() const;
    std::string error() const;

private:
    friend class ProcessGroupNCCL;
    WorkNCCL(std::shared_ptr<GroupState> group, std::shared_ptr<CollectiveState> work);
    std::shared_ptr<GroupState> group_;
    std::shared_ptr<CollectiveState> work_;
};

// One communicator per local device and process group. Only the group can
// submit or abort. The watchdog owns pending events independently of Work
// handles and never needs to acquire the interpreter lock.
class P10_API ProcessGroupNCCL {
public:
    ProcessGroupNCCL(int rank, int size, const std::string& unique_id,
                    std::string name, int device, int64_t timeout_ms);
    ~ProcessGroupNCCL();
    ProcessGroupNCCL(const ProcessGroupNCCL&) = delete;
    ProcessGroupNCCL& operator=(const ProcessGroupNCCL&) = delete;

    WorkNCCL run(std::vector<Collective> ops, bool async_op, OutputCopies copies = {});
    WorkNCCL allReduce(const Tensor& tensor, ReduceOp op, bool async_op, OutputCopies copies = {});
    std::shared_ptr<ProcessGroupNCCL> split(int color, int key, std::string name,
                                            int64_t timeout_ms);
    void shutdown();
    void abort();
    void setTimeout(int64_t timeout_ms);
    int device() const;
    int rank() const;
    int size() const;
    uint64_t splitCount() const;
    uint64_t sequenceNumber() const;
    std::string error() const;

private:
    explicit ProcessGroupNCCL(std::shared_ptr<GroupState> state);
    std::shared_ptr<GroupState> state_;
    std::mutex shutdown_mutex_;
    std::thread watchdog_;
};

} // namespace tensorplay::nccl
#endif
