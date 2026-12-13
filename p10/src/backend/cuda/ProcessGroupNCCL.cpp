#include "ProcessGroupNCCL.h"

#ifdef USE_CUDA

#include "backend/cuda/CUDADevice.h"
#include "CUDAGraph.h"
#include "Exception.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <limits>
#include <sstream>

namespace tensorplay::nccl {
namespace {

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::milliseconds;
using Kind = Collective::Kind;

bool blockingWait() {
    const char* value = std::getenv("TP_NCCL_BLOCKING_WAIT");
    return value && std::string(value) == "1";
}

const char* operationName(Kind kind, bool batch) {
    switch (kind) {
        case Kind::AllReduce: return batch ? "all_reduce_coalesced" : "all_reduce";
        case Kind::Broadcast: return "broadcast";
        case Kind::Reduce: return "reduce";
        case Kind::AllGather: return batch ? "all_gather_coalesced" : "all_gather";
        case Kind::ReduceScatter: return batch ? "reduce_scatter_coalesced" : "reduce_scatter";
        case Kind::Gather: return "gather";
        case Kind::Scatter: return "scatter";
        case Kind::Send: return batch ? "batch_isend_irecv" : "send";
        case Kind::Recv: return batch ? "batch_isend_irecv" : "recv";
        case Kind::AllToAll: return "all_to_all";
        case Kind::Barrier: return "barrier";
    }
    TP_THROW(ValueError, "Unknown NCCL collective");
}

const Tensor& primary(const Collective& op) {
    return op.kind == Kind::Scatter ? op.output : op.input;
}

void checkTensor(const Tensor& tensor, int device, bool contiguous = true) {
    TP_CHECK(tensor.defined() && tensor.device().is_cuda() &&
             tensor.device().index() == device,
             "NCCL requires CUDA tensors on the process group's device cuda:", device);
    TP_CHECK(!tensor.is_sparse() && (!contiguous || tensor.is_contiguous()),
             "NCCL requires dense contiguous buffers");
}

std::vector<size_t> displacements(const std::vector<size_t>& counts, size_t numel, int size) {
    TP_CHECK(counts.size() == static_cast<size_t>(size),
             "Expected one split size per rank");
    std::vector<size_t> offsets;
    offsets.reserve(counts.size());
    size_t total = 0;
    for (size_t count : counts) {
        TP_CHECK(count <= numel - total, "Split sizes exceed the buffer");
        offsets.push_back(total);
        total += count;
    }
    TP_CHECK(total == numel, "Split sizes must sum to the number of elements");
    return offsets;
}

void validate(Collective& op, int device, int rank, int size) {
    const Tensor& t = primary(op);
    checkTensor(t, device);
    if (op.input.defined()) checkTensor(op.input, device);
    if (op.output.defined()) checkTensor(op.output, device);
    if (op.input.defined() && op.output.defined()) {
        TP_CHECK(op.input.dtype() == op.output.dtype(),
                 "NCCL input and output buffers must have identical dtypes");
    }
    switch (t.dtype()) {
        case DType::Bool:
        case DType::Int8:
        case DType::UInt8:
        case DType::Int32:
        case DType::UInt32:
        case DType::Int64:
        case DType::UInt64:
        case DType::BFloat16:
        case DType::Float16:
        case DType::Float32:
        case DType::Float64:
            break;
        default:
            TP_THROW(TypeError, "Unsupported NCCL dtype ", static_cast<int>(t.dtype()));
    }
    if (op.kind == Kind::AllReduce || op.kind == Kind::Reduce || op.kind == Kind::ReduceScatter) {
        TP_CHECK(op.reduction >= ReduceOp::Sum && op.reduction <= ReduceOp::Max,
                 "Unsupported NCCL reduction");
        if (t.dtype() == DType::Bool) {
            TP_CHECK(op.reduction != ReduceOp::Avg, "Cannot average boolean tensors");
            if (op.reduction == ReduceOp::Sum) op.reduction = ReduceOp::Max;
        }
    }
    if (op.kind == Kind::Broadcast || op.kind == Kind::Reduce || op.kind == Kind::Gather ||
        op.kind == Kind::Scatter || op.kind == Kind::Send || op.kind == Kind::Recv) {
        TP_CHECK(op.peer >= 0 && op.peer < size, "NCCL rank out of range");
    }
    if (op.kind == Kind::AllGather || (op.kind == Kind::Gather && op.peer == rank)) {
        TP_CHECK(op.output.defined() && op.output.numel() % size == 0 &&
                 op.output.numel() / size == op.input.numel(), "Invalid gather output size");
    }
    if (op.kind == Kind::ReduceScatter || (op.kind == Kind::Scatter && op.peer == rank)) {
        TP_CHECK(op.input.defined() && op.output.defined() && op.input.numel() % size == 0 &&
                 op.input.numel() / size == op.output.numel(), "Invalid scatter input size");
    }
    if (op.kind == Kind::AllToAll) {
        TP_CHECK(op.output.defined(), "Missing all-to-all output");
        if (op.send_counts.empty() && op.recv_counts.empty()) {
            TP_CHECK(t.numel() == op.output.numel() && t.numel() % size == 0,
                     "Equal all-to-all splits require equally sized, divisible buffers");
        } else {
            displacements(op.send_counts, t.numel(), size);
            displacements(op.recv_counts, op.output.numel(), size);
        }
    }
}

void launch(const Collective& op, Comm comm, void* stream, int size) {
    const Tensor& t = primary(op);
    void* buffer = t.data_ptr();
    const auto count = static_cast<size_t>(t.numel());
    const auto type = t.dtype();
    switch (op.kind) {
        case Kind::AllReduce:
        case Kind::Barrier:
            nccl::allReduce(buffer, count, type, op.reduction, comm, stream);
            break;
        case Kind::Broadcast:
            broadcast(buffer, count, type, op.peer, comm, stream);
            break;
        case Kind::Reduce:
            reduce(buffer, count, type, op.reduction, op.peer, comm, stream);
            break;
        case Kind::AllGather:
            allGather(buffer, op.output.data_ptr(), count, type, comm, stream);
            break;
        case Kind::ReduceScatter:
            reduceScatter(buffer, op.output.data_ptr(), op.output.numel(), type,
                          op.reduction, comm, stream);
            break;
        case Kind::Gather:
            gather(buffer, op.output.defined() ? op.output.data_ptr() : nullptr,
                   count, type, op.peer, comm, stream);
            break;
        case Kind::Scatter:
            scatter(op.input.defined() ? op.input.data_ptr() : nullptr, buffer,
                    count, type, op.peer, comm, stream);
            break;
        case Kind::Send:
            send(buffer, count, type, op.peer, comm, stream);
            break;
        case Kind::Recv:
            recv(buffer, count, type, op.peer, comm, stream);
            break;
        case Kind::AllToAll:
            if (op.send_counts.empty() && op.recv_counts.empty()) {
                allToAllSingleEqualSplit(buffer, op.output.data_ptr(), count, type, comm, stream);
            } else {
                auto src = displacements(op.send_counts, count, size);
                auto dst = displacements(op.recv_counts, op.output.numel(), size);
                allToAllSingleUnequalSplit(buffer, op.send_counts.data(), src.data(),
                                           op.output.data_ptr(), op.recv_counts.data(), dst.data(),
                                           t.itemsize(), type, comm, stream);
            }
            break;
    }
}

void launchBatch(const std::vector<Collective>& ops, Comm comm, void* stream, int size) {
    if (ops.size() == 1) {
        launch(ops.front(), comm, stream, size);
        return;
    }
    groupStart();
    try {
        for (const auto& op : ops) launch(op, comm, stream, size);
    } catch (...) {
        try { groupEnd(); } catch (...) {}
        throw;
    }
    groupEnd();
}

} // namespace

struct CollectiveState {
    uint64_t sequence = 0;
    uint64_t trace = 0;
    const char* name = nullptr;
    Clock::time_point start = Clock::now();
    int64_t timeout_ms = 0;
    cuda::CUDAEvent end;
    bool barrier = false;
    bool captured = false;
    bool completed = false;
    // A nonblocking launch can still be scheduling its kernels when the
    // submission returns. The end event (and any output copies) must follow
    // those kernels on the communication stream, so they stay deferred here
    // until the watchdog observes the launch has settled.
    bool launched = false;
    OutputCopies copies;
};

struct GroupState {
    const std::string name;
    const int device;
    const int rank;
    const int size;
    const bool blocking = blockingWait();
    const cuda::CUDAStream stream;
    cuda::CUDAEvent ready;
    Comm comm = nullptr;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<CollectiveState>> pending;
    int64_t timeout_ms;
    uint64_t sequence = 0;
    uint64_t splits = 0;
    bool closing = false;
    std::string error;

    GroupState(std::string name, int device, int rank, int size, int64_t timeout)
        : name(std::move(name)), device(device), rank(rank), size(size),
          stream(cuda::getStreamFromPool(0, device)), timeout_ms(timeout) {
        TP_CHECK(size > 0 && rank >= 0 && rank < size, "Invalid process group rank or size");
        TP_CHECK(timeout >= 0, "Process group timeout must be non-negative");
    }

    ~GroupState() {
        // Also covers exceptions during communicator or thread initialization.
        if (comm && !cuda::isInBadFork()) {
            try {
                cuda::CUDAGuard guard(device);
                commAbort(comm);
            } catch (...) {}
        }
    }

    void checkOpen() const {
        if (!error.empty()) TP_THROW(RuntimeError, error);
        TP_CHECK(comm && !closing, "NCCL process group has been shut down");
    }

    std::string describe(const CollectiveState& work) const {
        std::ostringstream out;
        out << "NCCL group " << name << " rank " << rank << " device " << device
            << " sequence " << work.sequence << " " << work.name;
        return out.str();
    }

    // The communicator and all entries in pending are protected by mutex.
    // Once failed, no thread can submit to or destroy this communicator again.
    void fail(const std::string& reason, const CollectiveState* culprit = nullptr,
              const char* state = "error") {
        if (!error.empty()) return;
        error = reason;
        for (const auto& work : pending) {
            recordCollectiveEnd(work->trace, work.get() == culprit ? state : "aborted");
        }
        pending.clear();
        closing = true;
        changed.notify_all();
        if (Comm old = std::exchange(comm, nullptr)) {
            try {
                cuda::CUDAGuard guard(device);
                commAbort(old);
            } catch (const std::exception& e) {
                error += std::string(" (abort failed: ") + e.what() + ")";
            }
        }
    }

    void timeout(const CollectiveState& work, int64_t ms) {
        fail(describe(work) + " timed out after " + std::to_string(ms) + " ms", &work, "timeout");
    }

    void poll() {
        if (pending.empty() || !error.empty() || cuda::isCapturing()) return;
        try {
            checkAsyncError(comm);
            // The communicator reports one async state for every submission:
            // once it leaves ncclInProgress, all earlier launches have
            // settled and their kernels sit on the ordered stream. Record
            // the deferred output copies and end events in submission order
            // before querying completion.
            if (!pending.front()->launched &&
                !isInProgressCode(commGetAsyncError(comm))) {
                cuda::CUDAGuard guard(device);
                cuda::CUDAStreamGuard stream_guard(stream);
                for (auto& work : pending) {
                    if (work->launched) break;
                    for (auto& copy : work->copies) copy.first.copy_(copy.second);
                    work->copies.clear();
                    work->end.record(stream);
                    work->launched = true;
                }
            }
            // All ordinary operations end on the same ordered stream. Stop at
            // the first incomplete event, but check deadlines independently
            // because the timeout can change between submissions.
            while (!pending.empty() && pending.front()->launched &&
                   pending.front()->end.query()) {
                const auto& work = pending.front();
                work->completed = true;
                recordCollectiveEnd(work->trace);
                pending.pop_front();
                changed.notify_all();
            }
            const auto now = Clock::now();
            for (const auto& work : pending) {
                if (now - work->start >= Milliseconds(work->timeout_ms)) {
                    timeout(*work, work->timeout_ms);
                    return;
                }
            }
        } catch (const std::exception& e) {
            if (!pending.empty()) {
                const auto& work = pending.front();
                fail(describe(*work) + " failed: " + e.what(), work.get());
            }
        }
    }

    void monitor() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock, [&] { return closing || !pending.empty(); });
            if (closing && pending.empty()) break;
            poll();
            if (!pending.empty()) changed.wait_for(lock, Milliseconds(5));
        }
    }
};

WorkNCCL::WorkNCCL(std::shared_ptr<GroupState> group, std::shared_ptr<CollectiveState> work)
    : group_(std::move(group)), work_(std::move(work)) {}

bool WorkNCCL::isCompleted() const {
    std::lock_guard<std::mutex> lock(group_->mutex);
    if (work_->captured) return !cuda::isCapturing() && work_->end.query();
    if (!work_->completed) group_->poll();
    return work_->completed || !group_->error.empty();
}

void WorkNCCL::blockCurrentStream() const {
    {
        std::lock_guard<std::mutex> lock(group_->mutex);
        if (!work_->completed && !group_->error.empty()) TP_THROW(RuntimeError, group_->error);
    }
    work_->end.block(cuda::getCurrentCUDAStream(group_->device));
}

bool WorkNCCL::wait(int64_t timeout_ms) const {
    const bool host_wait = work_->barrier || group_->blocking || timeout_ms >= 0;
    if (host_wait) {
        TP_CHECK(!work_->captured, "Host waits are unavailable during CUDA graph capture");
        std::unique_lock<std::mutex> lock(group_->mutex);
        while (!work_->completed && group_->error.empty()) {
            group_->poll();
            if (work_->completed || !group_->error.empty()) break;
            if (timeout_ms >= 0 && Clock::now() - work_->start >= Milliseconds(timeout_ms)) {
                group_->timeout(*work_, timeout_ms);
                break;
            }
            group_->changed.wait_for(lock, Milliseconds(1));
        }
    } else if (!work_->captured) {
        // The caller stream can only wait on an event that exists. When the
        // launch has not settled yet, wait for the watchdog to record it;
        // completion itself stays on the stream.
        std::unique_lock<std::mutex> lock(group_->mutex);
        while (!work_->launched && group_->error.empty()) {
            group_->poll();
            if (work_->launched || !group_->error.empty()) break;
            if (Clock::now() - work_->start >= Milliseconds(work_->timeout_ms)) {
                group_->timeout(*work_, work_->timeout_ms);
                break;
            }
            group_->changed.wait_for(lock, Milliseconds(1));
        }
    }
    blockCurrentStream();
    {
        // Drain finished work so the trace records completion promptly even
        // when the caller never queries the handle again.
        std::lock_guard<std::mutex> lock(group_->mutex);
        group_->poll();
    }
    return true;
}

void WorkNCCL::abort() const {
    std::lock_guard<std::mutex> lock(group_->mutex);
    if (!work_->completed) group_->fail(group_->describe(*work_) + " was aborted");
}

uint64_t WorkNCCL::sequenceNumber() const { return work_->sequence; }

int64_t WorkNCCL::timeoutMs() const { return work_->timeout_ms; }

std::string WorkNCCL::error() const {
    std::lock_guard<std::mutex> lock(group_->mutex);
    return work_->completed ? "" : group_->error;
}

ProcessGroupNCCL::ProcessGroupNCCL(int rank, int size, const std::string& unique_id,
                                   std::string name, int device, int64_t timeout_ms) {
    TP_CHECK(available(), "This build does not provide NCCL");
    TP_CHECK(unique_id.size() == kUniqueIdBytes, "Invalid NCCL unique ID size");
    TP_CHECK(!cuda::isCapturing(), "Initialize the NCCL group before CUDA graph capture");
    cuda::CUDAGuard guard(device);
    state_ = std::make_shared<GroupState>(std::move(name), device, rank, size, timeout_ms);
    const auto* id = reinterpret_cast<const uint8_t*>(unique_id.data());
    state_->comm = commInitRankConfig(rank, size, id, false, 0, -1, -1, timeout_ms);
    watchdog_ = std::thread(&GroupState::monitor, state_);
}

ProcessGroupNCCL::ProcessGroupNCCL(std::shared_ptr<GroupState> state)
    : state_(std::move(state)), watchdog_(&GroupState::monitor, state_) {}

ProcessGroupNCCL::~ProcessGroupNCCL() {
    // Implicit teardown must not wait for a peer that may already have exited.
    if (cuda::isInBadFork()) {
        if (watchdog_.joinable()) watchdog_.detach();
        return;
    }
    try {
        abort();
        shutdown();
    } catch (...) {}
}

WorkNCCL ProcessGroupNCCL::allReduce(const Tensor& tensor, ReduceOp op, bool async_op,
                                     OutputCopies copies) {
    return run({{Kind::AllReduce, tensor, {}, op}}, async_op, std::move(copies));
}

WorkNCCL ProcessGroupNCCL::run(std::vector<Collective> ops, bool async_op,
                                OutputCopies copies) {
    auto& group = *state_;
    TP_CHECK(!ops.empty(), "Cannot submit an empty NCCL batch");
    int64_t numel = 0;
    for (auto& op : ops) {
        validate(op, group.device, group.rank, group.size);
        numel += primary(op).numel();
    }
    for (const auto& copy : copies) {
        checkTensor(copy.first, group.device, false);
        checkTensor(copy.second, group.device, false);
        TP_CHECK(copy.first.numel() == copy.second.numel() && copy.first.dtype() == copy.second.dtype(),
                 "NCCL output copy requires matching element counts and dtypes");
    }
    const auto& first = ops.front();
    auto work = std::make_shared<CollectiveState>();
    work->name = operationName(first.kind, ops.size() > 1);
    work->barrier = first.kind == Kind::Barrier;
    cuda::CUDAGuard guard(group.device);
    const auto caller = cuda::getCurrentCUDAStream(group.device);
    if (caller.stream()) {
        cudaStreamCaptureStatus status;
        cuda::checkCuda(cudaStreamIsCapturing(caller.stream(), &status), "cudaStreamIsCapturing");
        work->captured = status != cudaStreamCaptureStatusNone;
    }
    TP_CHECK(!work->captured || (!work->barrier && !group.blocking),
             "A host-blocking NCCL operation cannot be captured in a CUDA graph");
    // A captured call stays entirely within the caller's graph. Ordinary
    // calls share one ordered stream, including grouped point-to-point work.
    const auto stream = work->captured ? caller : group.stream;
    {
        std::lock_guard<std::mutex> lock(group.mutex);
        group.checkOpen();
        work->sequence = ++group.sequence;
        work->timeout_ms = group.timeout_ms;
        work->trace = recordCollectiveStart(
            group.name, work->name, group.comm, group.device, numel,
            static_cast<int>(primary(first).dtype()));
        try {
            if (stream.stream() != caller.stream()) {
                group.ready.record(caller);
                group.ready.block(stream);
            }
            cuda::CUDAStreamGuard stream_guard(stream);
            // Accessing storage under the stream guard registers every input
            // and output on the communication stream, including temporaries.
            launchBatch(ops, group.comm, reinterpret_cast<void*>(stream.stream()), group.size);
            // A nonblocking group end can return while the kernels are still
            // being scheduled. The end event and output copies must follow
            // those kernels on the stream, so a launch that has not settled
            // yet leaves them to the watchdog. Only a captured launch must
            // settle inside the capture itself; its connections are already
            // established by the warmup outside capture.
            int code = commGetAsyncError(group.comm);
            if (work->captured) {
                while (isInProgressCode(code)) {
                    if (Clock::now() - work->start >= Milliseconds(work->timeout_ms)) {
                        recordCollectiveEnd(work->trace, "timeout");
                        group.timeout(*work, work->timeout_ms);
                        TP_THROW(RuntimeError, group.error);
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    code = commGetAsyncError(group.comm);
                }
            }
            TP_CHECK(!code || isInProgressCode(code),
                     "Asynchronous NCCL error: ", errorString(code));
            if (!isInProgressCode(code)) {
                for (auto& copy : copies) copy.first.copy_(copy.second);
                work->end.record(stream);
                work->launched = true;
            } else {
                work->copies = std::move(copies);
            }
            if (work->captured) {
                recordCollectiveEnd(work->trace, "captured");
            } else {
                const bool wake = group.pending.empty();
                group.pending.push_back(work);
                if (wake) group.changed.notify_all();
            }
        } catch (const std::exception& e) {
            if (group.error.empty()) {
                recordCollectiveEnd(work->trace, "error");
                group.fail(group.describe(*work) + " launch failed: " + e.what());
            }
            TP_THROW(RuntimeError, group.error);
        }
    }
    WorkNCCL handle(state_, std::move(work));
    if (!async_op) handle.wait();
    return handle;
}

std::shared_ptr<ProcessGroupNCCL> ProcessGroupNCCL::split(
    int color, int key, std::string name, int64_t timeout_ms) {
    auto& parent = *state_;
    TP_CHECK(supportsCommSplit(), "Communicator splitting requires NCCL 2.18 or newer");
    TP_CHECK(timeout_ms >= 0, "Process group timeout must be non-negative");
    TP_CHECK(!cuda::isCapturing(), "Cannot split a process group during CUDA graph capture");
    cuda::CUDAGuard guard(parent.device);
    std::lock_guard<std::mutex> lock(parent.mutex);
    parent.checkOpen();
    Comm child = nullptr;
    try {
        child = commSplit(parent.comm, color, key, false, 0, timeout_ms);
        ++parent.splits;
    } catch (const std::exception& e) {
        parent.fail("NCCL group " + parent.name + " split failed: " + e.what());
        throw;
    }
    if (color < 0) return nullptr;
    std::shared_ptr<GroupState> state;
    try {
        state = std::make_shared<GroupState>(std::move(name), parent.device,
                                              commUserRank(child), commCount(child), timeout_ms);
    } catch (...) {
        commAbort(child);
        throw;
    }
    state->comm = child;
    return std::shared_ptr<ProcessGroupNCCL>(new ProcessGroupNCCL(std::move(state)));
}

void ProcessGroupNCCL::shutdown() {
    std::lock_guard<std::mutex> shutting_down(shutdown_mutex_);
    auto& group = *state_;
    {
        std::lock_guard<std::mutex> lock(group.mutex);
        group.closing = true;
        group.changed.notify_all();
    }
    if (watchdog_.joinable()) watchdog_.join();
    std::lock_guard<std::mutex> lock(group.mutex);
    if (group.comm) {
        cuda::CUDAGuard guard(group.device);
        commDestroy(std::exchange(group.comm, nullptr));
    }
}

void ProcessGroupNCCL::abort() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->comm) state_->fail("NCCL group " + state_->name + " was aborted");
}

void ProcessGroupNCCL::setTimeout(int64_t timeout_ms) {
    TP_CHECK(timeout_ms >= 0, "Process group timeout must be non-negative");
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->checkOpen();
    state_->timeout_ms = timeout_ms;
}

int ProcessGroupNCCL::device() const { return state_->device; }
int ProcessGroupNCCL::rank() const { return state_->rank; }
int ProcessGroupNCCL::size() const { return state_->size; }

uint64_t ProcessGroupNCCL::splitCount() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->splits;
}

uint64_t ProcessGroupNCCL::sequenceNumber() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->sequence;
}

std::string ProcessGroupNCCL::error() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->error;
}

} // namespace tensorplay::nccl
#endif
