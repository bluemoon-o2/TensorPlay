#include "ProcessGroupNCCL.h"

#ifdef USE_CUDA

#include "backend/cuda/CUDADevice.h"
#include "CUDAGraph.h"
#include "Exception.h"
#include "MemorySnapshot.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <future>
#include <limits>
#include <optional>
#include <sstream>
#include <unordered_map>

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
        case DType::Float8_e4m3fn:
        case DType::Float8_e5m2:
        case DType::ComplexFloat:
        case DType::ComplexDouble:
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
        } else if (t.dtype() == DType::ComplexFloat || t.dtype() == DType::ComplexDouble) {
            TP_CHECK(op.reduction == ReduceOp::Sum || op.reduction == ReduceOp::Avg,
                     "NCCL reductions on complex tensors only support Sum and Avg");
        } else if (t.dtype() == DType::Float8_e4m3fn || t.dtype() == DType::Float8_e5m2) {
            TP_CHECK(nccl::supportsFp8Reduction(),
                     "NCCL FP8 reductions require NCCL 2.24 or newer on compute capability >= 9.0 (SM90+) devices");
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
    DType wire_type = t.dtype();
    size_t wire_scale = 1;
    if (wire_type == DType::ComplexFloat) {
        wire_type = DType::Float32;
        wire_scale = 2;
    } else if (wire_type == DType::ComplexDouble) {
        wire_type = DType::Float64;
        wire_scale = 2;
    }
    const size_t wire_count = count * wire_scale;
    switch (op.kind) {
        case Kind::AllReduce:
        case Kind::Barrier:
            nccl::allReduce(buffer, wire_count, wire_type, op.reduction, comm, stream);
            break;
        case Kind::Broadcast:
            broadcast(buffer, wire_count, wire_type, op.peer, comm, stream);
            break;
        case Kind::Reduce:
            reduce(buffer, wire_count, wire_type, op.reduction, op.peer, comm, stream);
            break;
        case Kind::AllGather:
            allGather(buffer, op.output.data_ptr(), wire_count, wire_type, comm, stream);
            break;
        case Kind::ReduceScatter:
            reduceScatter(buffer, op.output.data_ptr(),
                          static_cast<size_t>(op.output.numel()) * wire_scale,
                          wire_type, op.reduction, comm, stream);
            break;
        case Kind::Gather:
            gather(buffer, op.output.defined() ? op.output.data_ptr() : nullptr,
                   wire_count, wire_type, op.peer, comm, stream);
            break;
        case Kind::Scatter:
            scatter(op.input.defined() ? op.input.data_ptr() : nullptr, buffer,
                    wire_count, wire_type, op.peer, comm, stream);
            break;
        case Kind::Send:
            send(buffer, wire_count, wire_type, op.peer, comm, stream);
            break;
        case Kind::Recv:
            recv(buffer, wire_count, wire_type, op.peer, comm, stream);
            break;
        case Kind::AllToAll:
            if (op.send_counts.empty() && op.recv_counts.empty()) {
                allToAllSingleEqualSplit(buffer, op.output.data_ptr(), wire_count, wire_type, comm, stream);
            } else {
                auto src = displacements(op.send_counts, count, size);
                auto dst = displacements(op.recv_counts, op.output.numel(), size);
                if (wire_scale != 1) {
                    std::vector<size_t> scaled_send(op.send_counts.size());
                    std::vector<size_t> scaled_recv(op.recv_counts.size());
                    for (size_t i = 0; i < scaled_send.size(); ++i) {
                        scaled_send[i] = op.send_counts[i] * wire_scale;
                        src[i] *= wire_scale;
                    }
                    for (size_t i = 0; i < scaled_recv.size(); ++i) {
                        scaled_recv[i] = op.recv_counts[i] * wire_scale;
                        dst[i] *= wire_scale;
                    }
                    allToAllSingleUnequalSplit(buffer, scaled_send.data(), src.data(),
                                               op.output.data_ptr(), scaled_recv.data(), dst.data(),
                                               t.itemsize() / wire_scale, wire_type, comm, stream);
                } else {
                    allToAllSingleUnequalSplit(buffer, op.send_counts.data(), src.data(),
                                               op.output.data_ptr(), op.recv_counts.data(), dst.data(),
                                               t.itemsize(), wire_type, comm, stream);
                }
            }
            break;
    }
}

// Returns whether the launch is still being scheduled. Every batch runs
// inside an explicit group so the group-end code covers single operations
// too; it is the only race-free signal of launch state at submission time.
bool launchBatch(const std::vector<Collective>& ops, Comm comm, void* stream, int size) {
    groupStart();
    try {
        for (const auto& op : ops) launch(op, comm, stream, size);
    } catch (...) {
        try { groupEnd(); } catch (...) {}
        throw;
    }
    return groupEndPending();
}

} // namespace


struct CollectiveState {
    uint64_t sequence = 0;
    uint64_t trace = 0;
    const char* name = nullptr;
    Clock::time_point start = Clock::now();
    int64_t timeout_ms = 0;
    std::optional<cuda::CUDAEvent> end;
    bool barrier = false;
    bool captured = false;
    bool completed = false;
    // Set once the launch has settled and the end event is recorded; until
    // then the watchdog only checks the deadline (a stuck launch is aborted
    // from there, which unblocks the submitting thread).
    bool launched = false;
};

struct GroupState {
    const std::string name;
    const int device;
    const int rank;
    const int size;
    const bool blocking = blockingWait();
    const cuda::CUDAStream stream;
    Comm comm = nullptr;
    std::mutex mutex;
    // Serializes submissions so sequence numbers match launch order across
    // ranks; held outside `mutex` so the watchdog can abort a stuck launch.
    std::mutex launch_mutex;
    // Reused under `launch_mutex` to order `stream` after `caller` without
    // per-collective cudaEventCreate/cudaEventDestroy overhead.
    cuda::CUDAEvent ready_event;
    // Pool of non-timing CUDAEvents recycled once collectives complete.
    std::vector<cuda::CUDAEvent> event_pool;
    std::condition_variable changed;
    std::deque<std::shared_ptr<CollectiveState>> pending;
    int64_t timeout_ms;
    uint64_t sequence = 0;
    uint64_t splits = 0;
    bool closing = false;
    std::string error;

    // User-buffer registrations for zero-copy collectives. `commRegister`
    // handles belong to this communicator, so both maps are dropped whenever
    // the communicator fails or is retired.
    struct MemRegistration {
        void* ptr = nullptr;
        size_t size = 0;
        void* handle = nullptr;
        uint64_t pool_id = 0;
    };
    std::unordered_map<uint64_t, MemRegistration> mem_regs;
    std::unordered_map<void*, uint64_t> mem_reg_by_ptr;
    uint64_t next_mem_reg = 0;
    std::shared_ptr<cuda::CUDAPluggableAllocator> mem_allocator;

    GroupState(std::string name, int device, int rank, int size, int64_t timeout)
        : name(std::move(name)), device(device), rank(rank), size(size),
          stream(cuda::getStreamFromPool(-1, device)), timeout_ms(timeout) {
        TP_CHECK(size > 0 && rank >= 0 && rank < size, "Invalid process group rank or size");
        TP_CHECK(timeout >= 0, "Process group timeout must be non-negative");
        event_pool.reserve(32);
    }

    cuda::CUDAEvent acquireEndEventLocked() {
        if (!event_pool.empty()) {
            cuda::CUDAEvent ev = std::move(event_pool.back());
            event_pool.pop_back();
            return ev;
        }
        return cuda::CUDAEvent(false, false, false);
    }

    void releaseEndEventLocked(std::optional<cuda::CUDAEvent>& ev) {
        if (!ev.has_value()) return;
        if (event_pool.size() < 128) {
            event_pool.push_back(std::move(*ev));
        }
        ev.reset();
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

    // Caller holds `mutex`. Registering an address that is already covered is
    // idempotent, so re-registering a pool after new allocations is safe.
    uint64_t registerBufferLocked(void* ptr, size_t size, uint64_t pool_id) {
        if (auto it = mem_reg_by_ptr.find(ptr); it != mem_reg_by_ptr.end()) {
            const auto& reg = mem_regs.at(it->second);
            TP_CHECK(size <= reg.size,
                     "buffer at ", ptr, " is already registered with ",
                     reg.size, " bytes, which does not cover ", size);
            return it->second;
        }
        void* handle = commRegister(comm, ptr, size);
        const uint64_t id = ++next_mem_reg;
        mem_regs.emplace(id, MemRegistration{ptr, size, handle, pool_id});
        mem_reg_by_ptr.emplace(ptr, id);
        return id;
    }

    void deregisterBufferLocked(uint64_t id) {
        auto it = mem_regs.find(id);
        if (it == mem_regs.end()) return;
        void* handle = it->second.handle;
        mem_reg_by_ptr.erase(it->second.ptr);
        mem_regs.erase(it);
        try {
            commDeregister(comm, handle);
        } catch (const std::exception& e) {
            TP_WARN("NCCL buffer deregistration failed: ", e.what());
        }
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
        // Dump flight recorder diagnostics before aborting if an output file
        // prefix is configured via environment variable.
        if (isFlightRecorderEnabled()) {
            const char* dump_prefix = std::getenv("TP_NCCL_DEBUG_INFO_TEMP_FILE");
            if (!dump_prefix || !dump_prefix[0]) {
                dump_prefix = std::getenv("TP_FLIGHT_RECORDER_DUMP_PATH");
            }
            if (dump_prefix && dump_prefix[0]) {
                try {
                    const std::string path =
                        std::string(dump_prefix) + std::to_string(rank);
                    std::ofstream out(path, std::ios::out | std::ios::trunc);
                    if (out) {
                        out << dumpFlightRecorderJson(/*only_active=*/false);
                    }
                } catch (...) {
                    // Best-effort diagnostics only; always proceed to abort.
                }
            }
        }
        // The abort below invalidates every registration handle.
        mem_regs.clear();
        mem_reg_by_ptr.clear();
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
            // All ordinary operations end on the same ordered stream. Stop at
            // the first incomplete event, but check deadlines independently
            // because the timeout can change between submissions. Works whose
            // launch has not settled have no end event yet; their deadline is
            // still enforced below, and the abort unblocks the submitter.
            while (!pending.empty() && pending.front()->launched &&
                   (!pending.front()->end || pending.front()->end->query())) {
                const auto& work = pending.front();
                work->completed = true;
                releaseEndEventLocked(work->end);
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
    if (work_->completed) return true;
    if (work_->captured) {
        return !cuda::isCapturing() && (!work_->end || work_->end->query());
    }
    group_->poll();
    return work_->completed || !group_->error.empty();
}

void WorkNCCL::blockCurrentStream() const {
    std::lock_guard<std::mutex> lock(group_->mutex);
    if (!work_->completed && !group_->error.empty()) TP_THROW(RuntimeError, group_->error);
    if (work_->completed || !work_->end) return;
    work_->end->block(cuda::getCurrentCUDAStream(group_->device));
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
        // launch has not settled yet, wait for it (or the deadline) first;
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
    if (host_wait || isFlightRecorderEnabled()) {
        // Drain finished work promptly when host-waiting or tracing. On the
        // async stream-wait hot path, the background watchdog polls and
        // recycles events without adding driver queries to the submit thread.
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
    // Blocking communicator: a group end returns only once the kernels are
    // on the stream, which is what makes the completion event ordering safe.
    // A launch that cannot settle is unblocked by the watchdog's abort.
    state_->comm = commInitRankConfig(rank, size, id, true, 0, -1, -1, timeout_ms);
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
    std::lock_guard<std::mutex> launching(group.launch_mutex);
    {
        std::lock_guard<std::mutex> lock(group.mutex);
        group.checkOpen();
        work->sequence = ++group.sequence;
        work->timeout_ms = group.timeout_ms;
        work->end.emplace(group.acquireEndEventLocked());
        work->trace = recordCollectiveStart(
            group.name, work->name, group.comm, group.device, numel,
            static_cast<int>(primary(first).dtype()));
        // Register before launching: a launch that cannot settle (an absent
        // peer) must be visible to the watchdog, whose abort unblocks it.
        if (!work->captured) {
            const bool wake = group.pending.empty();
            group.pending.push_back(work);
            if (wake) group.changed.notify_all();
        }
    }
    try {
        if (stream.stream() != caller.stream()) {
            group.ready_event.record(caller);
            group.ready_event.block(stream);
        }
        cuda::CUDAStreamGuard stream_guard(stream);
        // Accessing storage under the stream guard registers every input
        // and output on the communication stream, including temporaries.
        // The communicator is blocking: the group end returns only once the
        // kernels sit on the stream, so the end event recorded afterwards
        // cannot overtake them. The launch mutex keeps sequence order equal
        // to launch order, which the peer ranks match against.
        launchBatch(ops, group.comm, reinterpret_cast<void*>(stream.stream()), group.size);
        for (auto& copy : copies) copy.first.copy_(copy.second);
        work->end->record(stream);
        std::lock_guard<std::mutex> lock(group.mutex);
        work->launched = true;
        if (work->captured) {
            recordCollectiveEnd(work->trace, "captured");
        }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(group.mutex);
        if (group.error.empty()) {
            recordCollectiveEnd(work->trace, "error");
            group.fail(group.describe(*work) + " launch failed: " + e.what());
        }
        if (async_op && !work->captured) {
            // The group is already failed (watchdog deadline or launch
            // error): hand back the failed handle so wait() and
            // is_completed() surface the error to the async caller.
            return WorkNCCL(state_, std::move(work));
        }
        TP_THROW(RuntimeError, group.error);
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
        // Keep the split child communicator blocking so group-end completion
        // event ordering matches communicators created by the constructor.
        child = commSplit(parent.comm, color, key, true, 0, timeout_ms);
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
    Comm comm = nullptr;
    std::vector<void*> reg_handles;
    {
        std::lock_guard<std::mutex> lock(group.mutex);
        group.closing = true;
        // Drop pending work so the watchdog exits; the communicator itself
        // is retired below, outside the lock.
        for (const auto& work : group.pending) {
            recordCollectiveEnd(work->trace, "aborted");
        }
        group.pending.clear();
        for (const auto& [id, reg] : group.mem_regs) {
            (void)id;
            if (reg.handle) reg_handles.push_back(reg.handle);
        }
        group.mem_regs.clear();
        group.mem_reg_by_ptr.clear();
        comm = std::exchange(group.comm, nullptr);
        group.changed.notify_all();
    }
    if (watchdog_.joinable()) watchdog_.join();
    if (!comm) return;
    // A graceful destroy can wait on a peer that is itself tearing down, and
    // on some NCCL releases both finalize and abort block indefinitely once
    // the communicator has been used inside a CUDA graph: the transport
    // proxy waits on events that will never be recorded again. Attempt the
    // abort on a helper thread and leak the communicator rather than hang
    // the teardown when it does not retire promptly.
    const int device = group.device;
    auto retired = std::make_shared<std::promise<void>>();
    auto future = retired->get_future();
    std::thread([comm, device, reg_handles, retired] {
        try {
            cuda::CUDAGuard guard(device);
            for (void* handle : reg_handles) {
                try {
                    commDeregister(comm, handle);
                } catch (...) {
                }
            }
            commAbort(comm);
        } catch (...) {
        }
        retired->set_value();
    }).detach();
    if (future.wait_for(std::chrono::seconds(5)) == std::future_status::timeout) {
        TP_WARN("NCCL communicator did not retire within 5s; leaking it. ",
                "This is known to happen after CUDA graph capture on some ",
                "NCCL versions.");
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

namespace {

// Buffers currently owned by a private pool. A pool backed by a pluggable
// allocator bypasses the caching allocator, so its live allocations are the
// authoritative list; a native pool is described by its snapshotted segments.
std::vector<std::pair<void*, size_t>> pool_ranges(
    int device, uint64_t pool_id,
    const std::shared_ptr<cuda::CUDAPluggableAllocator>& allocator) {
    std::vector<std::pair<void*, size_t>> ranges;
    if (allocator) {
        ranges = allocator->allocations();
        return ranges;
    }
    for (const auto& segment : cuda::memory_snapshot(device)) {
        if (segment.pool_id == pool_id && segment.total_size > 0) {
            ranges.emplace_back(segment.address, segment.total_size);
        }
    }
    return ranges;
}

}  // namespace

uint64_t ProcessGroupNCCL::registerMem(const Tensor& tensor) {
    auto& group = *state_;
    checkTensor(tensor, group.device);
    const size_t size = static_cast<size_t>(tensor.numel()) * tensor.itemsize();
    TP_CHECK(size > 0, "Cannot register an empty NCCL buffer");
    cuda::CUDAGuard guard(group.device);
    std::lock_guard<std::mutex> lock(group.mutex);
    group.checkOpen();
    return group.registerBufferLocked(tensor.data_ptr(), size, 0);
}

void ProcessGroupNCCL::deregisterMem(uint64_t handle) {
    auto& group = *state_;
    std::lock_guard<std::mutex> lock(group.mutex);
    TP_CHECK(group.mem_regs.count(handle) != 0,
             "Unknown NCCL memory registration handle ", handle);
    group.deregisterBufferLocked(handle);
}

void ProcessGroupNCCL::registerMemPool(
    uint64_t pool_id, int device,
    std::shared_ptr<cuda::CUDAPluggableAllocator> allocator) {
    auto& group = *state_;
    TP_CHECK(pool_id != 0, "register_mem_pool requires a private memory pool");
    TP_CHECK(device == group.device,
             "Memory pool lives on cuda:", device, " but the group is on cuda:",
             group.device);
    cuda::CUDAGuard guard(group.device);
    const auto ranges = pool_ranges(group.device, pool_id, allocator);
    std::lock_guard<std::mutex> lock(group.mutex);
    group.checkOpen();
    for (const auto& [ptr, size] : ranges) {
        if (ptr && size) group.registerBufferLocked(ptr, size, pool_id);
    }
}

void ProcessGroupNCCL::deregisterMemPool(
    uint64_t pool_id, int device,
    std::shared_ptr<cuda::CUDAPluggableAllocator>) {
    auto& group = *state_;
    TP_CHECK(device == group.device,
             "Memory pool lives on cuda:", device, " but the group is on cuda:",
             group.device);
    cuda::CUDAGuard guard(group.device);
    std::lock_guard<std::mutex> lock(group.mutex);
    std::vector<uint64_t> ids;
    for (const auto& [id, reg] : group.mem_regs) {
        if (reg.pool_id == pool_id) ids.push_back(id);
    }
    for (uint64_t id : ids) group.deregisterBufferLocked(id);
}

std::shared_ptr<cuda::CUDAPluggableAllocator> ProcessGroupNCCL::memAllocator() {
    TP_CHECK(supportsTensorAlloc(),
             "The NCCL memory allocator requires NCCL 2.19 or newer");
    auto& group = *state_;
    std::lock_guard<std::mutex> lock(group.mutex);
    group.checkOpen();
    if (!group.mem_allocator) {
        group.mem_allocator = createNcclMemAllocator();
    }
    return group.mem_allocator;
}

bool ProcessGroupNCCL::supportsTensorAlloc() const {
    return supportsUserBufferRegistration();
}

int ProcessGroupNCCL::device() const { return state_->device; }
int ProcessGroupNCCL::rank() const { return state_->rank; }
int ProcessGroupNCCL::size() const { return state_->size; }
const cuda::CUDAStream& ProcessGroupNCCL::stream() const { return state_->stream; }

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
