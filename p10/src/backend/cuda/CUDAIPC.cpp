#include "backend/cuda/CUDAIPC.h"

#ifdef TP_HAS_CUDA_IPC

#include "backend/cuda/CUDADevice.h"
#include "CUDAGraph.h"
#include "Exception.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <new>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace tensorplay::cuda {
namespace {

// One ticket per send. Its random name is the only object transported by
// the queue. The storage and its ready event live until the last receiver
// has finished using the bytes, independently of the sender's tensor.
constexpr char kPrefix[] = "/tp-cuda-ipc-";
constexpr uint64_t kMagic = 0x5450495043000001ULL;
constexpr size_t kEventLimit = 1000;
static_assert(std::atomic<int>::is_always_lock_free);

struct Ticket {
    uint64_t magic = kMagic;
    pid_t producer = getpid();
    cudaIpcMemHandle_t memory{};
    cudaIpcEventHandle_t ready{};
    size_t segment_bytes = 0;
    size_t offset = 0;
    size_t storage_bytes = 0;
    bool has_event = false;
    std::atomic<int> unclaimed{0};
    std::atomic<int> remaining{0};
};

std::string ticketName() {
    unsigned char nonce[16];
    ssize_t n;
    do {
        n = getrandom(nonce, sizeof(nonce), 0);
    } while (n < 0 && errno == EINTR);
    TP_CHECK(n == sizeof(nonce), "Could not generate CUDA IPC ticket");
    const char* hex = "0123456789abcdef";
    std::string name(kPrefix);
    for (unsigned char byte : nonce) {
        name.push_back(hex[byte >> 4]);
        name.push_back(hex[byte & 15]);
    }
    return name;
}

class SharedTicket {
public:
    explicit SharedTicket(std::string name, bool create)
        : name_(std::move(name)), owner_(create ? getpid() : -1) {
        constexpr auto prefix_size = sizeof(kPrefix) - 1;
        TP_CHECK(name_.size() == prefix_size + 32 &&
                 name_.compare(0, prefix_size, kPrefix) == 0 &&
                 name_.find_first_not_of("0123456789abcdef", prefix_size) == std::string::npos,
                 "Invalid CUDA IPC ticket");
        const int flags = O_RDWR | O_CLOEXEC | (create ? O_CREAT | O_EXCL : 0);
        const int fd = shm_open(name_.c_str(), flags, 0600);
        TP_CHECK(fd >= 0, "Could not open CUDA IPC ticket: ", std::strerror(errno));
        struct stat st{};
        int err = create ? posix_fallocate(fd, 0, sizeof(Ticket)) : 0;
        if (!err && (fstat(fd, &st) || st.st_uid != geteuid() ||
                     st.st_size != sizeof(Ticket) || !S_ISREG(st.st_mode))) {
            err = EINVAL;
        }
        void* data = MAP_FAILED;
        if (!err) {
            data = mmap(nullptr, sizeof(Ticket), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (data == MAP_FAILED) err = errno;
        }
        close(fd);
        if (err) {
            if (create) shm_unlink(name_.c_str());
            TP_THROW(RuntimeError, "Could not map CUDA IPC ticket: ", std::strerror(err));
        }
        ticket_ = create ? new (data) Ticket() : static_cast<Ticket*>(data);
    }

    SharedTicket(const SharedTicket&) = delete;
    SharedTicket& operator=(const SharedTicket&) = delete;

    ~SharedTicket() {
        if (claimed_by_ == getpid()) ticket_->remaining.fetch_sub(1, std::memory_order_release);
        if (owner_ == getpid()) shm_unlink(name_.c_str());
        munmap(ticket_, sizeof(Ticket));
    }

    Ticket* operator->() const { return ticket_; }
    const std::string& name() const { return name_; }

    void claim() {
        int pending = ticket_->unclaimed.load(std::memory_order_acquire);
        TP_CHECK(ticket_->magic == kMagic, "Invalid CUDA IPC ticket version");
        TP_CHECK(ticket_->producer != getpid(),
                 "Cannot open a CUDA IPC tensor in its exporting process");
        while (pending > 0) {
            if (ticket_->unclaimed.compare_exchange_weak(pending, pending - 1)) {
                claimed_by_ = getpid();
                if (pending == 1) shm_unlink(name_.c_str());
                return;
            }
        }
        TP_THROW(RuntimeError, "CUDA IPC ticket has already been consumed");
    }

private:
    std::string name_;
    pid_t owner_;
    pid_t claimed_by_ = -1;
    Ticket* ticket_ = nullptr;
};

struct Export {
    SharedTicket ticket{ticketName(), true};
    DataPtr pin;
    std::optional<CUDAEvent> ready;
};

struct ExportTable {
    std::mutex mutex;
    std::list<std::unique_ptr<Export>> live;

    // Drop the pins outside the lock. A final release may enter the
    // allocator again, including its profiling callbacks.
    size_t collect(const std::string* cancel = nullptr) {
        std::list<std::unique_ptr<Export>> done;
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = live.begin(); it != live.end();) {
            auto& ticket = (*it)->ticket;
            if (cancel && ticket.name() == *cancel) {
                auto pending = ticket->unclaimed.exchange(0);
                ticket->remaining.fetch_sub(pending);
            }
            auto current = it++;
            if (ticket->remaining.load(std::memory_order_acquire) == 0) {
                done.splice(done.end(), live, current);
            }
        }
        return live.size();
    }
};

ExportTable& exports() {
    static ExportTable table;
    return table;
}

// A single allocation can supply many storages at different byte offsets.
// Open the CUDA handle once per destination device while any of them live.
struct SegmentMapping {
    void* base = nullptr;
    int device = -1;
    ~SegmentMapping() {
        if (!base || isInBadFork()) return;
        try {
            CUDAGuard guard(device);
            (void)cudaIpcCloseMemHandle(base);
        } catch (...) {
            // CUDA may already be shutting down.
        }
    }
};

struct Import;

struct ImportTable {
    std::mutex mutex;
    std::unordered_map<std::string, std::weak_ptr<SegmentMapping>> segments;
    std::unordered_multimap<void*, Import*> storages;
};

ImportTable& imports() {
    static auto* table = new ImportTable();
    return *table;
}

struct Import {
    SharedTicket ticket;
    std::shared_ptr<SegmentMapping> segment;
    std::string key;
    void* data = nullptr;
    std::unordered_set<cudaStream_t> streams;

    explicit Import(const std::string& name) : ticket(name, false) {
        ticket.claim();
    }

    void attach(int device) {
        TP_CHECK(ticket->offset <= ticket->segment_bytes &&
                 ticket->storage_bytes <= ticket->segment_bytes - ticket->offset,
                 "CUDA IPC storage exceeds the exported segment");
        auto current = getCurrentCUDAStream(device);
        if (ticket->has_event) {
            auto ready = CUDAEvent::from_ipc_handle(device, std::string(
                reinterpret_cast<const char*>(&ticket->ready), sizeof(ticket->ready)));
            ready.block(current);
        }
        streams.insert(current.stream());
        // The default stream is omitted by the ordinary data-access fast path.
        streams.insert(nullptr);
        key.assign(reinterpret_cast<const char*>(&ticket->memory), sizeof(ticket->memory));
        key.append(reinterpret_cast<const char*>(&device), sizeof(device));
        auto& table = imports();
        std::lock_guard<std::mutex> lock(table.mutex);
        auto it = table.segments.find(key);
        if (it != table.segments.end()) segment = it->second.lock();
        if (!segment) {
            segment = std::make_shared<SegmentMapping>();
            segment->device = device;
            checkCuda(cudaIpcOpenMemHandle(&segment->base, ticket->memory,
                                          cudaIpcMemLazyEnablePeerAccess),
                      "cudaIpcOpenMemHandle");
            table.segments[key] = segment;
        }
        data = static_cast<char*>(segment->base) + ticket->offset;
        table.storages.emplace(data, this);
    }

    ~Import() {
        if (!data || isInBadFork()) return;
        auto& table = imports();
        {
            std::lock_guard<std::mutex> lock(table.mutex);
            auto range = table.storages.equal_range(data);
            for (auto it = range.first; it != range.second; ++it) {
                if (it->second == this) {
                    table.storages.erase(it);
                    break;
                }
            }
        }
        // Never allow reuse by the producer before the consumer's queued
        // writes finish, including work on explicitly recorded side streams.
        try {
            CUDAGuard guard(segment->device);
            for (auto stream : streams) (void)cudaStreamSynchronize(stream);
        } catch (...) {
            // Best effort during runtime shutdown.
        }
        segment.reset();
        std::lock_guard<std::mutex> lock(table.mutex);
        auto it = table.segments.find(key);
        if (it != table.segments.end() && it->second.expired()) table.segments.erase(it);
    }
};

void releaseImport(void* ctx) {
    delete static_cast<Import*>(ctx);
}

} // namespace

void recordIpcStream(void* ptr, const CUDAStream& stream) {
    auto& table = imports();
    std::lock_guard<std::mutex> lock(table.mutex);
    auto range = table.storages.equal_range(ptr);
    for (auto it = range.first; it != range.second; ++it) {
        TP_CHECK(it->second->segment->device == stream.device_index(),
                 "Cannot record a CUDA IPC tensor on another device");
        it->second->streams.insert(stream.stream());
    }
}

std::string shareIpcStorage(const Storage& storage, int consumers) {
    TP_CHECK(storage.defined() && storage.device().is_cuda(), "Expected CUDA storage");
    TP_CHECK(consumers > 0, "CUDA IPC needs at least one consumer");
    TP_CHECK(!isInBadFork(), "Cannot export CUDA storage from a forked subprocess");
    TP_CHECK(!isCapturing(), "Cannot export CUDA storage during graph capture");
    // Materialize copy-on-write storage before exporting so another owner
    // cannot observe mutations written through the IPC handle.
    storage.unsafeGetStorageImpl()->detach_bytes();
    TP_CHECK(storage.unsafeGetStorageImpl()->ptr().get_deleter() != &releaseImport,
             "Attempted to send CUDA tensor received from another process. "
             "Clone the tensor before sending it.");
    if (storage.nbytes() == 0) return {};
    const int device = static_cast<int>(storage.device().index());
    CUDAGuard guard(device);
    auto allocation = pinIpcAllocation(storage);
    auto item = std::make_unique<Export>();
    auto& ticket = item->ticket;
    item->pin = std::move(allocation.pin);
    checkCuda(cudaIpcGetMemHandle(&ticket->memory, allocation.base), "cudaIpcGetMemHandle");
    ticket->offset = allocation.offset;
    ticket->segment_bytes = allocation.size;
    ticket->storage_bytes = storage.nbytes();

    // Queue feeders can serialize on a different thread from the producer.
    // Join the allocation and recorded streams before publishing readiness.
    auto stream = getCurrentCUDAStream(device);
    for (auto raw : allocation.streams) {
        if (raw != stream.stream()) {
            CUDAEvent fence;
            fence.record(CUDAStream::fromExternal(raw, device));
            fence.block(stream);
        }
    }
    auto& table = exports();
    if (table.collect() < kEventLimit) {
        auto& ready = item->ready.emplace(false, true, true);
        ready.record(stream);
        auto bytes = ready.ipc_handle();
        std::memcpy(&ticket->ready, bytes.data(), sizeof(ticket->ready));
        ticket->has_event = true;
    } else {
        stream.synchronize();
    }
    ticket->remaining.store(consumers, std::memory_order_relaxed);
    ticket->unclaimed.store(consumers, std::memory_order_release);
    std::string name = ticket.name();
    std::lock_guard<std::mutex> lock(table.mutex);
    table.live.push_back(std::move(item));
    return name;
}

Storage openIpcStorage(int device, const std::string& token) {
    TP_CHECK(!isInBadFork(), "Cannot import CUDA storage in a forked subprocess");
    TP_CHECK(!isCapturing(), "Cannot import CUDA storage during graph capture");
    TP_CHECK(device >= 0 && device < deviceCount(), "Invalid CUDA IPC device index");
    CUDAGuard guard(device);
    Device target(DeviceType::CUDA, device);
    if (token.empty()) return Storage(DataPtr(nullptr, nullptr, target), 0);
    auto item = std::make_unique<Import>(token);
    item->attach(device);
    auto bytes = item->ticket->storage_bytes;
    auto* data = item->data;
    return Storage(DataPtr(data, item.release(), &releaseImport, target), bytes);
}

void collectIpcExports() {
    if (!isInBadFork()) exports().collect();
}

void cancelIpcExport(const std::string& token) {
    if (!isInBadFork()) exports().collect(&token);
}

} // namespace tensorplay::cuda
#endif
