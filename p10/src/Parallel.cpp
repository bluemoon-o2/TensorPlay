#include "Parallel.h"
#include "Exception.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MKL
#include <mkl.h>
#endif

#ifdef __APPLE__
#include <pthread.h>
#endif

namespace tensorplay {
namespace parallel {

namespace {

constexpr int NOT_SET = -1;
constexpr int CONSUMED = -2;

// Number of intra-op threads set by the user.
// NOT_SET -> positive value -> CONSUMED (pool created)
std::atomic<int> num_intraop_threads{NOT_SET};

thread_local bool in_parallel_region_ = false;
thread_local int thread_num_ = 0;
// Set on intraop-pool threads only; lets in_parallel_region() answer without
// taking the pool mutex (the old implementation locked + scanned thread ids
// on every parallel_for call from the main thread).
thread_local bool t_is_pool_thread_ = false;

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
inline void cpu_relax() { _mm_pause(); }
#elif defined(__aarch64__)
inline void cpu_relax() { asm volatile("isb" ::: "memory"); }
#else
inline void cpu_relax() { std::this_thread::yield(); }
#endif

// TaskThreadPoolBase::defaultNumThreads() (cpuinfo "cores" vs "processors"):
// SMT siblings share execution ports, so defaulting to logical CPUs
// oversubscribes compute-bound elementwise kernels.
int physical_core_count() {
  int logical = static_cast<int>(std::thread::hardware_concurrency());
#ifdef __linux__
  FILE* f = std::fopen("/proc/cpuinfo", "re");
  if (!f) {
    return logical;
  }
  int siblings = -1;
  int cores = -1;
  char line[256];
  while (std::fgets(line, sizeof(line), f)) {
    int v = -1;
    if (siblings < 0 && std::sscanf(line, "siblings : %d", &v) == 1 && v > 0) {
      siblings = v;
    } else if ((v = -1, std::sscanf(line, "cpu cores : %d", &v) == 1) && v > 0) {
      cores = v;
    }
    if (siblings > 0 && cores > 0) {
      break;
    }
  }
  std::fclose(f);
  if (siblings > 0 && cores > 0 && siblings > cores) {
    return std::max(1, logical * cores / siblings);
  }
#endif
  return logical;
}

// CPU allowance of the enclosing cgroup, in whole CPUs; zero when the process
// runs without a quota.  A container commonly reports the host's processor
// count while a quota bounds how much of it is schedulable, so a team sized
// from the reported count leaves most workers without a core and every
// region's closing barrier waits on them.  Quotas round up: a 1.5-CPU share
// can still keep two runnable threads busy.
int cgroup_cpu_quota() {
#ifdef __linux__
  // Nested cgroups keep the same file names below the controller root; the
  // process's own path comes from /proc/self/cgroup.
  std::string v1_path;
  std::string v2_path;
  if (FILE* f = std::fopen("/proc/self/cgroup", "re")) {
    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
      char* first = std::strchr(line, ':');
      if (!first) continue;
      char* second = std::strchr(first + 1, ':');
      if (!second) continue;
      *second = '\0';
      const std::string controllers(first + 1);
      std::string path(second + 1);
      while (!path.empty() &&
             (path.back() == '\n' || path.back() == '\r')) {
        path.pop_back();
      }
      if (path == "/") path.clear();
      if (controllers == "cpu" || controllers == "cpu,cpuacct" ||
          controllers == "cpuacct,cpu") {
        v1_path = path;
      } else if (controllers.empty()) {
        v2_path = path;  // unified hierarchy
      }
    }
    std::fclose(f);
  }

  auto v2_quota = [](const std::string& dir) -> int {
    FILE* f = std::fopen((dir + "/cpu.max").c_str(), "re");
    if (!f) return 0;
    char quota[64] = {0};
    long long period = 0;
    const int fields = std::fscanf(f, "%63s %lld", quota, &period);
    std::fclose(f);
    if (fields != 2 || period <= 0 || quota[0] < '0' || quota[0] > '9') {
      return 0;  // "max" means unlimited
    }
    const long long q = std::atoll(quota);
    if (q <= 0) return 0;
    return static_cast<int>((q + period - 1) / period);
  };
  auto v1_quota = [](const std::string& dir) -> int {
    FILE* fq = std::fopen((dir + "/cpu.cfs_quota_us").c_str(), "re");
    FILE* fp = std::fopen((dir + "/cpu.cfs_period_us").c_str(), "re");
    long long quota = -1;
    long long period = 0;
    const bool ok = fq && fp && std::fscanf(fq, "%lld", &quota) == 1 &&
                    std::fscanf(fp, "%lld", &period) == 1;
    if (fq) std::fclose(fq);
    if (fp) std::fclose(fp);
    if (!ok || quota <= 0 || period <= 0) return 0;
    return static_cast<int>((quota + period - 1) / period);
  };

  for (const std::string& dir : {std::string("/sys/fs/cgroup") + v2_path,
                                 std::string("/sys/fs/cgroup")}) {
    if (const int n = v2_quota(dir)) return n;
  }
  for (const char* root : {"/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"}) {
    const std::string base(root);
    if (const int n = v1_quota(base + v1_path)) return n;
    if (const int n = v1_quota(base)) return n;
  }
#endif
  return 0;
}

int intraop_default_num_threads() {
  // Computed once: the default path parses /proc/cpuinfo, which costs
  // ~100us+ per call on many-core machines -- fatal for per-op hot paths.
  static const int cached = [] {
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env) {
      int n = std::atoi(env);
      if (n > 0) {
        return n;
      }
    }
    env = std::getenv("MKL_NUM_THREADS");
    if (env) {
      int n = std::atoi(env);
      if (n > 0) {
        return n;
      }
    }
    // On a part with two CPU frequency tiers the default is the capped
    // count, so the OpenMP team, the BLAS thread count, the per-thread
    // scratch sizing and the thread count compiled into generated kernels
    // all agree.  Counts that differ between consecutive regions make the
    // OpenMP runtime resize its team at every region.
    int n = physical_core_count();
    const int cap = internal::hybrid_thread_cap();
    if (cap > 0 && cap < n) {
      n = cap;
    }
    // What the scheduler can actually run, not what the host reports.
    const int quota = cgroup_cpu_quota();
    if (quota > 0 && quota < n) {
      n = quota;
    }
    return n;
  }();
  return cached;
}

bool env_pins_thread_count() {
  const char* env = std::getenv("OMP_NUM_THREADS");
  if (env && std::atoi(env) > 0) {
    return true;
  }
  env = std::getenv("MKL_NUM_THREADS");
  return env && std::atoi(env) > 0;
}

// Team-size cap for OpenMP-backed GEMM kernels (oneDNN) on parts with two
// CPU frequency tiers lives in parallel::internal (see hybrid_thread_cap).

// Persistent lock-free generation-counter pool of worker threads.
// The calling (master) thread participates in task 0 directly, so the pool
// holds nthreads - 1 workers.  Hot workers spin on `batch_epoch_` without
// taking any mutex, allocating std::function closures, or issuing condvar
// wakeups (sub-microsecond dispatch latency on macOS/Linux ARM64 & x86_64).
class IntraopThreadPool {
 public:
  explicit IntraopThreadPool(int num_workers) {
#if defined(__APPLE__)
    // Promote the master (calling) thread alongside workers so SSH / CLI
    // invocations are scheduled on Super/Performance cores instead of E-cores.
    if (static_cast<size_t>(num_workers + 1) < std::thread::hardware_concurrency()) {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
#endif
    threads_.reserve(static_cast<size_t>(num_workers));
    for (int i = 0; i < num_workers; ++i) {
      threads_.emplace_back([this, i] { worker_loop(static_cast<size_t>(i)); });
    }
  }

  IntraopThreadPool(const IntraopThreadPool&) = delete;
  IntraopThreadPool& operator=(const IntraopThreadPool&) = delete;

  ~IntraopThreadPool() {
    {
      std::lock_guard<std::mutex> lk(sleep_mutex_);
      running_.store(false, std::memory_order_seq_cst);
    }
    condition_.notify_all();
    for (auto& t : threads_) {
      t.join();
    }
  }

  size_t size() const { return threads_.size(); }

  // Execute `fn(0)` on the calling thread and `fn(1..num_tasks-1)` across
  // worker threads, waiting until all tasks complete before returning.
  template <typename Fn>
  void run_parallel(size_t num_tasks, Fn&& fn) {
    if (num_tasks <= 1 || threads_.empty()) {
      fn(0);
      return;
    }
    const size_t workers = std::min(num_tasks - 1, threads_.size());
    while (dispatch_lock_.test_and_set(std::memory_order_acquire)) {
      cpu_relax();
    }
    struct UnlockGuard {
      std::atomic_flag& flag;
      ~UnlockGuard() { flag.clear(std::memory_order_release); }
    } dispatch_guard{dispatch_lock_};

    using FnT = std::remove_reference_t<Fn>;
    auto trampoline = +[](void* ctx, size_t task_id) {
      (*static_cast<FnT*>(ctx))(task_id);
    };
    batch_fn_ = trampoline;
    batch_ctx_ = static_cast<void*>(&fn);
    batch_workers_ = workers;
    batch_remaining_.store(workers, std::memory_order_relaxed);
    master_state_.store(kActive, std::memory_order_relaxed);
    master_notified_ = false;

    // seq_cst pairs with worker `sleeping_.fetch_add(1, seq_cst)` so no
    // sleeping worker can ever miss an epoch increment on ARM64.
    batch_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(sleep_mutex_);
      condition_.notify_all();
    }

    // Master participates directly as task 0 (and any overflow tasks if
    // num_tasks > threads_.size() + 1).
    fn(0);
    for (size_t extra = workers + 1; extra < num_tasks; ++extra) {
      fn(extra);
    }

    // Fast lock-free spin wait for sub-300us decode ops before condvar park.
#if defined(__aarch64__)
    const int kMasterSpins =
        (threads_.size() + 1 >= std::thread::hardware_concurrency()) ? 2048 : 65536;
#else
    constexpr int kMasterSpins = 4096;
#endif
    for (int spin = 0;
         spin < kMasterSpins &&
         master_state_.load(std::memory_order_acquire) != kDone;
         ++spin) {
      cpu_relax();
    }
    if (master_state_.load(std::memory_order_acquire) != kDone) {
      std::unique_lock<std::mutex> lk(done_mutex_);
      int expected = kActive;
      if (master_state_.compare_exchange_strong(
              expected,
              kSleeping,
              std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        done_cv_.wait(lk, [this] { return master_notified_; });
      }
    }
  }

 private:
  static constexpr int kActive = 0;
  static constexpr int kSleeping = 1;
  static constexpr int kDone = 2;

  void worker_loop(size_t worker_id) {
    t_is_pool_thread_ = true;
    const bool full_machine =
        (threads_.size() + 1 >= std::thread::hardware_concurrency());
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(
        full_machine ? QOS_CLASS_USER_INITIATED : QOS_CLASS_USER_INTERACTIVE, 0);
#endif
#if defined(__aarch64__)
    const size_t kPauseSpins = full_machine ? 2048 : 65536;
#else
    (void)full_machine;
    constexpr size_t kPauseSpins = 2048;  // ~10-20us of _mm_pause polling
#endif
    constexpr size_t kYieldSpins = 64;
    uint64_t my_epoch = 0;

    while (true) {
      uint64_t cur = batch_epoch_.load(std::memory_order_acquire);
      if (cur == my_epoch) {
        size_t spins = 0;
        while (spins < kPauseSpins) {
          cur = batch_epoch_.load(std::memory_order_acquire);
          if (cur != my_epoch || !running_.load(std::memory_order_acquire)) break;
          cpu_relax();
          ++spins;
        }
        while (cur == my_epoch && spins < kPauseSpins + kYieldSpins) {
          if (!running_.load(std::memory_order_acquire)) break;
          std::this_thread::yield();
          cur = batch_epoch_.load(std::memory_order_acquire);
          ++spins;
        }
        if (cur == my_epoch) {
          sleeping_.fetch_add(1, std::memory_order_seq_cst);
          std::unique_lock<std::mutex> lk(sleep_mutex_);
          condition_.wait(lk, [this, my_epoch] {
            return !running_.load(std::memory_order_acquire) ||
                   batch_epoch_.load(std::memory_order_acquire) != my_epoch;
          });
          lk.unlock();
          sleeping_.fetch_sub(1, std::memory_order_seq_cst);
          cur = batch_epoch_.load(std::memory_order_acquire);
          if (cur == my_epoch && !running_.load(std::memory_order_acquire)) {
            return;
          }
        }
      }
      if (cur == my_epoch) {
        if (!running_.load(std::memory_order_acquire)) return;
        continue;
      }
      my_epoch = cur;
      if (worker_id < batch_workers_) {
        batch_fn_(batch_ctx_, worker_id + 1);
        if (batch_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          if (master_state_.exchange(kDone, std::memory_order_acq_rel) == kSleeping) {
            std::lock_guard<std::mutex> lk(done_mutex_);
            master_notified_ = true;
            done_cv_.notify_one();
          }
        }
      }
    }
  }

  std::vector<std::thread> threads_;
  std::atomic_flag dispatch_lock_ = ATOMIC_FLAG_INIT;
  std::mutex sleep_mutex_;
  std::condition_variable condition_;
  std::mutex done_mutex_;
  std::condition_variable done_cv_;
  bool master_notified_{false};

  void (*batch_fn_)(void*, size_t){nullptr};
  void* batch_ctx_{nullptr};
  size_t batch_workers_{0};

  alignas(64) std::atomic<uint64_t> batch_epoch_{0};
  alignas(64) std::atomic<size_t> batch_remaining_{0};
  alignas(64) std::atomic<int> master_state_{kDone};
  alignas(64) std::atomic<int> sleeping_{0};
  std::atomic<bool> running_{true};
};

int _num_pool_threads(int nthreads) {
  if (nthreads == NOT_SET) {
    nthreads = intraop_default_num_threads();
  } else {
    nthreads = std::max(nthreads, 1);
  }
  // minus one because the calling (master) thread participates in the work
  return nthreads - 1;
}

IntraopThreadPool& get_intraop_pool() {
  static IntraopThreadPool pool(_num_pool_threads(num_intraop_threads.exchange(CONSUMED)));
  return pool;
}

// RAII guard for in_parallel_region() / get_thread_num() inside tasks.
struct ParallelRegionGuard {
  ParallelRegionGuard(int task_id) {
    internal::set_thread_num(task_id);
    in_parallel_region_ = true;
  }
  ParallelRegionGuard(const ParallelRegionGuard&) = delete;
  ParallelRegionGuard& operator=(const ParallelRegionGuard&) = delete;
  ~ParallelRegionGuard() {
    in_parallel_region_ = false;
    internal::set_thread_num(0);
  }
};

std::atomic<bool> g_prefer_native_pool{false};

// TP_PARALLEL_BACKEND=native (or an active multi-rank CPU process group)
// routes parallel_for to the in-house pool even in OpenMP builds, avoiding
// libgomp's post-barrier busy-spin starving peer ranks or serial follow-on ops.
bool native_pool_forced() {
  static const bool env_forced = [] {
      const char* e = std::getenv("TP_PARALLEL_BACKEND");
      return e && std::strcmp(e, "native") == 0;
  }();
  return env_forced || g_prefer_native_pool.load(std::memory_order_relaxed);
}

} // namespace

void set_prefer_native_pool(bool enable) {
  g_prefer_native_pool.store(enable, std::memory_order_relaxed);
}

void init_num_threads() {
  int nthreads = num_intraop_threads.load();
  const bool user_pinned = nthreads > 0;
  if (nthreads <= 0) {
    nthreads = intraop_default_num_threads();
  }

#ifdef _OPENMP
  // oneDNN is invoked outside TensorPlay's native elementwise pool.  Keep its
  // ParallelOpenMP.cpp; forcing one thread here serializes every convolution.
  // The OpenMP team size also decides how oneDNN blocks its GEMM kernels at
  // primitive creation, so it must stay stable for the life of the process:
  // a cap re-applied after a primitive was built for a different team size
  // leaves part of the team idle, and the reverse floods the slow tier.
  int omp_threads = nthreads;
  if (!user_pinned && !env_pins_thread_count()) {
    const int cap = internal::hybrid_thread_cap();
    if (cap > 0 && cap < omp_threads) {
      omp_threads = cap;
    }
  }
  omp_set_num_threads(omp_threads);
#endif

#ifdef USE_MKL
  mkl_set_num_threads_local(nthreads);
  mkl_set_dynamic(false);
#endif
}

void set_num_threads(int nthreads) {
  TP_CHECK_VALUE(nthreads > 0, "Expected positive number of threads");
  int expected = NOT_SET;
  if (!num_intraop_threads.compare_exchange_strong(expected, nthreads)) {
    // num_intraop_threads either stores a positive integer or CONSUMED,
    // check that the requested size matches the current one
    int stored_nthreads = num_intraop_threads.load();
    if (stored_nthreads <= 0) {
      // plus one because of the master thread
      stored_nthreads = static_cast<int>(get_intraop_pool().size() + 1);
    }
    if (stored_nthreads != nthreads) {
      TP_WARN(
          "Cannot set number of intraop threads "
          "after parallel work has started or after set_num_threads call "
          "when using native parallel backend");
      return;
    }
  }

  // TensorPlay's own native parallel regions.
#ifdef _OPENMP
  omp_set_num_threads(nthreads);
#endif
#ifdef USE_MKL
  mkl_set_num_threads_local(nthreads);
  mkl_set_dynamic(false);
#endif
}

int get_num_threads() {
  internal::lazy_init_num_threads();
  int nthreads = num_intraop_threads.load();
  if (nthreads > 0) {
    return nthreads;
  }
  if (nthreads == NOT_SET) {
    return intraop_default_num_threads();
  }
  return static_cast<int>(get_intraop_pool().size() + 1);
}

// This parallel layer runs one shared worker pool that serves both intra-op
// (chunked kernel work) and inter-op (independent higher-level tasks)
// parallelism. There is no separately sized inter-op pool, so the inter-op
// entry points report the shared pool's size, and a resize request is only
// honored when it asks for the size the pool already has. A pool cannot be
// resized once parallel work has started, so any other request is an error.
void set_num_interop_threads(int nthreads) {
  TP_CHECK_VALUE(nthreads > 0, "Expected positive number of threads");
  int current = get_num_threads();
  if (nthreads == current) {
    return;
  }
  TP_THROW(
      RuntimeError,
      "cannot set number of interop threads to ",
      nthreads,
      ": the parallel layer uses a single shared thread pool whose size (",
      current,
      ") is configured via set_num_threads before parallel work has started");
}

int get_num_interop_threads() {
  return get_num_threads();
}

int get_thread_num() {
  return thread_num_;
}

bool in_parallel_region() {
  if (in_parallel_region_) {
    return true;
  }
  // t_is_pool_thread_ is a thread_local set at worker startup: no locks, no
  // thread-id scan on the hot parallel_for path.
  return num_intraop_threads.load() == CONSUMED && t_is_pool_thread_;
}

std::string get_parallel_info() {
  std::ostringstream ss;
  ss << "TensorPlay/Parallel:\n";
  ss << "\tget_num_threads() : " << get_num_threads() << '\n';
  ss << "\tget_thread_num() : " << get_thread_num() << '\n';
  ss << "\tin_parallel_region() : " << (in_parallel_region() ? "true" : "false") << '\n';
  ss << "\tGRAIN_SIZE : " << GRAIN_SIZE << '\n';
  ss << "\tstd::thread::hardware_concurrency() : "
     << std::thread::hardware_concurrency() << '\n';
  ss << "\tparallel backend : intraop thread pool\n";
  return ss.str();
}

namespace internal {

#ifdef __linux__
namespace {

// Number of CPUs named by a sysfs cpu list such as "0-7" or "0-3,8-11";
// zero when the file is missing or malformed.
int count_cpu_list(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "re");
  if (!f) return 0;
  char buf[512];
  const bool ok = std::fgets(buf, sizeof(buf), f) != nullptr;
  std::fclose(f);
  if (!ok) return 0;
  int total = 0;
  const char* p = buf;
  while (*p != '\0' && *p != '\n') {
    char* next = nullptr;
    const long lo = std::strtol(p, &next, 10);
    if (next == p || lo < 0) return 0;
    long hi = lo;
    p = next;
    if (*p == '-') {
      ++p;
      hi = std::strtol(p, &next, 10);
      if (next == p || hi < lo) return 0;
      p = next;
    }
    total += static_cast<int>(hi - lo + 1);
    if (*p == ',') ++p;
  }
  return total;
}

// Performance-core count of a part that exposes its two core kinds as
// separate PMU devices; zero when the part is not of that kind.
int performance_core_count() {
  const int p_logical = count_cpu_list("/sys/devices/cpu_core/cpus");
  if (p_logical <= 0 || count_cpu_list("/sys/devices/cpu_atom/cpus") <= 0) {
    return 0;
  }
  // The performance cores are listed first; their sibling list gives the
  // hardware threads per core.
  const int smt = std::max(
      1, count_cpu_list(
             "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list"));
  return std::max(1, p_logical / smt);
}

} // namespace
#endif

// Team-size cap for statically partitioned kernels on parts with two kinds
// of cores.  A team spanning every logical CPU puts equal chunks on the slow
// kind, and the slowest core paces the whole team through each region's
// closing barrier; the straggler effect then dominates the compute itself.
// The hybrid parts measured while writing this rule behaved the other way:
// the efficiency cores still added throughput on compute- and bandwidth-fold
// kernels alike, so both detection branches currently answer with the full
// logical count and leave the team uncapped.  The detection stays so a part
// that does straggle can be capped again without touching the call sites.
// Explicit thread counts (environment or set_num_threads) are never
// second-guessed.
int hybrid_thread_cap() {
  static const int cached = []() -> int {
#ifdef __linux__
    {
      const int p_cores = performance_core_count();
      const int logical = static_cast<int>(std::thread::hardware_concurrency());
      if (p_cores > 0 && p_cores < logical && p_cores * 5 >= logical * 2) {
        // The full logical team won on every kernel family measured here,
        // from single-region folds to the multi-region softmax family: the
        // efficiency cores absorb more work than their straggler tail costs,
        // and the fold grain keeps any one region's barrier short.
        return logical;
      }
    }
    std::vector<int> max_freqs;
    for (int cpu = 0; cpu < 512; ++cpu) {
      std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                         "/cpufreq/cpuinfo_max_freq";
      std::FILE* f = std::fopen(path.c_str(), "re");
      if (!f) break;
      int khz = 0;
      if (std::fscanf(f, "%d", &khz) == 1 && khz > 0) {
        max_freqs.push_back(khz);
      }
      std::fclose(f);
    }
    if (max_freqs.size() > 1) {
      const int top = *std::max_element(max_freqs.begin(), max_freqs.end());
      const int bottom = *std::min_element(max_freqs.begin(), max_freqs.end());
      if (top > bottom) {  // two tiers -> hybrid
        int fast = 0;
        for (int f : max_freqs) fast += (f == top);
        const int logical = static_cast<int>(max_freqs.size());
        // Same shape as the core-type branch: the full team measured best.
        return logical;
      }
    }
#endif
    return 0;
  }();
  return cached;
}

bool user_pins_thread_count() {
  // A positive store means set_num_threads ran; CONSUMED/NOT_SET leave the
  // decision to the environment probe.
  if (num_intraop_threads.load() > 0) {
    return true;
  }
  return env_pins_thread_count();
}

void set_thread_num(int id) {
  thread_num_ = id;
}

void invoke_parallel_impl(
    int64_t begin,
    int64_t end,
    int64_t grain_size,
    const std::function<void(int64_t, int64_t)>& f) {
  const int64_t numiter = end - begin;
  const int64_t num_threads = get_num_threads();

#ifdef _OPENMP
  // Kernels run inside an OpenMP region so libgomp keeps the team warm
  // between dispatches.  The native pool below stays as the fallback for
  // non-OpenMP builds.
  if (!native_pool_forced() && omp_get_max_threads() > 1 && !omp_in_parallel()) {
    std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
    std::exception_ptr eptr;
    // The region always opens with the full team and the chunking is decided
    // inside it.  A num_threads clause that differs from one region to the
    // next makes libgomp retire the surplus workers and spawn them again at
    // every change, so a short loop followed by a long one pays thread
    // creation, and the fresh threads start on whichever CPU happens to be
    // idle.  A loop with fewer chunks than threads leaves the surplus
    // threads without a chunk instead.
    #pragma omp parallel
    {
      // Never more chunks than the configured intra-op count: kernels size
      // their per-thread scratch from get_num_threads() and index it with
      // get_thread_num().
      int64_t team = std::min<int64_t>(omp_get_num_threads(), num_threads);
      if (grain_size > 0) {
        team = std::min(team, (numiter + grain_size - 1) / grain_size);
      }
      team = std::max<int64_t>(team, 1);
      const int64_t tid = omp_get_thread_num();
      const int64_t chunk = (numiter + team - 1) / team;
      const int64_t local_begin = begin + tid * chunk;
      if (tid < team && local_begin < end) {
        try {
          ParallelRegionGuard guard(static_cast<int>(tid));
          f(local_begin, std::min(end, local_begin + chunk));
        } catch (...) {
          if (!err_flag.test_and_set()) {
            eptr = std::current_exception();
          }
        }
      }
    }
    if (eptr) {
      std::rethrow_exception(eptr);
    }
    return;
  }
#endif

  // Chunk size is at least grain_size, matching the semantics of
  // parallel_for: work below grain_size never reaches this point.
  int64_t chunk_size = std::max(grain_size, (numiter + num_threads - 1) / num_threads);
  const size_t num_tasks = static_cast<size_t>((numiter + chunk_size - 1) / chunk_size);

  std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
  std::exception_ptr eptr;

  auto run_task = [&](size_t task_id) {
    int64_t local_begin = begin + static_cast<int64_t>(task_id) * chunk_size;
    if (local_begin < end) {
      int64_t local_end = std::min(end, chunk_size + local_begin);
      try {
        ParallelRegionGuard guard(static_cast<int>(task_id));
        f(local_begin, local_end);
      } catch (...) {
        if (!err_flag.test_and_set()) {
          eptr = std::current_exception();
        }
      }
    }
  };

  get_intraop_pool().run_parallel(num_tasks, run_task);
  if (eptr) {
    std::rethrow_exception(eptr);
  }
}

void invoke_parallel_balanced_impl(
    int64_t begin,
    int64_t end,
    int64_t grain_size,
    const std::function<void(int64_t, int64_t)>& f) {
  const int64_t numiter = end - begin;
  const int64_t num_threads = get_num_threads();

#ifdef _OPENMP
  if (!native_pool_forced() && omp_get_max_threads() > 1 && !omp_in_parallel()) {
    // The walk is cut into sixteen ranges per thread.  The draw is what
    // spreads the work, so a thread on a core that answers the walk quickly
    // takes more ranges than a thread on a core that answers it slowly, and
    // what the last round cannot hand out stays under a sixteenth of the
    // walk.  A range is a whole number of sixty-four elements, a multiple of
    // every step a walk takes, so a range never splits a step that a
    // neighbouring range began.
    const int64_t draws = num_threads * 16;
    const int64_t min_chunk = (numiter < num_threads * 64)
        ? std::max<int64_t>(1, grain_size)
        : int64_t(64);
    const int64_t raw_chunk = (numiter + draws - 1) / draws;
    const int64_t chunk = (min_chunk >= 64)
        ? std::max<int64_t>(64, (raw_chunk + 63) & ~int64_t(63))
        : std::max<int64_t>(min_chunk, raw_chunk);
    std::atomic<int64_t> drawn{0};
    std::atomic<bool> failed{false};
    std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
    std::exception_ptr eptr;
    #pragma omp parallel
    {
      const int64_t team =
          std::min<int64_t>(omp_get_num_threads(), num_threads);
      const int64_t tid = omp_get_thread_num();
      if (tid < team) {
        ParallelRegionGuard guard(static_cast<int>(tid));
        for (;;) {
          if (failed.load(std::memory_order_relaxed)) {
            break;
          }
          const int64_t index = drawn.fetch_add(1, std::memory_order_relaxed);
          const int64_t local_begin = begin + index * chunk;
          if (local_begin >= end) {
            break;
          }
          const int64_t local_end = std::min(end, local_begin + chunk);
          try {
            f(local_begin, local_end);
          } catch (...) {
            if (!err_flag.test_and_set()) {
              eptr = std::current_exception();
            }
            failed.store(true, std::memory_order_relaxed);
            break;
          }
        }
      }
    }
    if (eptr) {
      std::rethrow_exception(eptr);
    }
    return;
  }
#endif

  // Dynamic atomic work-stealing over the lock-free IntraopThreadPool so
  // heterogeneous Apple Silicon (Super/Performance/Efficiency) & hybrid cores
  // stay balanced even when OpenMP is inactive.
  if (in_parallel_region_ || num_threads <= 1 || numiter <= grain_size) {
    ParallelRegionGuard guard(0);
    f(begin, end);
    return;
  }
  const int64_t draws = num_threads * 16;
  const int64_t raw_chunk = (numiter + draws - 1) / draws;
  const int64_t chunk = (grain_size > 0 && grain_size < 64)
      ? std::max<int64_t>(grain_size, raw_chunk)
      : ((numiter < num_threads * 64)
             ? std::max<int64_t>(std::max<int64_t>(1, grain_size), raw_chunk)
             : std::max<int64_t>(64, (raw_chunk + 63) & ~int64_t(63)));
  const size_t team = static_cast<size_t>(
      std::min<int64_t>(num_threads, (numiter + chunk - 1) / chunk));

  std::atomic<int64_t> drawn{0};
  std::atomic<bool> failed{false};
  std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
  std::exception_ptr eptr;

  get_intraop_pool().run_parallel(team, [&](size_t tid) {
    ParallelRegionGuard guard(static_cast<int>(tid));
    for (;;) {
      if (failed.load(std::memory_order_relaxed)) break;
      const int64_t index = drawn.fetch_add(1, std::memory_order_relaxed);
      const int64_t local_begin = begin + index * chunk;
      if (local_begin >= end) break;
      const int64_t local_end = std::min(end, local_begin + chunk);
      try {
        f(local_begin, local_end);
      } catch (...) {
        if (!err_flag.test_and_set()) {
          eptr = std::current_exception();
        }
        failed.store(true, std::memory_order_relaxed);
        break;
      }
    }
  });
  if (eptr) {
    std::rethrow_exception(eptr);
  }
}

} // namespace internal
} // namespace parallel
} // namespace tensorplay

void tp_parallel_for_c(
    long long begin,
    long long end,
    long long grain,
    tp_parallel_body_c body,
    void* ctx) {
  tensorplay::parallel::parallel_for(
      static_cast<int64_t>(begin),
      static_cast<int64_t>(end),
      static_cast<int64_t>(grain),
      [body, ctx](int64_t b, int64_t e) { body(ctx, b, e); });
}

extern "C" P10_API void tp_parallel_set_prefer_native(int enable) {
  tensorplay::parallel::set_prefer_native_pool(enable != 0);
}
