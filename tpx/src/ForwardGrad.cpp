#include "ForwardGrad.h"

#include "Exception.h"
#include <atomic>

namespace tensorplay {
namespace tpx {

// Level objects live in a process-wide table keyed by unique integer handles
// so tangents remain addressable across threads, while each thread maintains
// its own LIFO stack of entered levels for concurrent and nested forward AD.
namespace {
std::mutex all_forward_levels_mutex_;
std::unordered_map<uint64_t, std::shared_ptr<ForwardADLevel>> all_forward_levels_;
uint64_t next_forward_level_id_{0};
// Fast path for checking whether any forward AD level exists across the
// process without touching mutexes or thread-local state.
std::atomic<uint64_t> active_forward_levels_{0};

struct ThreadForwardLevelState {
  std::vector<uint64_t> stack;
  size_t hidden_top = 0;
};

ThreadForwardLevelState& tls_forward_levels() {
  static thread_local ThreadForwardLevelState state;
  return state;
}

const static Tensor singleton_undefined_tensor;
} // namespace

uint64_t ForwardADLevel::get_next_idx() {
  uint64_t next_idx = 0;
  {
    std::lock_guard<std::mutex> lock(all_forward_levels_mutex_);
    if (all_forward_levels_.empty()) {
      next_forward_level_id_ = 0;
    }
    next_idx = next_forward_level_id_++;
    all_forward_levels_.emplace(next_idx, std::make_shared<ForwardADLevel>(next_idx));
    active_forward_levels_.fetch_add(1, std::memory_order_release);
  }
  tls_forward_levels().stack.push_back(next_idx);
  return next_idx;
}

void ForwardADLevel::release_idx(uint64_t idx) {
  auto& tls = tls_forward_levels();
  TP_CHECK(!tls.stack.empty(),
           "Trying to exit a forward AD level but no level is active");
  TP_CHECK(tls.stack.back() == idx,
           "Exiting a forward AD level that is not the last one that was "
           "created is not supported. Levels must be released in the reverse "
           "order they were created.");
  tls.stack.pop_back();
  if (tls.hidden_top > tls.stack.size()) {
    tls.hidden_top = tls.stack.size();
  }

  std::shared_ptr<ForwardADLevel> lvl;
  {
    std::lock_guard<std::mutex> lock(all_forward_levels_mutex_);
    auto it = all_forward_levels_.find(idx);
    TP_CHECK(it != all_forward_levels_.end(),
             "Trying to exit a forward AD level that is not active");
    // Keep the level alive until we have released the lock; its destructor
    // erases every tangent registered with it.
    lvl = std::move(it->second);
    all_forward_levels_.erase(it);
    active_forward_levels_.fetch_sub(1, std::memory_order_release);
    if (all_forward_levels_.empty()) {
      next_forward_level_id_ = 0;
    }
  }
}

bool ForwardADLevel::has_any_level() {
  if (active_forward_levels_.load(std::memory_order_acquire) == 0) {
    return false;
  }
  const auto& tls = tls_forward_levels();
  return tls.stack.size() > tls.hidden_top;
}

int64_t ForwardADLevel::current_level() {
  if (active_forward_levels_.load(std::memory_order_acquire) == 0) {
    return -1;
  }
  const auto& tls = tls_forward_levels();
  if (tls.stack.size() <= tls.hidden_top) {
    return -1;
  }
  const size_t visible = tls.stack.size() - tls.hidden_top;
  return static_cast<int64_t>(tls.stack[visible - 1]);
}

int64_t ForwardADLevel::current_thread_top_level() {
  if (active_forward_levels_.load(std::memory_order_acquire) == 0) {
    return -1;
  }
  const auto& tls = tls_forward_levels();
  if (tls.stack.empty()) {
    return -1;
  }
  return static_cast<int64_t>(tls.stack.back());
}

size_t ForwardADLevel::visible_level_count() {
  if (active_forward_levels_.load(std::memory_order_acquire) == 0) {
    return 0;
  }
  const auto& tls = tls_forward_levels();
  return tls.stack.size() > tls.hidden_top
      ? (tls.stack.size() - tls.hidden_top)
      : 0;
}

std::vector<uint64_t> ForwardADLevel::active_levels() {
  if (active_forward_levels_.load(std::memory_order_acquire) == 0) {
    return {};
  }
  const auto& tls = tls_forward_levels();
  if (tls.stack.size() <= tls.hidden_top) {
    return {};
  }
  const size_t visible = tls.stack.size() - tls.hidden_top;
  return std::vector<uint64_t>(tls.stack.begin(), tls.stack.begin() + visible);
}

void ForwardADLevel::hide_top_level() {
  auto& tls = tls_forward_levels();
  TP_CHECK(tls.hidden_top < tls.stack.size(),
           "Cannot hide a forward AD level when no level is visible");
  ++tls.hidden_top;
}

void ForwardADLevel::unhide_top_level() {
  auto& tls = tls_forward_levels();
  TP_CHECK(tls.hidden_top > 0,
           "Cannot restore a forward AD level when none is hidden");
  --tls.hidden_top;
}

ForwardADLevel::ThreadState ForwardADLevel::get_thread_state() {
  ThreadState out;
  out.fw_grad_enabled = FwGradMode::is_enabled();
  if (active_forward_levels_.load(std::memory_order_acquire) != 0) {
    const auto& tls = tls_forward_levels();
    out.stack = tls.stack;
    out.hidden_top = tls.hidden_top;
  }
  return out;
}

void ForwardADLevel::set_thread_state(ThreadState state) {
  auto& tls = tls_forward_levels();
  tls.stack = std::move(state.stack);
  tls.hidden_top = state.hidden_top;
  FwGradMode::set_enabled(state.fw_grad_enabled);
}

ForwardADLevel::ThreadStateGuard::ThreadStateGuard(ThreadState state)
    : saved_(ForwardADLevel::get_thread_state()) {
  ForwardADLevel::set_thread_state(std::move(state));
}

ForwardADLevel::ThreadStateGuard::~ThreadStateGuard() {
  ForwardADLevel::set_thread_state(std::move(saved_));
}

std::shared_ptr<ForwardADLevel> ForwardADLevel::get_by_idx(uint64_t idx) {
  std::lock_guard<std::mutex> lock(all_forward_levels_mutex_);
  auto it = all_forward_levels_.find(idx);
  TP_CHECK(it != all_forward_levels_.end(),
           "Trying to access a forward AD level with an invalid index. "
           "This index was either not created or is already deleted.");
  return it->second;
}

std::shared_ptr<ForwardADLevel> ForwardADLevel::try_get_by_idx(uint64_t idx) {
  std::lock_guard<std::mutex> lock(all_forward_levels_mutex_);
  auto it = all_forward_levels_.find(idx);
  if (it != all_forward_levels_.end()) {
    return it->second;
  }
  return nullptr;
}

ForwardADLevel::~ForwardADLevel() {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = grads_.begin();
  while (it != grads_.end()) {
    // This locks the ForwardGrad's own mutex; it is the only call chain that
    // reaches into another class's method while holding this one's lock, and
    // the ForwardGrad may already be half-destroyed (its owning AutogradMeta
    // is being torn down), so reset() must not re-enter the level.
    (*it)->reset(idx_, /* update_level */ false);
    it = grads_.erase(it);
  }
}

void ForwardADLevel::erase(const std::shared_ptr<ForwardGrad>& grad) {
  std::lock_guard<std::mutex> lock(mutex_);
  grads_.erase(grad);
}

void ForwardADLevel::insert(std::shared_ptr<ForwardGrad> grad) {
  std::lock_guard<std::mutex> lock(mutex_);
  grads_.insert(std::move(grad));
}

void ForwardGrad::clear() {
  std::vector<uint64_t> levels_idx;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    levels_idx.reserve(content_.size());
    for (const auto& c : content_) {
      levels_idx.push_back(c.first);
    }
  }
  // Owning reference keeps each level alive until we unregister (another
  // thread may be releasing it concurrently).
  for (const uint64_t l_idx : levels_idx) {
    auto level = ForwardADLevel::try_get_by_idx(l_idx);
    if (level) {
      level->erase(shared_from_this());
    }
  }
}

void ForwardGrad::set_value(Tensor value, uint64_t level) {
  // Owning reference ensures the level is not destroyed mid-update.
  auto forward_level = ForwardADLevel::get_by_idx(level);
  forward_level->insert(shared_from_this());

  std::lock_guard<std::mutex> lock(mutex_);
  content_.try_emplace(level, std::move(value));
}

void ForwardGrad::reset(uint64_t level, bool update_level) {
  if (update_level) {
    ForwardADLevel::get_by_idx(level)->erase(shared_from_this());
  }
  std::unique_lock<std::mutex> lock(mutex_);
  const auto it = content_.find(level);
  TP_CHECK(it != content_.end(), "Resetting a non-existent level.");
  // Keep the Tensor alive until the lock is released: this can be called
  // from a level destructor while another thread still holds a reference.
  auto t = std::move(it->second);
  content_.erase(it);
  lock.unlock();
}

const Tensor& ForwardGrad::value(uint64_t level) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto& it = content_.find(level);
  return it == content_.end() ? singleton_undefined_tensor : it->second;
}

bool ForwardGrad::contains(uint64_t level) {
  std::lock_guard<std::mutex> lock(mutex_);
  return content_.count(level) > 0;
}

bool ForwardGrad::empty() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return content_.empty();
}

std::vector<uint64_t> ForwardGrad::levels() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<uint64_t> out;
  out.reserve(content_.size());
  for (const auto& entry : content_) {
    out.push_back(entry.first);
  }
  return out;
}

namespace {
// One thread-local slot shared by both accessors (a single translation unit,
// so no dll-interface concern).
bool& fw_grad_mode_slot() {
  static thread_local bool enabled = true;
  return enabled;
}
} // namespace

bool FwGradMode::is_enabled() {
  return fw_grad_mode_slot();
}

void FwGradMode::set_enabled(bool enabled) {
  fw_grad_mode_slot() = enabled;
}

const Tensor& ForwardGrad::undef_grad() {
  return singleton_undefined_tensor;
}

} // namespace tpx
} // namespace tensorplay