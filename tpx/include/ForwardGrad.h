#pragma once

#include "Tensor.h"
#include "Macros.h"
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tensorplay {
namespace tpx {

// Forward-mode AD gradients are stored per level so that independent forward
// passes can run concurrently and be scoped by a simple integer handle (the
// level's index).  A ForwardGrad object holds the tangent(s) of one tensor,
// one slot per level; it registers itself with the level so the level's
// destructor can erase every tangent belonging to it.
//
// The maximum expected nesting depth is small (second-order gradients are
// the common ceiling); the sizes below are just a hint for the reserved
// capacity in the tangents map's small-size optimization.
#define TP_EXPECTED_MAX_LEVEL 2

struct ForwardGrad;

class TENSORPLAY_API ForwardADLevel {
public:
    struct ThreadState {
        std::vector<uint64_t> stack;
        size_t hidden_top = 0;
        bool fw_grad_enabled = true;
    };

    class TENSORPLAY_API ThreadStateGuard {
    public:
        explicit ThreadStateGuard(ThreadState state);
        ~ThreadStateGuard();
        ThreadStateGuard(const ThreadStateGuard&) = delete;
        ThreadStateGuard& operator=(const ThreadStateGuard&) = delete;

    private:
        ThreadState saved_;
    };

    ForwardADLevel(uint64_t idx) : idx_(idx) {}
    ~ForwardADLevel();

    static uint64_t get_next_idx();
    static void release_idx(uint64_t idx);
    static std::shared_ptr<ForwardADLevel> get_by_idx(uint64_t idx);
    // Returns nullptr when the level has already been released.
    static std::shared_ptr<ForwardADLevel> try_get_by_idx(uint64_t idx);
    // True when the current thread has at least one visible active level.
    static bool has_any_level();
    // Innermost visible active level on the current thread, or -1 if none.
    static int64_t current_level();
    // Topmost entered level on the current thread regardless of temporary
    // hiding, or -1 when this thread has no active levels.
    static int64_t current_thread_top_level();
    // Number of visible active levels on the current thread.
    static size_t visible_level_count();
    // Visible active levels on the current thread, ordered outermost to innermost.
    static std::vector<uint64_t> active_levels();
    // Temporarily hides/restores the innermost visible level on the current
    // thread so nested forward passes can peel from innermost to outermost.
    static void hide_top_level();
    static void unhide_top_level();
    // Snapshots / restores the calling thread's active level stack and
    // FwGradMode flag so worker threads executing backward tasks observe the
    // exact same forward-AD context as the initiating thread.
    static ThreadState get_thread_state();
    static void set_thread_state(ThreadState state);

    void erase(const std::shared_ptr<ForwardGrad>& grad);
    void insert(std::shared_ptr<ForwardGrad> grad);

private:
    std::unordered_set<std::shared_ptr<ForwardGrad>> grads_;
    std::mutex mutex_;
    uint64_t idx_;
};

class TENSORPLAY_API ForwardGrad : public std::enable_shared_from_this<ForwardGrad> {
public:
    ForwardGrad() = default;

    // Unregisters this object from every level it is still registered with.
    // Must be called from the owning object's destructor (AutogradMeta):
    // at that point no other thread may touch this object, and the level
    // destructors may call reset() concurrently.
    void clear();

    void set_value(Tensor value, uint64_t level);
    // ``update_level`` is false only when a level's destructor is erasing us.
    void reset(uint64_t level, bool update_level = true);

    const Tensor& value(uint64_t level) const;
    bool contains(uint64_t level);
    bool empty() const;
    std::vector<uint64_t> levels() const;

    static const Tensor& undef_grad();

private:
    std::unordered_map<uint64_t, Tensor> content_;
    mutable std::mutex mutex_;
};

// Thread-local switch gating forward-gradient reads.  Transformations that
// run a function under forward AD enable it only for the duration of the
// traced call so unrelated code never observes tangents.
class TENSORPLAY_API FwGradMode {
public:
    static bool is_enabled();
    static void set_enabled(bool enabled);

private:
    FwGradMode() = delete;
};

} // namespace tpx
} // namespace tensorplay
