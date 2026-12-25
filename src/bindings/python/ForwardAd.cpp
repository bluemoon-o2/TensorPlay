#include "python_bindings.h"

#include "ForwardGrad.h"

// Forward-mode AD entry points: level management, the tangent-read switch,
// and direct tangent accessors used by the Python jvp transformation and the
// custom-Function forward hook wiring.

void init_forward_ad(py::module_& m) {
    using tensorplay::Tensor;
    using tensorplay::tpx::FwGradMode;
    using tensorplay::tpx::ForwardADLevel;
    namespace timpl = tensorplay::tpx::impl;

    // Enters a new forward AD level on the current thread and returns its
    // handle.  Levels can nest arbitrarily and run concurrently across threads.
    m.def("_enter_dual_level", []() -> int64_t {
        return static_cast<int64_t>(ForwardADLevel::get_next_idx());
    });

    // Exits the given level on the current thread, erasing every tangent
    // registered with it.  Levels on a thread must exit in LIFO order.
    m.def("_exit_dual_level", [](int64_t level) {
        ForwardADLevel::release_idx(static_cast<uint64_t>(level));
    }, "level"_a);

    // Topmost active dual level entered on the current thread, or -1 if none.
    m.def("_current_dual_level", []() -> int64_t {
        return ForwardADLevel::current_thread_top_level();
    });

    // Innermost currently visible dual level on the current thread, or -1.
    m.def("_visible_dual_level", []() -> int64_t {
        return ForwardADLevel::current_level();
    });

    // Currently visible dual levels on the current thread (outermost first).
    m.def("_active_dual_levels", []() -> std::vector<int64_t> {
        std::vector<uint64_t> lvls = ForwardADLevel::active_levels();
        std::vector<int64_t> out;
        out.reserve(lvls.size());
        for (uint64_t lvl : lvls) out.push_back(static_cast<int64_t>(lvl));
        return out;
    });

    m.def("_hide_top_dual_level", []() {
        ForwardADLevel::hide_top_level();
    });

    m.def("_unhide_top_dual_level", []() {
        ForwardADLevel::unhide_top_level();
    });

    m.def("_get_fwd_grad_enabled", []() -> bool {
        return FwGradMode::is_enabled();
    });

    m.def("_set_fwd_grad_enabled", [](bool enabled) {
        FwGradMode::set_enabled(enabled);
    }, "enabled"_a);

    // Reads the tangent stored on a tensor at the given level; the result is
    // undefined when the tensor carries no tangent there.
    m.def("_fw_grad", [](const Tensor& self, int64_t level) -> Tensor {
        return timpl::fw_grad(self, static_cast<uint64_t>(level));
    }, "self"_a, "level"_a);

    // Attaches a tangent to a tensor at the given level.  Re-attaching is
    // only allowed for in-place ops that set the very same tangent object.
    m.def("_set_fw_grad",
          [](const Tensor& self, const Tensor& new_grad, int64_t level,
             bool is_inplace_op) {
              timpl::set_fw_grad(self, new_grad,
                                 static_cast<uint64_t>(level),
                                 is_inplace_op);
          },
          "self"_a, "new_grad"_a, "level"_a, "is_inplace_op"_a);
}
