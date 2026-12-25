#include "SavedVariable.h"

#include "Autograd.h"
#include "Exception.h"
#include "GradMode.h"

#include <utility>
#include <vector>

namespace tensorplay {
namespace tpx {

namespace {
thread_local std::vector<std::shared_ptr<SavedVariableHooks>> g_hooks;

class ScopedNoGrad {
public:
    ScopedNoGrad() : prev_(GradMode::is_enabled()) {
        if (prev_) GradMode::set_enabled(false);
    }
    ~ScopedNoGrad() {
        if (prev_) GradMode::set_enabled(true);
    }
    ScopedNoGrad(const ScopedNoGrad&) = delete;
    ScopedNoGrad& operator=(const ScopedNoGrad&) = delete;

private:
    bool prev_;
};
}

std::shared_ptr<SavedVariableHooks> current_saved_variable_hooks() {
    if (g_hooks.empty()) return nullptr;
    return g_hooks.back();
}

void push_saved_variable_hooks(std::shared_ptr<SavedVariableHooks> hooks) {
    g_hooks.push_back(std::move(hooks));
}

void pop_saved_variable_hooks() {
    if (g_hooks.empty()) {
        TP_THROW(RuntimeError, "saved variable hook stack is empty");
    }
    g_hooks.pop_back();
}

const char* backward_twice_message() {
    return "Trying to backward through the graph a second time (or directly "
           "access saved tensors after they have already been freed). Saved "
           "intermediate values of the graph are freed when you call "
           ".backward() or autograd.grad(). Specify retain_graph=True if you "
           "need to backward through the graph a second time or if you need "
           "to access saved tensors after calling backward.";
}

void SavedVariable::save(const Tensor& tensor, bool is_output) {
    if (!tensor.defined()) {
        was_default_constructed_ = true;
        data_ = Tensor();
        packed_.reset();
        hooks_.reset();
        grad_fn_.reset();
        grad_accumulator_.reset();
        output_nr_ = 0;
        requires_grad_ = false;
        is_leaf_ = false;
        is_output_ = false;
        version_counter_ = VariableVersion(false);
        saved_version_ = 0;
        return;
    }
    if (tensor.unsafeGetTensorImpl()->is_inference()) {
        TP_THROW(
            RuntimeError,
            "Inference tensors cannot be saved for backward. Please do not use "
            "Tensors created in inference mode in computation tracked by autograd. "
            "To work around this, you can make a clone to get a normal tensor and "
            "use it in autograd, or use `no_grad()` instead of `inference_mode()`.");
    }
    was_default_constructed_ = false;
    is_output_ = is_output;
    requires_grad_ = impl::requires_grad(tensor);
    is_leaf_ = impl::is_leaf(tensor);
    grad_fn_.reset();
    grad_accumulator_.reset();
    output_nr_ = 0;
    hooks_ = current_saved_variable_hooks();
    data_ = is_output ? tensor.detach() : tensor;
    version_counter_ = tensor.unsafeGetTensorImpl()->version_counter();
    saved_version_ = version_counter_.current_version();
    // The detached output loses its tangent; a forward-over-reverse pass
    // reads it back, so it is kept as it is now.  Hold the output's own
    // tangent slot rather than a copy: the generated wrapper attaches the
    // tangent only after building the backward node, and a shared slot
    // reflects that later update.  An input is the tensor itself and carries
    // its own.
    fw_grad_.reset();
    if (is_output && ForwardADLevel::has_any_level()) {
        // The generated wrapper builds its backward node before marking the
        // result as requiring gradients, so create (or find) its metadata now
        // and share its tangent slot.
        if (auto* meta = impl::get_or_create_autograd_meta(tensor)) {
            fw_grad_ = meta->forward_grad_slot();
        }
    }
    if (hooks_) {
        if (!is_output) {
            grad_fn_ = impl::grad_fn(tensor);
            if (grad_fn_) {
                output_nr_ = impl::output_nr(tensor);
            } else if (requires_grad_ && is_leaf_) {
                auto acc = impl::grad_accumulator(tensor);
                if (!acc) {
                    auto edges = collect_next_edges(tensor);
                    if (!edges.empty()) {
                        acc = std::move(edges[0].function);
                    }
                }
                grad_accumulator_ = std::move(acc);
            }
        }
        ScopedNoGrad no_grad;
        const uint32_t version_before_pack = data_.unsafeGetTensorImpl()->version();
        packed_ = hooks_->pack(is_output ? data_ : data_.detach());
        if (version_before_pack != data_.unsafeGetTensorImpl()->version()) {
            TP_THROW(
                RuntimeError,
                "A saved tensor pack hook is modifying its input in place. "
                "Tensors provided as input to pack hook cannot be modified by "
                "in-place operations as this can lead to unexpected side-effects.");
        }
        data_ = Tensor();
    } else {
        packed_.reset();
    }
}

SavedVariable::~SavedVariable() {
    release_fw_grad();
}

void SavedVariable::release_fw_grad() {
    if (!fw_grad_) return;
    if (fw_grad_.use_count() == 1) {
        fw_grad_->clear();
    }
    fw_grad_.reset();
}

Tensor SavedVariable::with_fw_grad(const Tensor& value) const {
    if (!fw_grad_ || !value.defined()) return value;
    const std::vector<uint64_t> lvls = fw_grad_->levels();
    if (lvls.empty()) return value;
    Tensor out;
    for (uint64_t lvl : lvls) {
        if (!ForwardADLevel::try_get_by_idx(lvl)) continue;
        const Tensor& tangent = fw_grad_->value(lvl);
        if (!tangent.defined()) continue;
        if (!out.defined()) {
            // A fresh alias per unpack: the tangent of a tensor cannot be set twice.
            out = value.detach();
        }
        impl::set_fw_grad(out, tangent, lvl, /* is_inplace_op */ false);
    }
    return out.defined() ? out : value;
}

Tensor SavedVariable::unpack_output(const std::shared_ptr<Node>& owner,
                                    uint32_t output_nr) const {
    Tensor value = unpack();
    if (!value.defined() || !owner || !GradMode::is_enabled() ||
        !isFloatingOrComplexType(value.dtype())) {
        return value;
    }
    std::vector<std::pair<uint64_t, Tensor>> saved_tangents;
    if (ForwardADLevel::has_any_level()) {
        for (uint64_t lvl : ForwardADLevel::active_levels()) {
            const Tensor t = impl::fw_grad(value, lvl);
            if (t.defined()) saved_tangents.emplace_back(lvl, t);
        }
    }
    Tensor attached = value.detach();
    impl::set_requires_grad(attached, true);
    impl::set_grad_fn(attached, owner, output_nr);
    for (const auto& [lvl, tangent] : saved_tangents) {
        impl::set_fw_grad(attached, tangent, lvl, /* is_inplace_op */ false);
    }
    return attached;
}

Tensor SavedVariable::unpack() const {
    if (hooks_) {
        if (version_counter_.is_enabled()) {
            const uint32_t current = version_counter_.current_version();
            if (current != saved_version_) {
                TP_THROW(RuntimeError,
                         "one of the variables needed for gradient computation has "
                         "been modified by an inplace operation: [saved version: " +
                             std::to_string(saved_version_) +
                             "; current version: " + std::to_string(current) + "]");
            }
        }
        Tensor unpacked = hooks_->unpack(packed_);
        if (unpacked.defined() && !is_output_ && GradMode::is_enabled() &&
            !impl::requires_grad(unpacked) && (grad_fn_ || requires_grad_) &&
            isFloatingOrComplexType(unpacked.dtype())) {
            Tensor var = unpacked.detach();
            if (grad_fn_) {
                impl::set_requires_grad(var, true);
                impl::set_grad_fn(var, grad_fn_, output_nr_);
            } else if (requires_grad_) {
                impl::set_requires_grad(var, true);
                if (grad_accumulator_) {
                    impl::set_grad_accumulator(var, grad_accumulator_);
                }
            }
            return with_fw_grad(var);
        }
        return with_fw_grad(unpacked);
    }
    if (!data_.defined()) {
        if (!was_default_constructed_) {
            TP_THROW(RuntimeError, backward_twice_message());
        }
        return Tensor();
    }
    uint32_t current = data_.unsafeGetTensorImpl()->version();
    if (current != saved_version_) {
        TP_THROW(RuntimeError,
                 "one of the variables needed for gradient computation has "
                 "been modified by an inplace operation: [saved version: " +
                     std::to_string(saved_version_) +
                     "; current version: " + std::to_string(current) + "]");
    }
    return with_fw_grad(data_);
}

} // namespace tpx
} // namespace tensorplay
