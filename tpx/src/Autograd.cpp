#include "Autograd.h"
#include "Dispatcher.h"
#include "ForwardFallback.h"
#include "SavedVariable.h"
#include "TensorImpl.h"
#include "AccumulateGrad.h"
#include "Engine.h"
#include "InputBuffer.h"
#include "ManualNodes.h" // For AsStridedBackward
#include "LocalDispatchKeySet.h"
#include "TransformDispatch.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "tensorplay/ops/AutogradNodesGenerated.h"
#ifdef USE_CUDA
#include "CUDAGenerator.h"
#include "CUDARuntime.h"
#endif

#include <set>

#ifdef USE_MPS
namespace tensorplay {
namespace mps {
P10_API Tensor mps_fused_ce_fwd_infer(
    const Tensor& logits, const Tensor& target, int64_t ignore_index,
    int64_t reduction);
P10_API std::tuple<Tensor, Tensor, Tensor> mps_fused_ce_fwd_train_lse(
    const Tensor& logits, const Tensor& target, int64_t ignore_index,
    int64_t reduction);
P10_API Tensor mps_fused_ce_bwd_out_ex(
    const Tensor& logits, const Tensor& target, const Tensor& maxes,
    const Tensor& sums, const Tensor& grad_out, const Tensor& inv_valid,
    int64_t ignore_index, bool scalar_grad, bool implicit_unit_grad,
    bool lse_mode);
}  // namespace mps
}  // namespace tensorplay
#endif

namespace tensorplay {
namespace tpx {

namespace impl {

AutogradMeta* get_autograd_meta(const Tensor& t) {
    if (auto* impl = t.unsafeGetTensorImpl().get()) {
        return static_cast<AutogradMeta*>(impl->autograd_meta());
    }
    return nullptr;
}

AutogradMeta* get_or_create_autograd_meta(const Tensor& t) {
    const auto& impl = t.unsafeGetTensorImpl();
    if (!impl) return nullptr;
    if (auto* meta = impl->autograd_meta()) {
        return static_cast<AutogradMeta*>(meta);
    }
    auto meta = std::make_unique<AutogradMeta>();
    auto* raw = meta.get();
    impl->set_autograd_meta(std::move(meta));
    return raw;
}

std::shared_ptr<Node> grad_fn(const Tensor& t) {
    auto* meta = get_autograd_meta(t);
    if (!meta) return nullptr;
    if (!meta->has_view_info()) return meta->grad_fn();

    std::lock_guard<std::mutex> lock(meta->view_mutex());
    const auto& base = meta->view_base();
    if (!base.defined()) return meta->grad_fn();

    const uint32_t current_version = t.unsafeGetTensorImpl()->version();
    if (meta->attr_version() == current_version) return meta->grad_fn();
    if (!meta->grad_fn() && !base.requires_grad()) {
        meta->set_attr_version(current_version);
        return nullptr;
    }
    if (meta->creation_meta() != CreationMeta::DEFAULT) {
        TP_THROW(RuntimeError,
                 "a view was modified after its backward history became stale");
    }

    std::shared_ptr<Node> refreshed;
    if (meta->has_view_fn()) {
        const bool previous_grad_mode = GradMode::is_enabled();
        GradMode::set_enabled(true);
        try {
            Tensor replay = meta->view_fn()(base);
            refreshed = grad_fn(replay);
        } catch (...) {
            GradMode::set_enabled(previous_grad_mode);
            throw;
        }
        GradMode::set_enabled(previous_grad_mode);
    } else {
        // The view's current geometry, absolute on the storage it shares
        // with the base: an in-place update of the view's own shape
        // (t_, squeeze_) is part of what the view now reads.
        refreshed = std::make_shared<AsStridedBackward>(
            base, static_cast<std::vector<int64_t>>(t.shape()), t.strides(),
            std::optional<int64_t>(
                static_cast<int64_t>(t.unsafeGetTensorImpl()->storage_offset())));
        refreshed->set_view_fn(true);
        refreshed->add_next_edge_list(collect_next_edges(base));
    }
    std::shared_ptr<Node> previous = meta->retains_grad() ? meta->grad_fn() : nullptr;
    meta->set_grad_fn(std::move(refreshed));
    meta->set_attr_version(current_version);
    if (meta->retains_grad()) move_retains_grad_hook(t, previous, meta->output_nr());
    return meta->grad_fn();
}

namespace {
// Adds each gradient a node receives for `output_nr` into the .grad of the
// tensor it produced.  The tensor is held weakly -- the node is reachable
// from it -- and the gradient is handed on unchanged.  The first gradient is
// copied, so a later in-place step of the backward cannot change it.
Node::PreHookFn retains_grad_hook(const Tensor& t, uint32_t output_nr) {
    weak_intrusive_ptr<TensorImpl> weak(t.unsafeGetTensorImpl());
    return [weak, output_nr](variable_list&& grads) -> variable_list {
        if (output_nr >= grads.size() || !grads[output_nr].defined()) return std::move(grads);
        intrusive_ptr<TensorImpl> owner = weak.lock();
        if (!owner) return std::move(grads);
        const Tensor self(std::move(owner));
        auto* meta = get_autograd_meta(self);
        if (meta == nullptr) return std::move(grads);
        const Tensor& incoming = grads[output_nr];
        std::lock_guard<std::mutex> lock(meta->mutex());
        const Tensor current = meta->grad();
        meta->set_grad(current.defined() ? ops::add(current, incoming) : ops::clone(incoming));
        return std::move(grads);
    };
}
} // namespace

void retain_grad(const Tensor& t) {
    if (!t.requires_grad()) {
        TP_THROW(RuntimeError, "can't retain_grad on Tensor that has requires_grad=False");
    }
    std::shared_ptr<Node> fn = grad_fn(t);
    if (!fn) return;
    auto* meta = get_or_create_autograd_meta(t);
    if (meta == nullptr || meta->retains_grad()) return;
    const uint32_t nr = output_nr(t);
    fn->retains_grad_hooks()[nr] = retains_grad_hook(t, nr);
    meta->set_retains_grad(true);
}

void move_retains_grad_hook(const Tensor& t, const std::shared_ptr<Node>& previous,
                            uint32_t previous_nr) {
    auto* meta = get_autograd_meta(t);
    if (meta == nullptr || !meta->retains_grad()) return;
    const std::shared_ptr<Node> current = meta->grad_fn();
    const uint32_t nr = meta->output_nr();
    if (current == previous && nr == previous_nr) return;
    if (previous && previous->has_extra_state()) {
        previous->retains_grad_hooks().erase(previous_nr);
    }
    if (current) current->retains_grad_hooks()[nr] = retains_grad_hook(t, nr);
}

void set_requires_grad(const Tensor& t, bool requires_grad) {
    const auto& impl = t.unsafeGetTensorImpl();
    if (!impl) return;
    if (!requires_grad && !impl->autograd_meta()) return;

    // The p10 layer performs the invariant check before metadata allocation.
    impl->set_requires_grad(requires_grad);
    if (requires_grad && !impl->autograd_meta()) {
        if (auto* meta = get_or_create_autograd_meta(t)) {
            meta->set_requires_grad(true);
        }
    }
}

void set_view_metadata(
    const Tensor& view,
    const Tensor& base,
    CreationMeta creation_meta,
    std::function<Tensor(const Tensor&)> view_fn,
    bool force_view_fn) {
    if (!view.defined() || !base.defined()) return;
    const auto& view_impl = view.unsafeGetTensorImpl();
    const auto& base_impl = base.unsafeGetTensorImpl();
    if (!view_impl || !base_impl || view_impl == base_impl) return;
    if (view_impl->is_inference()) return;
    if (!view_impl->has_storage() || !base_impl->has_storage() ||
        !view_impl->storage().is_same(base_impl->storage())) {
        return;
    }
    Tensor root_base = base;
    auto* base_meta = get_autograd_meta(base);
    if (base_meta && base_meta->has_view_info() &&
        base_meta->view_base().defined()) {
        root_base = base_meta->view_base();
    }
    if (!root_base.defined()) return;

    if (!force_view_fn && view.dtype() == base.dtype() &&
        !(base_meta && base_meta->has_view_fn())) {
        view_fn = {};
    } else if (base_meta && base_meta->has_view_info() &&
               (view_fn || base_meta->has_view_fn())) {
        std::function<Tensor(const Tensor&)> parent_view_fn;
        if (base_meta->has_view_fn()) {
            parent_view_fn = base_meta->view_fn();
        } else {
            const auto parent_size =
                static_cast<std::vector<int64_t>>(base.shape());
            const auto parent_stride = base.strides();
            const int64_t parent_offset = static_cast<int64_t>(
                base_impl->storage_offset());
            const int64_t root_offset = static_cast<int64_t>(
                root_base.unsafeGetTensorImpl()->storage_offset());
            const int64_t relative_offset = parent_offset - root_offset;
            parent_view_fn = [parent_size, parent_stride, relative_offset](
                                 const Tensor& root) {
                return ops::as_strided(
                    root, parent_size, parent_stride,
                    std::optional<int64_t>(relative_offset));
            };
        }
        auto current_view_fn = std::move(view_fn);
        if (!current_view_fn) {
            const auto child_size =
                static_cast<std::vector<int64_t>>(view.shape());
            const auto child_stride = view.strides();
            const int64_t child_offset =
                static_cast<int64_t>(view_impl->storage_offset());
            const int64_t base_offset =
                static_cast<int64_t>(base_impl->storage_offset());
            const int64_t rel_offset = child_offset - base_offset;
            current_view_fn = [child_size, child_stride, rel_offset](
                                  const Tensor& parent) {
                const int64_t p_off = static_cast<int64_t>(
                    parent.unsafeGetTensorImpl()->storage_offset());
                return ops::as_strided(
                    parent, child_size, child_stride,
                    std::optional<int64_t>(p_off + rel_offset));
            };
        }
        view_fn = [parent_view_fn = std::move(parent_view_fn),
                   current_view_fn = std::move(current_view_fn)](
                      const Tensor& root) {
            return current_view_fn(parent_view_fn(root));
        };
    }
    if (auto* meta = get_or_create_autograd_meta(view)) {
        meta->set_view_info(view, root_base, creation_meta, std::move(view_fn));
    }
}

bool has_view_metadata(const Tensor& t) {
    auto* meta = get_autograd_meta(t);
    return meta != nullptr && meta->has_view_info();
}

void rebase_history(const Tensor& self, std::shared_ptr<Node> grad_fn) {
    TP_CHECK(grad_fn != nullptr, "rebase_history requires a backward node");
    auto* meta = get_autograd_meta(self);
    if (!meta || !meta->has_view_info()) {
        set_grad_fn(self, std::move(grad_fn));
        return;
    }
    if (meta->creation_meta() != CreationMeta::DEFAULT) {
        TP_THROW(RuntimeError,
                 "a view with restricted mutation history cannot be modified inplace");
    }
    const Tensor base = meta->view_base();
    TP_CHECK(base.defined(), "view metadata has no base tensor");
    std::function<Tensor(const Tensor&)> view_fn;
    if (meta->has_view_fn()) view_fn = meta->view_fn();
    auto copy_slices = std::make_shared<CopySlices>(
        base, self, std::move(view_fn), std::move(grad_fn));
    set_grad_fn(base, copy_slices);
    (void)impl::grad_fn(self);
}

Tensor fw_grad(const Tensor& t, uint64_t level) {
    if (!t.defined()) return ForwardGrad::undef_grad();
    auto* meta = get_autograd_meta(t);
    if (!meta) return ForwardGrad::undef_grad();
    return meta->fw_grad(level, t);
}

void set_fw_grad(const Tensor& t, const Tensor& new_grad, uint64_t level,
                 bool is_inplace_op) {
    auto* meta = get_or_create_autograd_meta(t);
    TP_CHECK(meta != nullptr, "cannot attach a forward gradient to this tensor");
    meta->set_fw_grad(new_grad, t, level, is_inplace_op);
}

std::vector<Tensor> fw_grads_from_backward(const char* op_name,
                                           const std::vector<Tensor>& inputs,
                                           const ForwardRerun& rerun) {
    // Under the caller's grad mode, a primal that is part of the caller's
    // graph stays in it, so the tangent is differentiable in it too; any
    // other primal becomes a fresh leaf.  Only inputs with a tangent at the
    // innermost visible level are differentiated; the rest run as they are.
    const int64_t cur_level_i64 = ForwardADLevel::current_level();
    if (cur_level_i64 < 0) return {};
    const uint64_t cur_level = static_cast<uint64_t>(cur_level_i64);
    const bool caller_records = GradMode::is_enabled();
    std::vector<Tensor> args;
    args.reserve(inputs.size());
    std::vector<Tensor> diff_inputs, tangents;
    bool needs_graph = false;
    for (const Tensor& in : inputs) {
        const Tensor tangent = in.defined() ? fw_grad(in, cur_level) : Tensor();
        if (!tangent.defined() || !isFloatingOrComplexType(in.dtype())) {
            args.push_back(in.defined() ? to_non_opt_primal(in) : in);
            continue;
        }
        Tensor primal_orig = to_non_opt_primal(in);
        Tensor primal = primal_orig;
        if (caller_records && primal.requires_grad()) {
            needs_graph = true;
        } else {
            primal = primal.detach();
            // Preserve any outer-level forward tangents on the detached leaf
            // so nested forward-over-forward passes propagate through rerun.
            if (ForwardADLevel::visible_level_count() > 1) {
                ScopedHideTopForwardLevel hide_cur_copy;
                copy_fw_grads(primal_orig, primal);
            }
            set_requires_grad(primal, true);
        }
        needs_graph = needs_graph || (caller_records && tangent.requires_grad());
        diff_inputs.push_back(primal);
        tangents.push_back(tangent);
        args.push_back(std::move(primal));
    }
    TP_CHECK(!InferenceMode::is_enabled() || diff_inputs.empty(),
             "Trying to use forward AD with ", op_name,
             " in inference mode, which records no backward to take its tangent from.");

    // Hide the current level while evaluating the rerun and its double-VJP:
    // at single nesting depth this disables forward AD completely; under
    // nested levels, outer-level tangents keep flowing through the backward
    // so higher-order forward derivatives emerge naturally.
    const bool has_outer_fw = ForwardADLevel::visible_level_count() > 1;
    ScopedHideTopForwardLevel hide_cur;

    // The products are recorded whatever the caller's mode: forward AD
    // answers under no_grad too.
    struct ModeRestore {
        bool previous;
        ~ModeRestore() { GradMode::set_enabled(previous); }
    } restore{caller_records};
    GradMode::set_enabled(true);

    const std::vector<Tensor> outs = rerun(args);
    std::vector<Tensor> result(outs.size());
    if (diff_inputs.empty()) return result;

    std::vector<Tensor> roots, cotangents;
    std::vector<size_t> where;
    for (size_t i = 0; i < outs.size(); ++i) {
        const Tensor& out = outs[i];
        if (!out.defined() || !out.requires_grad()) continue;
        Tensor u = ops::zeros_like(out);
        set_requires_grad(u, true);
        roots.push_back(out);
        cotangents.push_back(std::move(u));
        where.push_back(i);
    }
    if (roots.empty()) return result;

    // vjp(u) = J^H u, recorded; its derivative in u along t is J t.
    const std::vector<Tensor> vjp = tensorplay::tpx::grad(
        roots, diff_inputs, cotangents,
        /*retain_graph=*/true, /*create_graph=*/true, /*allow_unused=*/true);
    std::vector<Tensor> products, product_tangents;
    for (size_t k = 0; k < vjp.size(); ++k) {
        if (vjp[k].defined() && vjp[k].requires_grad()) {
            products.push_back(vjp[k]);
            product_tangents.push_back(tangents[k]);
        }
    }
    std::vector<Tensor> jt;
    if (!products.empty()) {
        // Under nested forward AD, keep GradMode enabled during the second
        // backward pass so C++ backward helpers stay on the autograd dispatch
        // path and propagate outer-level forward tangents; detach afterward if
        // the caller did not ask for a backward graph.
        jt = tensorplay::tpx::grad(products, cotangents, product_tangents,
                                   /*retain_graph=*/needs_graph,
                                   /*create_graph=*/needs_graph || has_outer_fw,
                                   /*allow_unused=*/true);
        if (!needs_graph && has_outer_fw) {
            for (Tensor& t : jt) {
                if (t.defined()) {
                    Tensor d = t.detach();
                    copy_fw_grads(t, d);
                    t = std::move(d);
                }
            }
        }
    }
    GradMode::set_enabled(caller_records);
    // A backward that hands its gradient straight through (clone, a copy)
    // returns the input tangent itself; the output gets its own, so an
    // in-place update of one does not write the other.
    auto shares_an_input_tangent = [&](const Tensor& r) {
        for (const Tensor& t : tangents) {
            if (r.unsafeGetTensorImpl()->storage().is_same(t.unsafeGetTensorImpl()->storage())) {
                return true;
            }
        }
        return false;
    };
    for (size_t j = 0; j < where.size(); ++j) {
        const size_t i = where[j];
        if (j < jt.size() && jt[j].defined()) {
            result[i] = shares_an_input_tangent(jt[j]) ? ops::clone(jt[j]) : jt[j];
        } else {
            result[i] = ops::zeros_like(outs[i]);
        }
    }
    return result;
}

RandomReplay::RandomReplay(const std::vector<Tensor>& inputs,
                           const std::optional<Generator>& generator)
    : generator_(generator) {
    cpu_state_ = (generator_ ? *generator_ : default_generator()).get_state();
#ifdef USE_CUDA
    std::set<int> devices;
    for (const Tensor& t : inputs) {
        if (t.defined() && t.device().is_cuda()) {
            devices.insert(t.device().index() >= 0 ? static_cast<int>(t.device().index())
                                                   : tensorplay::cuda::currentDevice());
        }
    }
    for (int device : devices) {
        tensorplay::cuda::CUDAGuard guard(device);
        cuda_states_.emplace_back(device, tensorplay::cuda::get_rng_state());
    }
#else
    (void)inputs;
#endif
}

std::vector<Tensor> RandomReplay::run(const std::function<std::vector<Tensor>()>& fn) const {
    // Generators are handles: this one shares the stream it names.
    Generator cpu = generator_ ? *generator_ : default_generator();
    struct Streams {
        Generator cpu;
        Tensor cpu_state;
        std::vector<std::pair<int, Tensor>> cuda_states;
        ~Streams() {
            cpu.set_state(cpu_state);
#ifdef USE_CUDA
            for (const auto& [device, state] : cuda_states) {
                tensorplay::cuda::CUDAGuard guard(device);
                tensorplay::cuda::set_rng_state(state);
            }
#endif
        }
    } now{cpu, cpu.get_state(), {}};
#ifdef USE_CUDA
    for (const auto& [device, state] : cuda_states_) {
        tensorplay::cuda::CUDAGuard guard(device);
        now.cuda_states.emplace_back(device, tensorplay::cuda::get_rng_state());
        tensorplay::cuda::set_rng_state(state);
    }
#endif
    cpu.set_state(cpu_state_);
    return fn();
}

void set_output_fw_grad(const Tensor& out, const Tensor& tangent, uint64_t level) {
    if (!tangent.defined() || !out.defined() || !isFloatingOrComplexType(out.dtype())) return;
    if (is_fw_grad_defined(out, level)) return;
    Tensor value = tangent;
    if (tangent.dtype() != out.dtype()) {
        if (ForwardADLevel::current_level() == static_cast<int64_t>(level)) {
            ScopedHideTopForwardLevel hide_lvl;
            value = record_conversion(tangent, tangent.to(out.dtype()));
        } else {
            value = tangent.to(out.dtype());
        }
    }
    set_fw_grad(out, value, level, /* is_inplace_op */ false);
}

void set_output_fw_grad(const Tensor& out, const Tensor& tangent) {
    const int64_t level = ForwardADLevel::current_level();
    if (level < 0) return;
    set_output_fw_grad(out, tangent, static_cast<uint64_t>(level));
}

void set_inplace_fw_grad(const Tensor& self, const Tensor& tangent, uint64_t level) {
    if (!tangent.defined() || !self.defined() || !isFloatingOrComplexType(self.dtype())) return;
    Tensor value = tangent;
    if (tangent.dtype() != self.dtype()) {
        if (ForwardADLevel::current_level() == static_cast<int64_t>(level)) {
            ScopedHideTopForwardLevel hide_lvl;
            value = record_conversion(tangent, tangent.to(self.dtype()));
        } else {
            value = tangent.to(self.dtype());
        }
    }
    Tensor existing = fw_grad(self, level);
    if (existing.defined()) {
        if (existing.unsafeGetTensorImpl() != value.unsafeGetTensorImpl()) {
            const auto active = ForwardADLevel::active_levels();
            ops::copy_(existing, value);
            // ops::copy_ dispatches directly to the storage copy kernel, so
            // propagate any outer-level tangents carried on `value` into
            // `existing` explicitly.
            for (uint64_t other_lvl : active) {
                if (other_lvl == level) continue;
                const Tensor vt = fw_grad(value, other_lvl);
                if (vt.defined()) {
                    set_inplace_fw_grad(existing, vt, other_lvl);
                } else if (is_fw_grad_defined(existing, other_lvl)) {
                    set_inplace_fw_grad(existing, ops::zeros_like(existing), other_lvl);
                }
            }
        }
        return;
    }
    set_fw_grad(self, value, level, /* is_inplace_op */ true);
}

void set_inplace_fw_grad(const Tensor& self, const Tensor& tangent) {
    const int64_t level = ForwardADLevel::current_level();
    if (level < 0) return;
    set_inplace_fw_grad(self, tangent, static_cast<uint64_t>(level));
}

void copy_fw_grads(const Tensor& src, const Tensor& dst) {
    if (!src.defined() || !dst.defined() || !ForwardADLevel::has_any_level()) return;
    for (uint64_t lvl : ForwardADLevel::active_levels()) {
        const Tensor t = fw_grad(src, lvl);
        if (t.defined() && !is_fw_grad_defined(dst, lvl)) {
            set_fw_grad(dst, t, lvl, /* is_inplace_op */ false);
        }
    }
}

void refuse_forward_ad(const char* op_name, bool out_variant) {
    TP_THROW(NotImplementedError, "Trying to use forward AD with ", op_name,
             " that does not support it because ",
             out_variant ? "it is an out= function." : "it has not been implemented yet.");
}

Tensor to_non_opt_fw_grad(const Tensor& t) {
    const int64_t level = ForwardADLevel::current_level();
    return (t.defined() && level >= 0) ? fw_grad(t, static_cast<uint64_t>(level)) : Tensor();
}

Tensor to_non_opt_primal(const Tensor& t) {
    if (t.defined()) {
        if (t.unsafeGetTensorImpl()->is_wrapped_number()) {
            return t;
        }
        const int64_t level = ForwardADLevel::current_level();
        if (level < 0) return t;
        return ops::_fw_primal(t, level);
    }
    return Tensor();
}

// Checks whether the tangent has the same layout (sizes, strides, storage
// offset) as the primal; a mismatch is repaired with a fresh zero buffer so
// in-place tangent updates stay valid.
bool has_same_fw_meta(const Tensor& base, const Tensor& other) {
    if (!base.defined() || !other.defined()) return false;
    if (base.dim() != other.dim()) return false;
    if (base.sizes() != other.sizes()) return false;
    if (base.numel() == 0 && other.numel() == 0) return true;
    if (base.unsafeGetTensorImpl()->storage_offset() !=
        other.unsafeGetTensorImpl()->storage_offset()) {
        return false;
    }
    const auto base_strides = base.unsafeGetTensorImpl()->strides();
    const auto other_strides = other.unsafeGetTensorImpl()->strides();
    const auto base_sizes = base.sizes();
    for (size_t i = 0; i < base_strides.size(); ++i) {
        if (base_strides[i] != other_strides[i] && base_sizes[i] != 1 &&
            base_sizes[i] != 0) {
            return false;
        }
    }
    return true;
}

} // namespace impl

namespace {

std::shared_ptr<Node> get_or_create_grad_accumulator(const Tensor& t,
                                                     AutogradMeta* meta) {
    std::lock_guard<std::mutex> lock(meta->mutex());
    std::shared_ptr<Node> acc = meta->grad_accumulator();
    if (!acc) {
        acc = std::make_shared<AccumulateGrad>(t);
        meta->set_grad_accumulator(acc);
    }
    return acc;
}

bool is_sole_tensor_owner(const tensorplay::Tensor& t) noexcept {
    const auto& impl_ptr = t.unsafeGetTensorImpl();
    if (!impl_ptr) return true;
    const uint32_t rc = impl_ptr.use_count();
    if (rc <= 1) return true;
    // A tensor that crossed into Python (e.g. returned from a custom
    // Function.backward) retains a preserved wrapper with one strong ref to
    // TensorImpl while TensorImpl holds +1 on the wrapper.  When strong == 2
    // and the wrapper's refcount is 1, no external Python or C++ reference
    // exists, so the engine handle is the sole logical owner.
    if (rc == 2 &&
        impl_ptr->has_pyobject_preserved(std::memory_order_acquire)) {
        void* pyobj = impl_ptr->pyobj_slot();
        const auto& hooks = tensorplay::get_pyobject_hooks();
        if (pyobj != nullptr && hooks.refcnt != nullptr &&
            hooks.refcnt(pyobj) == 1) {
            return true;
        }
    }
    return false;
}

bool is_sole_storage_owner(const tensorplay::TensorImpl* impl) noexcept {
    if (impl == nullptr || !impl->has_storage()) return true;
    const auto& st = impl->storage();
    if (st.is_shared()) return false;
    const uint32_t rc = st.use_count();
    if (rc <= 1) return true;
    if (rc == 2) {
        const auto* st_impl = st.unsafeGetStorageImpl().get();
        if (st_impl != nullptr &&
            st_impl->has_pyobject_preserved(std::memory_order_acquire) &&
            st_impl->pyobject_refcnt() == 1) {
            return true;
        }
    }
    return false;
}

} // namespace

void AutogradMeta::accum_grad(const tensorplay::Tensor& grad) {
    const bool grad_mode = GradMode::is_enabled();
    const bool incoming_sparse = grad.is_sparse();
    const bool incoming_compressed = grad.is_sparse_compressed();
    const bool incoming_nested =
        grad.unsafeGetTensorImpl() && grad.unsafeGetTensorImpl()->is_nested();

    // Check sole ownership before acquiring mutex_ so querying a preserved
    // wrapper's refcount never acquires the GIL under AutogradMeta::mutex_.
    const bool sole_tensor = !grad_mode && is_sole_tensor_owner(grad);
    const bool sole_dense =
        sole_tensor && is_sole_storage_owner(grad.unsafeGetTensorImpl().get());

    std::lock_guard<std::mutex> lock(mutex_);

    if (!grad_.defined()) {
        // The first gradient is kept as-is only when the caller's handle is
        // its sole holder and no second-order graph is being recorded.  A
        // gradient that fans out (an addend's gradient reaching two leaves,
        // or a leaf and a buffered interior node) is deep-copied, so later
        // in-place updates of this slot or of the other holder stay private.
        if (incoming_nested) {
            if (sole_tensor) {
                grad_ = grad;
            } else {
                grad_ = grad.to(grad.dtype(), /*non_blocking=*/false, /*copy=*/true);
            }
        } else if (incoming_sparse) {
            if (sole_tensor && !incoming_compressed) {
                grad_ = grad;
            } else {
                grad_ = grad_mode ? ops::clone(grad) : grad.clone();
            }
        } else if (sole_dense) {
            grad_ = grad;
        } else {
            grad_ = grad_mode ? ops::clone(grad) : grad.clone();
        }
        return;
    }

    const bool existing_sparse = grad_.is_sparse();
    const bool existing_compressed = grad_.is_sparse_compressed();
    const bool existing_coo = existing_sparse && !existing_compressed;
    const bool incoming_coo = incoming_sparse && !incoming_compressed;

    if (existing_coo && incoming_coo) {
        grad_ = ops::sparse_add(grad_, grad);
    } else if (existing_sparse && incoming_sparse) {
        // At least one operand is in a compressed sparse layout (CSR/CSC/BSR/BSC).
        // Materialize safely to dense so accumulation never invokes unsupported
        // in-place compressed addition.
        if (!grad_mode) {
            if (existing_compressed && incoming_coo) {
                Tensor dense_sum = grad_.to_dense();
                dense_sum += grad;
                grad_ = std::move(dense_sum);
            } else if (existing_coo && incoming_compressed) {
                Tensor dense_sum = grad.to_dense();
                dense_sum += grad_;
                grad_ = std::move(dense_sum);
            } else {
                Tensor dense_sum = grad_.to_dense();
                dense_sum += grad.to_dense();
                grad_ = std::move(dense_sum);
            }
        } else {
            grad_ = ops::add(ops::to_dense(grad_), ops::to_dense(grad));
        }
    } else if (existing_sparse) {
        // Sparse existing grad + dense incoming grad: result is dense and
        // computed out-of-place without mutating either operand.
        if (!grad_mode) {
            grad_ = grad + grad_.to_dense();
        } else {
            grad_ = ops::add(grad, ops::to_dense(grad_));
        }
    } else if (incoming_sparse) {
        // Dense existing grad + sparse incoming grad.
        if (!grad_mode) {
            if (incoming_compressed) {
                grad_ += grad.to_dense();
            } else {
                grad_ += grad;
            }
        } else {
            grad_ = ops::add(grad_, ops::to_dense(grad));
        }
    } else if (!grad_mode) {
        // First-order accumulation keeps the stored tensor's identity:
        // handles to `.grad` taken earlier observe the running sum.
        grad_ += grad;
    } else {
        grad_ = ops::add(grad_, grad);
    }
}

AutogradMeta::~AutogradMeta() {
    // A saved output may still hold the slot (and the tangent attached to
    // it); clear only when this metadata is its last owner.
    if (fw_grad_ && fw_grad_.use_count() == 1) {
        fw_grad_->clear();
    }
}

std::shared_ptr<ForwardGrad> AutogradMeta::forward_grad_slot() {
    std::lock_guard<std::mutex> lock(fw_mutex_);
    if (!fw_grad_) {
        fw_grad_ = std::make_shared<ForwardGrad>();
    }
    return fw_grad_;
}

void AutogradMeta::set_fw_grad(
    const tensorplay::Tensor& new_grad_base,
    const tensorplay::Tensor& self_base,
    uint64_t level,
    bool is_inplace_op) {
    TP_CHECK(
        !impl::fw_grad(new_grad_base, level).defined(),
        "Setting a forward grad that itself has a forward gradient at the "
        "same level is not supported.");
    TP_CHECK(
        isFloatingOrComplexType(new_grad_base.dtype()) &&
            isFloatingOrComplexType(self_base.dtype()),
        "Expected both tensor and its forward grad to be floating point or complex");
    // Lazy initialization
    {
        std::lock_guard<std::mutex> lock(fw_mutex_);
        if (!fw_grad_) {
            fw_grad_ = std::make_shared<ForwardGrad>();
        }
    }
    if (fw_grad_->contains(level)) {
        // Setting the forward grad again is only allowed if it is a no-op.
        // In-place ops may re-set it so their code generation stays simple.
        TP_CHECK(
            new_grad_base.defined(),
            "Cannot set a forward grad that is an undefined Tensor. Use "
            "_fw_primal(level) to get a new Tensor with this forward grad unset.");
        TP_CHECK(
            is_inplace_op,
            "Only inplace operations can re-set the forward grad of a Tensor "
            "that already has one.");
        TP_CHECK(
            fw_grad_->value(level).unsafeGetTensorImpl() ==
                new_grad_base.unsafeGetTensorImpl(),
            "Cannot set a value of a forward grad if it already exists. "
            "Inplace operations should modify it inplace.");
    } else {
        Tensor new_grad = new_grad_base;

        TP_CHECK(
            self_base.sizes() == new_grad.sizes(),
            "Trying to set a forward gradient that has a different size than "
            "that of the original Tensor, this is not supported.");

        if (is_inplace_op && has_view_info_ && view_base_.defined()) {
            // In-place op on a view without a prior tangent: propagate the
            // tangent to the base and make this tensor's tangent a view of
            // the base's tangent, keeping the view relation consistent.
            const Tensor& base = view_base_;
            if (!impl::fw_grad(base, level).defined()) {
                Tensor new_base_fw_grad;
                if (impl::has_same_fw_meta(new_grad, base) &&
                    impl::has_same_fw_meta(new_grad, self_base)) {
                    new_base_fw_grad = new_grad;
                } else {
                    new_base_fw_grad =
                        ops::_new_zeros_with_same_feature_meta(new_grad, base);

                    Tensor new_fw_grad_value;
                    if (has_view_fn()) {
                        new_fw_grad_value = view_fn()(new_base_fw_grad);
                    } else {
                        new_fw_grad_value = ops::as_strided(
                            new_base_fw_grad,
                            static_cast<std::vector<int64_t>>(self_base.shape()),
                            self_base.strides(),
                            std::optional<int64_t>(static_cast<int64_t>(
                                self_base.unsafeGetTensorImpl()->storage_offset())));
                    }

                    new_fw_grad_value.copy_(new_grad);
                    new_grad = std::move(new_fw_grad_value);
                }
                impl::set_fw_grad(base, new_base_fw_grad, level,
                                  /* is_inplace_op */ false);
            }
        }

        // Enforce the basic layout constraint: the tangent must share the
        // primal's shape so in-place tangent updates stay valid.  The fresh
        // buffer is contiguous -- reproducing a degenerate primal layout
        // (e.g. stride-0 broadcast dims) would make the copy collapse.
        // Materialize via ops::clone so any reverse-mode grad_fn attached to
        // `new_grad` stays connected for higher-order forward-over-reverse
        // differentiation.
        if (!impl::has_same_fw_meta(new_grad, self_base)) {
            Tensor res = ops::clone(
                new_grad,
                std::optional<int64_t>(
                    static_cast<int64_t>(MemoryFormat::Contiguous)));
            if (ForwardADLevel::has_any_level()) {
                for (uint64_t other_lvl : ForwardADLevel::active_levels()) {
                    if (other_lvl == level) continue;
                    if (impl::is_fw_grad_defined(res, other_lvl)) continue;
                    const Tensor vt = impl::fw_grad(new_grad, other_lvl);
                    if (vt.defined()) {
                        impl::set_fw_grad(res, vt, other_lvl, /* is_inplace_op */ false);
                    }
                }
            }
            new_grad = std::move(res);
        }

        fw_grad_->set_value(std::move(new_grad), level);
    }
}

const tensorplay::Tensor& AutogradMeta::fw_grad(
    uint64_t level,
    const tensorplay::Tensor& self) const {
    if (!FwGradMode::is_enabled()) {
        return ForwardGrad::undef_grad();
    }

    std::lock_guard<std::mutex> lock(fw_mutex_);

    const Tensor& direct_fw_grad =
        fw_grad_ ? fw_grad_->value(level) : ForwardGrad::undef_grad();

    if (!direct_fw_grad.defined() && has_view_info_ && view_base_.defined()) {
        // A view without its own tangent reads the base's tangent through the
        // view relation; the value is cached so later reads are direct.
        const Tensor& base = view_base_;
        const Tensor& base_val = impl::fw_grad(base, level);
        if (base_val.defined()) {
            if (!fw_grad_) {
                fw_grad_ = std::make_shared<ForwardGrad>();
            }

            Tensor new_val;
            if (has_view_fn()) {
                new_val = view_fn()(base_val);
            } else {
                const int64_t self_off = static_cast<int64_t>(
                    self.unsafeGetTensorImpl()->storage_offset());
                const int64_t base_off = static_cast<int64_t>(
                    base.unsafeGetTensorImpl()->storage_offset());
                const int64_t base_val_off = static_cast<int64_t>(
                    base_val.unsafeGetTensorImpl()->storage_offset());
                const int64_t target_off = base_val_off + (self_off - base_off);
                new_val = ops::as_strided(
                    base_val,
                    static_cast<std::vector<int64_t>>(self.shape()),
                    self.strides(),
                    std::optional<int64_t>(target_off));
            }

            fw_grad_->set_value(std::move(new_val), level);
            return fw_grad_->value(level);
        }
    }
    return direct_fw_grad;
}

std::vector<Edge> collect_next_edges(const Tensor& t) {
    std::vector<Edge> edges;
    if (impl::requires_grad(t)) {
        // Record the forward shape on every edge regardless of target kind:
        // the engine reduces broadcast-inflated grads back to it.  The dtype
        // casts floating gradients to it before the consumer node runs.
        auto shape = symbolic_sizes(t);
        const DType dt = t.dtype();
        auto fill_metadata = [&](Edge& edge) {
            edge.grad_dtype = dt;
            edge.device_type_hint = t.device().type();
            edge.device_index_hint = t.device().index();
#ifdef USE_CUDA
            if (t.device().is_cuda()) {
                edge.stream = tensorplay::cuda::getCurrentStream(
                    static_cast<int>(t.device().index()));
            } else {
                edge.stream = Stream(Stream::DEFAULT, t.device());
            }
#else
            edge.stream = Stream(Stream::DEFAULT, t.device());
#endif
        };
        auto fn = impl::grad_fn(t);
        if (fn) {
            Edge edge(std::move(fn), impl::output_nr(t), std::move(shape));
            fill_metadata(edge);
            edges.push_back(std::move(edge));
        } else {
            // Leaf
            auto* meta = impl::get_autograd_meta(t);
            if (meta) {
                // Hold a strong reference locally: the graph edge becomes its
                // owner, while the tensor only keeps a weak cache reference.
                std::shared_ptr<Node> acc = get_or_create_grad_accumulator(t, meta);
                Edge edge(std::move(acc), 0, std::move(shape));
                fill_metadata(edge);
                edges.push_back(std::move(edge));
            } else {
                edges.emplace_back();
            }
        }
    } else {
        edges.emplace_back();
    }
    return edges;
}

std::vector<Edge> collect_next_edges(const std::optional<Tensor>& t) {
    if (t.has_value()) {
        return collect_next_edges(*t);
    }
    return {Edge()};
}

namespace impl {
bool is_view_of_leaf(const Tensor& t) {
    // Walk the grad_fn chain through view nodes; if it terminates at an
    // AccumulateGrad the (transitive) base is a leaf that requires grad.
    auto fn = grad_fn(t);
    while (fn && fn->is_view_fn()) {
        const auto& edges = fn->next_edges();
        if (edges.empty()) return false;
        fn = edges[0].function;
    }
    return fn != nullptr && dynamic_cast<AccumulateGrad*>(fn.get()) != nullptr;
}
} // namespace impl

#ifdef USE_MPS
namespace {

struct MpsFusedCEBackward : public Node {
    SavedVariable logits_saved_;
    Tensor target_;
    Tensor neg_lse_l2e_;
    Tensor inv_valid_;
    int64_t ignore_index_;
    bool scalar_grad_;
    bool implicit_unit_grad_ = false;

    MpsFusedCEBackward(const Tensor& logits, Tensor target, Tensor neg_lse_l2e,
                       Tensor inv_valid, int64_t ignore_index,
                       bool scalar_grad)
        : logits_saved_(logits),
          target_(std::move(target)),
          neg_lse_l2e_(std::move(neg_lse_l2e)),
          inv_valid_(std::move(inv_valid)),
          ignore_index_(ignore_index),
          scalar_grad_(scalar_grad) {
        set_materialize_grads(false);
    }

    std::string name() const override { return "MpsFusedCEBackward"; }

    size_t num_inputs() const override { return 1; }

    void collect_saved_tensors(std::vector<Tensor>& out) const override {
        Tensor l = logits_saved_.unpack();
        if (l.defined()) out.push_back(std::move(l));
        if (target_.defined()) out.push_back(target_);
        if (neg_lse_l2e_.defined()) out.push_back(neg_lse_l2e_);
        if (inv_valid_.defined()) out.push_back(inv_valid_);
    }

    void release_variables() override {
        logits_saved_.reset_data();
        target_ = Tensor();
        neg_lse_l2e_ = Tensor();
        inv_valid_ = Tensor();
    }

    variable_list apply(variable_list&& inputs) override {
        const bool has_grad = !inputs.empty() && inputs[0].defined();
        const bool use_unit = implicit_unit_grad_ && !has_grad && scalar_grad_;
        implicit_unit_grad_ = false;
        if (!has_grad && !use_unit) {
            return {Tensor()};
        }
        if (!should_compute_output(0)) {
            return {Tensor()};
        }
        Tensor logits = logits_saved_.unpack();
        Tensor grad_out = has_grad ? inputs[0] : Tensor();
        Tensor dlogits = tensorplay::mps::mps_fused_ce_bwd_out_ex(
            logits, target_, neg_lse_l2e_, Tensor(), grad_out, inv_valid_,
            ignore_index_, scalar_grad_, use_unit, /*lse_mode=*/true);
        return {std::move(dlogits)};
    }
};

}  // namespace

TENSORPLAY_API Tensor mps_fused_ce_autograd(
    const Tensor& logits, const Tensor& target, int64_t ignore_index,
    int64_t reduction) {
    const bool needs_grad =
        GradMode::is_enabled() && !InferenceMode::is_enabled() &&
        logits.requires_grad() && !autograd_dispatch_excluded();
    if (!needs_grad) {
        return tensorplay::mps::mps_fused_ce_fwd_infer(
            logits, target, ignore_index, reduction);
    }
    auto [loss_out, neg_lse_l2e, inv_valid] =
        tensorplay::mps::mps_fused_ce_fwd_train_lse(
            logits, target, ignore_index, reduction);
    auto grad_fn = std::make_shared<MpsFusedCEBackward>(
        logits, target, std::move(neg_lse_l2e), std::move(inv_valid),
        ignore_index, reduction != 0);
    grad_fn->add_next_edge_list(collect_next_edges(logits));
    impl::set_requires_grad(loss_out, true);
    impl::set_grad_fn(loss_out, std::move(grad_fn));
    return loss_out;
}
#endif

void backward(const std::vector<Tensor>& tensors, const std::vector<Tensor>& gradients, bool retain_graph, bool create_graph,
              const std::vector<Tensor>& inputs) {
    if (!gradients.empty() && tensors.size() != gradients.size()) {
        TP_THROW(RuntimeError, "Mismatch in tensors and gradients size");
    }

#ifdef USE_MPS
    if (tensors.size() == 1 && !retain_graph && !create_graph &&
        inputs.empty() && (gradients.empty() || !gradients[0].defined()) &&
        !AnomalyMode::is_enabled() && !Engine::has_compiled_autograd_hook() &&
        !tensorplay::impl::python_dispatch_active()) {
        const auto& root_tensor = tensors[0];
        if (root_tensor.requires_grad() && root_tensor.numel() == 1) {
            auto root_fn = impl::grad_fn(root_tensor);
            auto* root_meta = impl::get_autograd_meta(root_tensor);
            const bool root_plain =
                (root_meta == nullptr) ||
                (!root_meta->retains_grad() && root_meta->hooks().empty());
            if (root_fn && root_plain && !root_fn->has_extra_state()) {
                if (auto* ce = dynamic_cast<MpsFusedCEBackward*>(root_fn.get())) {
                    if (ce->scalar_grad_ && ce->next_edges().size() == 1) {
                        const auto& edge0 = ce->next_edges()[0];
                        if (auto* acc = dynamic_cast<AccumulateGrad*>(
                                edge0.function.get())) {
                            auto* leaf_meta = impl::get_autograd_meta(acc->value_);
                            if (!acc->has_extra_state() &&
                                leaf_meta != nullptr &&
                                leaf_meta->hooks().empty() &&
                                leaf_meta->post_acc_grad_hooks().empty() &&
                                acc->value_.requires_grad() &&
                                acc->value_.device().is_mps() &&
                                !acc->value_.is_sparse() &&
                                !(acc->value_.impl() &&
                                  acc->value_.impl()->is_nested()) &&
                                acc->value_.dim() == 2) {
                                const bool prev_grad = GradMode::is_enabled();
                                struct LocalNoGradRestore {
                                    bool prev;
                                    ~LocalNoGradRestore() {
                                        GradMode::set_enabled(prev);
                                    }
                                } restore{prev_grad};
                                GradMode::set_enabled(false);
                                Tensor logits = ce->logits_saved_.unpack();
                                Tensor dlogits =
                                    tensorplay::mps::mps_fused_ce_bwd_out_ex(
                                        logits, ce->target_, ce->neg_lse_l2e_,
                                        Tensor(), Tensor(), ce->inv_valid_,
                                        ce->ignore_index_,
                                        /*scalar_grad=*/true,
                                        /*implicit_unit_grad=*/true,
                                        /*lse_mode=*/true);
                                ce->release_variables();
                                leaf_meta->accum_grad(dlogits);
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    std::vector<Edge> roots;
    std::vector<Tensor> root_grads;
    roots.reserve(tensors.size());
    root_grads.reserve(tensors.size());

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& tensor = tensors[i];
        if (!tensor.requires_grad()) {
            TP_THROW(RuntimeError, "Tensor does not require grad and does not have a grad_fn");
        }

        auto fn = impl::grad_fn(tensor);

        // Prepare gradient
        Tensor grad;
        if (i < gradients.size() && gradients[i].defined()) {
            grad = gradients[i];
        } else {
            if (tensor.numel() != 1) {
                TP_THROW(RuntimeError, "grad can be implicitly created only for scalar outputs");
            }
            bool skipped_unit_grad = false;
#ifdef USE_MPS
            if (tensors.size() == 1 && !retain_graph && !create_graph &&
                inputs.empty() && fn && !fn->has_extra_state() &&
                !Engine::has_compiled_autograd_hook() &&
                !tensorplay::impl::python_dispatch_active()) {
                if (auto* ce = dynamic_cast<MpsFusedCEBackward*>(fn.get())) {
                    if (ce->scalar_grad_) {
                        ce->implicit_unit_grad_ = true;
                        skipped_unit_grad = true;
                    }
                }
            }
#endif
            if (!skipped_unit_grad) {
                // Create scalar tensor on the same device and fill with 1.0.
                // The ones_like factory is used (rather than an empty tensor plus
                // an asynchronous fill_) so the value is visible to the engine's
                // kernels on the current stream as soon as the root is consumed.
                grad = Tensor::ones_like(tensor);
            }
        }
        root_grads.push_back(grad);

        // Prepare root
        if (fn) {
            roots.emplace_back(fn, impl::output_nr(tensor));
        } else if (tensor.requires_grad()) {
            // Leaf node
            auto* meta = impl::get_autograd_meta(tensor);
            if (meta) {
                std::shared_ptr<Node> acc = get_or_create_grad_accumulator(tensor, meta);
                roots.emplace_back(std::move(acc), 0);
            }
        }
    }

    // Named inputs restrict the pass to the graph leading to them; the
    // engine runs their nodes, so a leaf's accumulator fills its .grad and a
    // non-leaf's node hands its gradient to the retained-gradient hook.
    std::vector<Edge> output_edges;
    output_edges.reserve(inputs.size());
    for (const auto& input : inputs) {
        if (!input.requires_grad()) {
            TP_THROW(RuntimeError, "One of the differentiated Tensors does not require grad");
        }
        if (auto fn = impl::grad_fn(input)) {
            impl::retain_grad(input);
            output_edges.emplace_back(fn, impl::output_nr(input));
        } else if (auto* meta = impl::get_autograd_meta(input)) {
            std::shared_ptr<Node> acc = get_or_create_grad_accumulator(input, meta);
            output_edges.emplace_back(std::move(acc), 0);
        } else {
            TP_THROW(RuntimeError, "Could not determine gradient edge for input");
        }
    }

    Engine::get_default_engine().execute(roots, root_grads, retain_graph, create_graph,
                                         /*accumulate_grad=*/true, output_edges);
}

std::vector<Tensor> grad(
    const std::vector<Tensor>& outputs,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& grad_outputs,
    bool retain_graph,
    bool create_graph,
    bool allow_unused) {

    if (outputs.empty()) {
        TP_THROW(RuntimeError, "grad requires at least one output tensor");
    }
    if (inputs.empty()) {
        TP_THROW(RuntimeError, "grad requires at least one input tensor");
    }

    // 1. Prepare roots
    std::vector<Edge> roots;
    roots.reserve(outputs.size());
    std::vector<Tensor> root_grads;
    root_grads.reserve(outputs.size());

    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& output = outputs[i];
        if (!output.requires_grad()) {
            TP_THROW(RuntimeError, "element " + std::to_string(i) + " of tensors does not require grad and does not have a grad_fn");
        }

        // Prepare grad
        Tensor gradient;
        if (i < grad_outputs.size() && grad_outputs[i].defined()) {
            gradient = grad_outputs[i];
        } else {
            if (output.numel() != 1) {
                TP_THROW(RuntimeError, "grad can be implicitly created only for scalar outputs");
            }
            gradient = Tensor::ones_like(output);
        }
        root_grads.push_back(gradient);

        // Prepare edge
        if (auto fn = impl::grad_fn(output)) {
            roots.emplace_back(fn, impl::output_nr(output));
        } else {
            // Leaf
            auto* meta = impl::get_autograd_meta(output);
            if (meta) {
                std::shared_ptr<Node> acc = get_or_create_grad_accumulator(output, meta);
                roots.emplace_back(std::move(acc), 0);
            }
        }
    }

    // 2. Build the output edges (the tensors w.r.t. which we differentiate).
    // The engine captures the input gradients of these edges' functions.
    std::vector<Edge> output_edges;
    output_edges.reserve(inputs.size());

    for (const auto& input : inputs) {
        if (!input.requires_grad()) {
            TP_THROW(RuntimeError, "One of the differentiated Tensors does not require grad");
        }

        Edge edge;
        if (auto fn = impl::grad_fn(input)) {
            edge = Edge(fn, impl::output_nr(input));
        } else {
            // Leaf
            auto* meta = impl::get_autograd_meta(input);
            if (meta) {
                std::shared_ptr<Node> acc = get_or_create_grad_accumulator(input, meta);
                edge = Edge(std::move(acc), 0);
            }
        }

        if (!edge.is_valid()) {
            TP_THROW(RuntimeError, "Could not determine gradient edge for input");
        }
        output_edges.push_back(std::move(edge));
    }

    // 3. Execute
    auto captured = Engine::get_default_engine().execute(roots, root_grads, retain_graph,
                                                         create_graph, /*accumulate_grad=*/false,
                                                         output_edges);

    // 4. Collect results
    std::vector<Tensor> results;
    results.reserve(inputs.size());

    for (size_t i = 0; i < inputs.size(); ++i) {
        Tensor res;
        if (i < captured.size() && captured[i].defined()) {
            res = captured[i];
        } else {
            if (!allow_unused) {
                TP_THROW(RuntimeError, "One of the differentiated Tensors was not used in the graph");
            }
        }
        results.push_back(std::move(res));
    }

    return results;
}

void backward(const Tensor& tensor, const Tensor& gradient, bool retain_graph, bool create_graph) {
    std::vector<Tensor> tensors = {tensor};
    std::vector<Tensor> gradients;
    if (gradient.defined()) {
        gradients.push_back(gradient);
    }
    backward(tensors, gradients, retain_graph, create_graph);
}

Tensor as_strided(const Tensor& self, const std::vector<int64_t>& size,
                  const std::vector<int64_t>& stride,
                  std::optional<int64_t> storage_offset) {
    // The dispatched operator records the view and its backward.
    return ops::as_strided(self, size, stride, storage_offset);
}

Tensor narrow(const Tensor& self, int64_t dim, int64_t start, int64_t length) {
    // routing through the generated slice op carries the gradient via
    // SliceBackward.
    if (length < 0) {
        TP_THROW(RuntimeError, "narrow(): length cannot be negative but got ", length);
    }
    return tensorplay::tpx::ops::slice(self, dim, start, start + length, 1);
}

// expand() moved to the generated dispatcher surface;
// the derivative formulas in derivatives.yaml now resolve against
// tensorplay::tpx::ops::expand, which carries autograd routing.

// back to the source tensor's dtype and device.
struct ToCopyBackward : public Node {
    DType dtype_;
    Device device_;

    ToCopyBackward(DType dtype, Device device) : dtype_(dtype), device_(device) {}

    size_t num_inputs() const override { return 1; }

    variable_list apply(variable_list&& inputs) override {
        if (inputs.empty() || !inputs[0].defined()) return {Tensor()};
        Tensor grad = inputs[0];
        // A real source receives the real part of a complex gradient.
        if (isComplexType(grad.dtype()) && !isComplexType(dtype_)) {
            grad = ops::real(grad);
        }
        // Through the recording conversion so a second derivative sees it.
        return {record_conversion(grad, grad.to(device_, dtype_))};
    }
};

namespace {
void propagate_conversion_fw_grads(const Tensor& self, const Tensor& result) {
    if (!ForwardADLevel::has_any_level()) return;
    const uint64_t lvl = static_cast<uint64_t>(ForwardADLevel::current_level());
    const Tensor tangent = impl::fw_grad(self, lvl);
    impl::ScopedHideTopForwardLevel hide_lvl;
    if (ForwardADLevel::has_any_level()) {
        propagate_conversion_fw_grads(self, result);
    }
    if (tangent.defined()) {
        impl::set_fw_grad(
            result,
            record_conversion(tangent, tangent.to(result.device(), result.dtype())),
            lvl, /* is_inplace_op */ false);
    }
}
} // namespace

// Records a conversion of ``self`` into ``result``.  Only a floating or
// complex result is differentiable; a conversion that changed nothing
// returned ``self`` itself and has nothing to record.  The gradient flows
// back converted to the source's dtype and device, and every active tangent
// is converted forward like the value.
Tensor record_conversion(const Tensor& self, Tensor result) {
    if (!result.defined() ||
        result.unsafeGetTensorImpl() == self.unsafeGetTensorImpl() ||
        !isFloatingOrComplexType(result.dtype())) {
        return result;
    }
    const bool requires_grad =
        GradMode::is_enabled() && !InferenceMode::is_enabled() &&
        self.requires_grad() && !autograd_dispatch_excluded();
    if (requires_grad) {
        auto grad_fn = std::make_shared<ToCopyBackward>(self.dtype(), self.device());
        grad_fn->add_next_edge_list(collect_next_edges(self));
        impl::set_requires_grad(result, true);
        impl::set_grad_fn(result, grad_fn);
    }
    if (ForwardADLevel::has_any_level()) {
        propagate_conversion_fw_grads(self, result);
    }
    return result;
}

namespace {

// The conversion records its own node, so the call it makes runs beneath
// autograd: nothing under it records history a second time, and a dispatch
// mode is handed the conversion itself rather than the copy it is made of.
//
// Not under a function transform: a batched value is unwrapped and the call
// made again one level down, where the conversion is that level's own and has
// to record history there.  Excluding autograd for the whole call would reach
// that inner call too, and the gradient a transform asks for would vanish.
struct BelowConversionAutograd {
    std::optional<tensorplay::impl::ExcludeDispatchKeyGuard> guard;
    BelowConversionAutograd() {
        if (!tensorplay::transform::are_transforms_active()) {
            guard.emplace(DispatchKeySet::autograd_keys());
        }
    }
};

} // namespace

Tensor to(const Tensor& self, DType dtype, bool non_blocking, bool copy) {
    // Naming the dtype the value already carries asks for no conversion, and a
    // value that is not converted has no history to record: it comes back as it
    // stands, so neither the run beneath autograd nor the record below it has
    // anything to do.  A value under a batch rule, or one a dispatch hook is
    // watching, is not that simple -- the hook is watching for the conversion
    // itself -- so those take the general path.
    if (!copy && self.defined() && self.dtype() == dtype &&
        !tensorplay::impl::python_dispatch_active() && !self.is_batched()) {
        return self;
    }
    Tensor result;
    {
        BelowConversionAutograd below;
        result = self.to(dtype, non_blocking, copy);
    }
    return record_conversion(self, std::move(result));
}

Tensor to(const Tensor& self, Device device, bool non_blocking, bool copy) {
    Tensor result;
    {
        BelowConversionAutograd below;
        result = self.to(device, non_blocking, copy);
    }
    return record_conversion(self, std::move(result));
}

Tensor to(const Tensor& self, Device device, DType dtype, bool non_blocking, bool copy) {
    Tensor result;
    {
        BelowConversionAutograd below;
        result = self.to(device, dtype, non_blocking, copy);
    }
    return record_conversion(self, std::move(result));
}

#ifdef USE_CUDA
namespace {

struct GroupedMmBackward : public Node {
    SavedVariable self_saved_;
    SavedVariable mat2_saved_;
    SavedVariable offs_saved_;
    bool self_needed_;
    bool mat2_needed_;

    GroupedMmBackward(const Tensor& self, const Tensor& mat2, const Tensor& offs,
                      bool self_needed, bool mat2_needed)
        : self_saved_(mat2_needed ? self : Tensor()),
          mat2_saved_(self_needed ? mat2 : Tensor()),
          offs_saved_(offs),
          self_needed_(self_needed),
          mat2_needed_(mat2_needed) {}

    std::string name() const override { return "GroupedMmBackward"; }

    size_t num_inputs() const override { return 1; }

    void collect_saved_tensors(std::vector<Tensor>& out) const override {
        Tensor s = self_saved_.unpack();
        if (s.defined()) out.push_back(std::move(s));
        Tensor m = mat2_saved_.unpack();
        if (m.defined()) out.push_back(std::move(m));
        Tensor o = offs_saved_.unpack();
        if (o.defined()) out.push_back(std::move(o));
    }

    void release_variables() override {
        self_saved_.reset_data();
        mat2_saved_.reset_data();
        offs_saved_.reset_data();
    }

    variable_list apply(variable_list&& inputs) override {
        if (inputs.empty() || !inputs[0].defined()) {
            return {Tensor(), Tensor()};
        }
        const Tensor& grad_out = inputs[0];
        const bool need_self = self_needed_ && should_compute_output(0);
        const bool need_mat2 = mat2_needed_ && should_compute_output(1);
        if (!need_self && !need_mat2) {
            return {Tensor(), Tensor()};
        }
        Tensor self_val = need_mat2 ? self_saved_.unpack() : Tensor();
        Tensor mat2_val = need_self ? mat2_saved_.unpack() : Tensor();
        Tensor offs_val = offs_saved_.unpack();

        // Preserve double-backward differentiability when create_graph=True.
        if (GradMode::is_enabled() &&
            (grad_out.requires_grad() ||
             (need_self && mat2_val.defined() && mat2_val.requires_grad()) ||
             (need_mat2 && self_val.defined() && self_val.requires_grad()))) {
            Tensor grad_self;
            if (need_self) {
                grad_self = ops::grouped_mm(grad_out, ops::transpose(mat2_val, 1, 2), offs_val);
            }
            Tensor grad_mat2;
            if (need_mat2) {
                // Compute dW via differentiable per-group mm only when higher-order grad is requested.
                const int64_t G = mat2_val.defined() ? mat2_val.size(0) : offs_val.size(0);
                const int64_t K = self_val.size(1);
                const int64_t N = grad_out.size(1);
                const int64_t M = self_val.size(0);
                Tensor offs_cpu = offs_val.to(Device(DeviceType::CPU), DType::Int64).contiguous();
                const int64_t* op = static_cast<const int64_t*>(offs_cpu.data_ptr());
                std::vector<Tensor> gw_parts;
                gw_parts.reserve(static_cast<size_t>(G));
                int64_t start = 0;
                for (int64_t g = 0; g < G; ++g) {
                    const int64_t end = std::max<int64_t>(start, std::min<int64_t>(op[g], M));
                    if (end > start) {
                        Tensor s_g = ops::narrow(self_val, 0, start, end - start);
                        Tensor go_g = ops::narrow(grad_out, 0, start, end - start);
                        gw_parts.push_back(ops::mm(ops::transpose(s_g, 0, 1), go_g));
                    } else {
                        gw_parts.push_back(ops::zeros({K, N}, self_val.dtype(),
                                                      self_val.device(), false, false));
                    }
                    start = end;
                }
                grad_mat2 = ops::stack(gw_parts, 0);
            }
            return {std::move(grad_self), std::move(grad_mat2)};
        }

        // Under an active Python dispatch mode (such as FLOP counting), route
        // backward GEMMs through dispatched grouped_mm / _grouped_mm ops so
        // modes observe backward work while keeping the zero-D2H-sync kernels.
        if (tensorplay::impl::python_dispatch_active()) {
            Tensor grad_self;
            if (need_self) {
                grad_self = ops::grouped_mm(
                    grad_out, ops::transpose(mat2_val, 1, 2), offs_val);
            }
            Tensor grad_mat2;
            if (need_mat2) {
                grad_mat2 = ops::_grouped_mm(
                    ops::transpose(self_val, 0, 1), grad_out,
                    std::optional<Tensor>(offs_val));
            }
            return {std::move(grad_self), std::move(grad_mat2)};
        }

        // Fast zero-D2H-sync CUDA grouped GEMM backward for both dSelf and dMat2.
        static const OperatorHandle bwd_handle =
            Dispatcher::singleton().findHandle("_grouped_mm_backward_cuda");
        auto [grad_self, grad_mat2] = DispatchStub<
            std::tuple<Tensor, Tensor>,
            const Tensor&, const Tensor&, const Tensor&, const Tensor&,
            bool, bool>::call(bwd_handle, DispatchKey::CUDA,
                              grad_out, self_val, mat2_val, offs_val,
                              need_self, need_mat2);
        return {std::move(grad_self), std::move(grad_mat2)};
    }
};

Tensor grouped_mm_autograd_cuda(const Tensor& self, const Tensor& mat2,
                                const Tensor& offs) {
    static const OperatorHandle fwd_handle =
        Dispatcher::singleton().findHandle("_grouped_mm_forward_cuda");
    Tensor out = DispatchStub<Tensor, const Tensor&, const Tensor&,
                              const Tensor&>::call(
        fwd_handle, DispatchKey::CUDA, self, mat2, offs);
    const bool req_self = self.requires_grad();
    const bool req_mat2 = mat2.requires_grad();
    // grouped_mm records autograd inside the CUDA kernel path rather than via
    // an AutogradCUDA wrapper.  When a Python dispatch mode invokes the kernel,
    // ModeCall excludes keys above DispatchKey::Python (including Autograd*);
    // keep recording history here whenever GradMode is enabled and
    // InferenceMode is not active.
    const bool requires_grad =
        GradMode::is_enabled() && !InferenceMode::is_enabled() &&
        (req_self || req_mat2);
    if (requires_grad) {
        auto grad_fn = std::make_shared<GroupedMmBackward>(
            self, mat2, offs, req_self, req_mat2);
        grad_fn->add_next_edge_list(collect_next_edges(self, mat2));
        impl::set_requires_grad(out, true);
        impl::set_grad_fn(out, std::move(grad_fn));
    }
    return out;
}

} // namespace
#endif // USE_CUDA

} // namespace tpx

#ifdef USE_CUDA
TENSORPLAY_LIBRARY_IMPL(CUDA, GroupedMmAutogradCUDA) {
    m.impl("_grouped_mm_autograd_cuda", &tpx::grouped_mm_autograd_cuda);
}
#endif

} // namespace tensorplay
