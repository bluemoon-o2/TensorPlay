#include "Autograd.h"
#include "Exception.h"
#include "TensorImpl.h"

#include <string>
#include <tuple>
#include <utility>

namespace tensorplay {
namespace tpx {
namespace {

// Refuse tensors carrying an active transform level: their public metadata
// describes an unbatched view while the payload lives in the transform
// wrapper, so these storage-level kernels must not touch it.
void reject_transform(const Tensor& t, const char* op) {
    const auto& impl = t.unsafeGetTensorImpl();
    if (impl && impl->is_batched()) {
        TP_THROW(NotImplementedError, std::string(op),
                 " is not supported for tensors inside an active transform layer");
    }
}

// Alias that shares the source's storage and version counter so writes
// through the alias stay tracked; autograd metadata is not carried over.
Tensor alias_sharing_version(const Tensor& self) {
    const auto& impl = self.unsafeGetTensorImpl();
    Tensor out(impl->storage(), impl->sizes().vec(), impl->strides().vec(),
               impl->dtype(), impl->storage_offset());
    out.unsafeGetTensorImpl()->share_version_counter(*impl);
    return out;
}

// Copies tangents from `src` onto `dst` for every currently visible active
// forward level except `skip_level` so nested dual/primal wrappers preserve
// outer-level tangents.
void copy_fw_grads_except(const Tensor& src, const Tensor& dst,
                          int64_t skip_level) {
    if (!ForwardADLevel::has_any_level()) return;
    for (uint64_t lvl : ForwardADLevel::active_levels()) {
        if (static_cast<int64_t>(lvl) == skip_level) continue;
        const Tensor tangent = impl::fw_grad(src, lvl);
        if (tangent.defined()) {
            impl::set_fw_grad(dst, tangent, lvl, /* is_inplace_op */ false);
        }
    }
}

// Native kernel for dual creation: the dual is an alias of the primal.  The
// tangent is validated against the primal's forward state and attached to
// the result here, so every entry path through the dispatcher sees the same
// semantics.  Any tangents at outer levels are preserved on the alias.
Tensor make_dual_native(const Tensor& primal, const Tensor& tangent,
                        int64_t level) {
    TP_CHECK(primal.defined(), "_make_dual expected a defined primal tensor");
    TP_CHECK(level >= 0, "_make_dual expected a non-negative level");
    reject_transform(primal, "_make_dual");
    TP_CHECK(
        !impl::is_fw_grad_defined(primal, static_cast<uint64_t>(level)),
        "Making a dual Tensor based on a Tensor that already has a forward "
        "gradient at the same level ", level, " is not supported.");
    Tensor out = alias_sharing_version(primal);
    copy_fw_grads_except(primal, out, level);
    impl::set_fw_grad(out, tangent, static_cast<uint64_t>(level),
                      /* is_inplace_op */ false);
    return out;
}

// Primal extraction: returns an alias that strips only `level`'s tangent
// while keeping tangents at any other active levels intact.
Tensor fw_primal_native(const Tensor& self, int64_t level) {
    TP_CHECK(self.defined(), "_fw_primal expected a defined tensor");
    TP_CHECK(level >= 0, "_fw_primal expected a non-negative level");
    reject_transform(self, "_fw_primal");
    Tensor out = alias_sharing_version(self);
    copy_fw_grads_except(self, out, level);
    return out;
}

// Unpack a dual tensor into (primal, tangent).  The primal strips only
// `level` (preserving outer levels) and the tangent is read from the
// forward-gradient storage at `level` (may be undefined).
std::tuple<Tensor, Tensor> unpack_dual_native(const Tensor& dual,
                                              int64_t level) {
    TP_CHECK(dual.defined(), "_unpack_dual expected a defined tensor");
    TP_CHECK(level >= 0, "_unpack_dual expected a non-negative level");
    reject_transform(dual, "_unpack_dual");
    Tensor primal = alias_sharing_version(dual);
    copy_fw_grads_except(dual, primal, level);
    return std::make_tuple(
        std::move(primal),
        impl::fw_grad(dual, static_cast<uint64_t>(level)));
}

} // namespace

// The kernels are backend-neutral storage-level code, so they register under
// the composite key and are reachable for every backend through the
// composite fallthrough.
TENSORPLAY_LIBRARY_IMPL(Composite, ForwardAdComposite) {
    m.impl("_make_dual", make_dual_native);
    m.impl("_fw_primal", fw_primal_native);
    m.impl("_unpack_dual", unpack_dual_native);
}

// The composite fallthrough only covers backend keys, but dispatch can land
// directly on the autograd keys (e.g. a vmap batch rule re-dispatching below
// the transform on a payload whose keyset names AutogradCPU).  The same
// storage-level kernel serves there: _unpack_dual carries no backward
// formula, so there is no autograd bookkeeping to add.  (_fw_primal has one;
// its generated autograd kernel redispatches to the composite kernel.)
// Every backend's autograd key is covered, the out-of-tree one included.
namespace {
struct RegisterUnpackDualAutograd {
    RegisterUnpackDualAutograd() {
        auto& dispatcher = Dispatcher::singleton();
        for (size_t i = 0; i < kBackendKeyCount; ++i) {
            dispatcher.registerKernel(
                "_unpack_dual", toAutogradKey(static_cast<DispatchKey>(i)),
                &unpack_dual_native);
        }
    }
} register_unpack_dual_autograd;
} // namespace

} // namespace tpx
} // namespace tensorplay
