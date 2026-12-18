// Sorting operators - CPU kernels.
#include "Tensor.h"
#include "Dispatcher.h"

#include <tuple>

namespace tensorplay {
#ifdef USE_CUDA
namespace cuda {
// Values-only ordering along dim 0 for a tensor whose gradient is not being
// recorded; the CUDA backend owns the radix path, the composite below owns
// differentiation through sort.
Tensor msort_cuda(const Tensor& self);
}  // namespace cuda
#endif

namespace cpu {
namespace {
Tensor msort_composite(const Tensor& self) {
#ifdef USE_CUDA
    if (self.device().is_cuda()) {
        return ::tensorplay::cuda::msort_cuda(self);
    }
#endif
    return std::get<0>(self.sort(0, false));
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(Composite, SortingComposites) {
    m.impl("msort", msort_composite);
}

} // namespace cpu
} // namespace tensorplay
