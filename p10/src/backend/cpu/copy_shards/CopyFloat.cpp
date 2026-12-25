#include "backend/cpu/CopyKernelsCommon.h"

namespace tensorplay {
namespace cpu {

bool copy_cpu_float(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::Float32:
            copy_cpu_for_dst<float>(self, src);
            return true;
        case DType::Float64:
            copy_cpu_for_dst<double>(self, src);
            return true;
        case DType::Float16:
            copy_cpu_for_dst<Half>(self, src);
            return true;
        case DType::BFloat16:
            copy_cpu_for_dst<BFloat16>(self, src);
            return true;
        default:
            return false;
    }
}

#ifdef USE_MPS
bool copy_mps_float(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::Float32:
            copy_mps_for_dst<float>(self, src);
            return true;
        case DType::Float64:
            copy_mps_for_dst<double>(self, src);
            return true;
        case DType::Float16:
            copy_mps_for_dst<Half>(self, src);
            return true;
        case DType::BFloat16:
            copy_mps_for_dst<BFloat16>(self, src);
            return true;
        default:
            return false;
    }
}
#endif

} // namespace cpu
} // namespace tensorplay
