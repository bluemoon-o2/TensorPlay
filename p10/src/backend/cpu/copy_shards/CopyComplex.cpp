#include "backend/cpu/CopyKernelsCommon.h"

namespace tensorplay {
namespace cpu {

bool copy_cpu_complex(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::ComplexHalf:
            copy_cpu_for_dst<complex<Half>>(self, src);
            return true;
        case DType::ComplexFloat:
            copy_cpu_for_dst<complex<float>>(self, src);
            return true;
        case DType::ComplexDouble:
            copy_cpu_for_dst<complex<double>>(self, src);
            return true;
        case DType::BComplex32:
            copy_cpu_for_dst<complex<BFloat16>>(self, src);
            return true;
        default:
            return false;
    }
}

#ifdef USE_MPS
bool copy_mps_complex(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::ComplexHalf:
            copy_mps_for_dst<complex<Half>>(self, src);
            return true;
        case DType::ComplexFloat:
            copy_mps_for_dst<complex<float>>(self, src);
            return true;
        case DType::ComplexDouble:
            copy_mps_for_dst<complex<double>>(self, src);
            return true;
        case DType::BComplex32:
            copy_mps_for_dst<complex<BFloat16>>(self, src);
            return true;
        default:
            return false;
    }
}
#endif

} // namespace cpu
} // namespace tensorplay
