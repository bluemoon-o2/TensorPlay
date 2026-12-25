#include "backend/cpu/CopyKernelsCommon.h"

namespace tensorplay {
namespace cpu {

bool copy_cpu_fp8(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::Float8_e4m3fn:
            copy_cpu_for_dst<Float8_e4m3fn>(self, src);
            return true;
        case DType::Float8_e5m2:
            copy_cpu_for_dst<Float8_e5m2>(self, src);
            return true;
        case DType::Float8_e4m3fnuz:
            copy_cpu_for_dst<Float8_e4m3fnuz>(self, src);
            return true;
        case DType::Float8_e5m2fnuz:
            copy_cpu_for_dst<Float8_e5m2fnuz>(self, src);
            return true;
        case DType::Float8_e8m0fnu:
            copy_cpu_for_dst<Float8_e8m0fnu>(self, src);
            return true;
        default:
            return false;
    }
}

#ifdef USE_MPS
bool copy_mps_fp8(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::Float8_e4m3fn:
            copy_mps_for_dst<Float8_e4m3fn>(self, src);
            return true;
        case DType::Float8_e5m2:
            copy_mps_for_dst<Float8_e5m2>(self, src);
            return true;
        case DType::Float8_e4m3fnuz:
            copy_mps_for_dst<Float8_e4m3fnuz>(self, src);
            return true;
        case DType::Float8_e5m2fnuz:
            copy_mps_for_dst<Float8_e5m2fnuz>(self, src);
            return true;
        case DType::Float8_e8m0fnu:
            copy_mps_for_dst<Float8_e8m0fnu>(self, src);
            return true;
        default:
            return false;
    }
}
#endif

} // namespace cpu
} // namespace tensorplay
