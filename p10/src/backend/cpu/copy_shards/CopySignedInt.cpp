#include "backend/cpu/CopyKernelsCommon.h"

namespace tensorplay {
namespace cpu {

bool copy_cpu_signed_int(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::Int8:
        case DType::QInt8:
            copy_cpu_for_dst<int8_t>(self, src);
            return true;
        case DType::Int16:
            copy_cpu_for_dst<int16_t>(self, src);
            return true;
        case DType::Int32:
        case DType::QInt32:
            copy_cpu_for_dst<int32_t>(self, src);
            return true;
        case DType::Int64:
            copy_cpu_for_dst<int64_t>(self, src);
            return true;
        default:
            return false;
    }
}

#ifdef USE_MPS
bool copy_mps_signed_int(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::Int8:
        case DType::QInt8:
            copy_mps_for_dst<int8_t>(self, src);
            return true;
        case DType::Int16:
            copy_mps_for_dst<int16_t>(self, src);
            return true;
        case DType::Int32:
        case DType::QInt32:
            copy_mps_for_dst<int32_t>(self, src);
            return true;
        case DType::Int64:
            copy_mps_for_dst<int64_t>(self, src);
            return true;
        default:
            return false;
    }
}
#endif

} // namespace cpu
} // namespace tensorplay
