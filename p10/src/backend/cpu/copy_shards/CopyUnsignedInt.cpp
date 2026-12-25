#include "backend/cpu/CopyKernelsCommon.h"

namespace tensorplay {
namespace cpu {

bool copy_cpu_unsigned_int(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::UInt8:
        case DType::QUInt8:
            copy_cpu_for_dst<uint8_t>(self, src);
            return true;
        case DType::UInt16:
            copy_cpu_for_dst<uint16_t>(self, src);
            return true;
        case DType::UInt32:
            copy_cpu_for_dst<uint32_t>(self, src);
            return true;
        case DType::UInt64:
            copy_cpu_for_dst<uint64_t>(self, src);
            return true;
        case DType::Bool:
            copy_cpu_for_dst<bool>(self, src);
            return true;
        default:
            return false;
    }
}

#ifdef USE_MPS
bool copy_mps_unsigned_int(Tensor& self, const Tensor& src) {
    switch (self.dtype()) {
        case DType::UInt8:
        case DType::QUInt8:
            copy_mps_for_dst<uint8_t>(self, src);
            return true;
        case DType::UInt16:
            copy_mps_for_dst<uint16_t>(self, src);
            return true;
        case DType::UInt32:
            copy_mps_for_dst<uint32_t>(self, src);
            return true;
        case DType::UInt64:
            copy_mps_for_dst<uint64_t>(self, src);
            return true;
        case DType::Bool:
            copy_mps_for_dst<bool>(self, src);
            return true;
        default:
            return false;
    }
}
#endif

} // namespace cpu
} // namespace tensorplay
