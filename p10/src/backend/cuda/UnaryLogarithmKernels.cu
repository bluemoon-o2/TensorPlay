// Unary exponential kernels: the logarithms and the log-gamma.
#include "PointwiseCommon.cuh"
#include "StreamingAccess.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace tensorplay::cuda {

namespace {

// 16-byte packed lgammaf path for Half/BFloat16 (CUDALoops caps vec_size at 4
// scalars = 8 bytes on 2-byte dtypes, so a dedicated uint4 kernel doubles
// memory transaction width and cuts issue overhead in half).
template <typename T, bool Streaming>
__global__ void lgamma_lowp_vec16_kernel(int64_t n, const T* in, T* out) {
    constexpr int kVec = 8;
    const int64_t spans = n / kVec;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const uint4* in_v = reinterpret_cast<const uint4*>(in);
    uint4* out_v = reinterpret_cast<uint4*>(out);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < spans; i += stride) {
        union { uint4 u; T v[kVec]; } pack;
        pack.u = Streaming ? tp_ldcs(in_v + i) : in_v[i];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            pack.v[k] = static_cast<T>(::lgammaf(static_cast<float>(pack.v[k])));
        }
        if constexpr (Streaming) {
            tp_stcs(out_v + i, pack.u);
        } else {
            out_v[i] = pack.u;
        }
    }
    for (int64_t i = spans * kVec +
                     static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = static_cast<T>(::lgammaf(static_cast<float>(in[i])));
    }
}

bool try_lgamma_lowp_vec16(const Tensor& self, const Tensor& out) {
    if (self.dtype() != DType::Float16 && self.dtype() != DType::BFloat16) {
        return false;
    }
    if (out.dtype() != self.dtype() || !packed_pointwise_destination(self, out)) {
        return false;
    }
    const uintptr_t mask =
        reinterpret_cast<uintptr_t>(self.data_ptr()) |
        reinterpret_cast<uintptr_t>(out.data_ptr());
    if ((mask & 15u) != 0) return false;
    const int64_t n = self.numel();
    if (n <= 0) return true;
    const int64_t spans = (n + 7) / 8;
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>((spans + 255) / 256, 65535));
    const CUDAStream launch_stream = getCurrentCUDAStream();
    const auto stream = launch_stream.stream();
    const int64_t l2_bytes = loop_l2_cache_bytes(launch_stream.device_index());
    const bool streaming = l2_bytes > 0 && n * 4 >= kStreamL2Factor * l2_bytes;
#define TP_LAUNCH_LGAMMA16(CT)                                                \
    if (streaming) {                                                          \
        lgamma_lowp_vec16_kernel<CT, true><<<grid, 256, 0, stream>>>(         \
            n, self.data_ptr<CT>(), out.data_ptr<CT>());                      \
    } else {                                                                  \
        lgamma_lowp_vec16_kernel<CT, false><<<grid, 256, 0, stream>>>(        \
            n, self.data_ptr<CT>(), out.data_ptr<CT>());                      \
    }
    if (self.dtype() == DType::Float16) {
        TP_LAUNCH_LGAMMA16(Half);
    } else {
        TP_LAUNCH_LGAMMA16(BFloat16);
    }
#undef TP_LAUNCH_LGAMMA16
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace

Tensor log_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog{});
    return unary_float_op_kernel_v2(self, LogFunctor());
}

Tensor log10_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog10{});
    return unary_float_op_kernel_v2(self, Log10Functor());
}

Tensor log1p_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog1p{});
    return unary_float_op_kernel_v2(self, Log1pFunctor());
}

Tensor log2_kernel_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_math_kernel_cuda(self, CxLog2{});
    return unary_float_op_kernel_v2(self, Log2Functor());
}

Tensor lgamma_kernel_cuda(const Tensor& self) {
    if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
        Tensor out = empty_like_in_input_order_cuda(self, self.dtype());
        if (try_lgamma_lowp_vec16(self, out)) return out;
    }
    return unary_float_op_kernel_v2(self, LgammaFunctor());
}

#define TP_FLOAT_UNARY_OUT(op, FunctorType)                                   \
    Tensor& op##_out_cuda(const Tensor& self, Tensor& out) {                  \
        if (isQuantizedType(self.dtype()) || isComplexType(self.dtype())) {   \
            return write_out(out, op##_kernel_cuda(self));                    \
        }                                                                     \
        return unary_float_op_kernel_out(self, out, FunctorType());           \
    }

TP_FLOAT_UNARY_OUT(log, LogFunctor)
TP_FLOAT_UNARY_OUT(log10, Log10Functor)
TP_FLOAT_UNARY_OUT(log1p, Log1pFunctor)
TP_FLOAT_UNARY_OUT(log2, Log2Functor)
TP_FLOAT_UNARY_OUT(lgamma, LgammaFunctor)

#undef TP_FLOAT_UNARY_OUT

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryExponentialKernels) {
    m.impl("log", log_kernel_cuda);
    m.impl("log.out", log_out_cuda);
    m.impl("log10", log10_kernel_cuda);
    m.impl("log10.out", log10_out_cuda);
    m.impl("log1p", log1p_kernel_cuda);
    m.impl("log1p.out", log1p_out_cuda);
    m.impl("log2", log2_kernel_cuda);
    m.impl("log2.out", log2_out_cuda);
    m.impl("lgamma", lgamma_kernel_cuda);
    m.impl("lgamma.out", lgamma_out_cuda);
}

}  // namespace tensorplay::cuda
