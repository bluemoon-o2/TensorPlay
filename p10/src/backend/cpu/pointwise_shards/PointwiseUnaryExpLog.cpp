#include "backend/cpu/PointwiseKernelsCommon.h"

namespace tensorplay {
namespace cpu {

#define TP_DEFINE_CPLX_FLOAT_PAIR(name, vop, cplx_fn)                          \
    static constexpr auto name##_scalar = [](auto x) { return std::name(x); }; \
    Tensor name##_kernel(const Tensor& self) {                                 \
        if (isComplexType(self.dtype()))                                       \
            return cplx_unary_vec(self, veccomplex::Op::vop,                   \
                                  [](auto x) { return cplx_fn(x); });          \
        return unary_float_op_kernel(self, name##_scalar, vecunary::VOp::vop); \
    }                                                                          \
    Tensor& name##_out_cpu(const Tensor& self, Tensor& out) {                  \
        return unary_float_out_kernel(                                         \
            self, out, name##_kernel, name##_scalar, vecunary::VOp::vop);      \
    }

#define TP_DEFINE_REAL_FLOAT_PAIR(name, vop)                                   \
    static constexpr auto name##_scalar = [](auto x) { return std::name(x); }; \
    Tensor name##_kernel(const Tensor& self) {                                 \
        return unary_float_op_kernel(self, name##_scalar, vecunary::VOp::vop); \
    }                                                                          \
    Tensor& name##_out_cpu(const Tensor& self, Tensor& out) {                  \
        return unary_float_out_kernel(                                         \
            self, out, name##_kernel, name##_scalar, vecunary::VOp::vop);      \
    }

TP_DEFINE_CPLX_FLOAT_PAIR(exp, Exp, tensorplay::exp)

TP_DEFINE_CPLX_FLOAT_PAIR(expm1, Expm1, cx_expm1)
TP_DEFINE_REAL_FLOAT_PAIR(erf, Erf)
TP_DEFINE_REAL_FLOAT_PAIR(erfc, Erfc)
TP_DEFINE_CPLX_FLOAT_PAIR(log, Log, tensorplay::log)
TP_DEFINE_CPLX_FLOAT_PAIR(log10, Log10, tensorplay::log10)
TP_DEFINE_CPLX_FLOAT_PAIR(log1p, Log1p, cx_log1p)
TP_DEFINE_CPLX_FLOAT_PAIR(log2, Log2, cx_log2)
TP_DEFINE_REAL_FLOAT_PAIR(lgamma, Lgamma)
TP_DEFINE_CPLX_FLOAT_PAIR(sqrt, Sqrt, tensorplay::sqrt)
#undef TP_DEFINE_CPLX_FLOAT_PAIR
#undef TP_DEFINE_REAL_FLOAT_PAIR

static constexpr auto rsqrt_scalar = [](auto x) {
    using T = decltype(x);
    return static_cast<T>(1) / std::sqrt(x);
};
Tensor rsqrt_kernel(const Tensor& self) {
    if (isComplexType(self.dtype()))
        return cplx_unary_vec(self, veccomplex::Op::Rsqrt,
                              [](auto x) { return cx_rsqrt(x); });
    return unary_float_op_kernel(self, rsqrt_scalar, vecunary::VOp::Rsqrt);
}
Tensor& rsqrt_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_out_kernel(
        self, out, rsqrt_kernel, rsqrt_scalar, vecunary::VOp::Rsqrt);
}

static constexpr auto sigmoid_scalar = [](auto x) {
    using T = decltype(x);
    return static_cast<T>(1) / (static_cast<T>(1) + std::exp(-x));
};
static bool sigmoid_keeps_stub(const Tensor& self) {
    const DType dt = self.dtype();
    if (dt == DType::Float32 && vecunary::vec_ready()) {
        // VecUnary's inline AVX-512/AVX2/NEON VOp::Sigmoid uses range-checked
        // fast exp + NR reciprocal, beating the SLEEF-backed stub by 5-8x on
        // AVX-512 and ~1.5x on ARM64 NEON.
        return false;
    }
    return self.is_contiguous() &&
           (dt == DType::Float32 || dt == DType::Float64);
}
Tensor sigmoid_kernel(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 4);
    if (isComplexType(self.dtype()))
        return cplx_unary_vec(self, veccomplex::Op::Sigmoid,
                              [](auto x) { return cx_sigmoid(x); });
    const DType dt = self.dtype();
    if (sigmoid_keeps_stub(self)) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), dt, self.device());
        const int64_t n = self.numel();
        if (dt == DType::Float32) {
            const float* src = self.data_ptr<float>();
            float* dst = result.data_ptr<float>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
                sigmoid_f32_stub(DeviceType::CPU, src + b, dst + b, e - b);
            });
        } else {
            const double* src = self.data_ptr<double>();
            double* dst = result.data_ptr<double>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
                sigmoid_f64_stub(DeviceType::CPU, src + b, dst + b, e - b);
            });
        }
        return result;
    }
    return unary_float_op_kernel(self, sigmoid_scalar, vecunary::VOp::Sigmoid);
}
Tensor& sigmoid_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_out_kernel(
        self, out, sigmoid_kernel, sigmoid_scalar, vecunary::VOp::Sigmoid);
}

TENSORPLAY_LIBRARY_IMPL(CPU, PointwiseUnaryExpLog) {
    m.impl("exp.out", exp_out_cpu);
    m.impl("expm1.out", expm1_out_cpu);
    m.impl("erf.out", erf_out_cpu);
    m.impl("erfc.out", erfc_out_cpu);
    m.impl("log.out", log_out_cpu);
    m.impl("log10.out", log10_out_cpu);
    m.impl("log1p.out", log1p_out_cpu);
    m.impl("log2.out", log2_out_cpu);
    m.impl("lgamma.out", lgamma_out_cpu);
    m.impl("sqrt.out", sqrt_out_cpu);
    m.impl("rsqrt.out", rsqrt_out_cpu);
    m.impl("sigmoid.out", sigmoid_out_cpu);
    m.impl("exp", exp_kernel);
    m.impl("expm1", expm1_kernel);
    m.impl("erf", erf_kernel);
    m.impl("erfc", erfc_kernel);
    m.impl("log", log_kernel);
    m.impl("log10", log10_kernel);
    m.impl("log1p", log1p_kernel);
    m.impl("log2", log2_kernel);
    m.impl("lgamma", lgamma_kernel);
    m.impl("sqrt", sqrt_kernel);
    m.impl("rsqrt", rsqrt_kernel);
    m.impl("sigmoid", sigmoid_kernel);
}

} // namespace cpu
} // namespace tensorplay
