// Special binary CUDA kernels: the Hurwitz zeta and the x*log helpers.
#include "SpecialKernelUtils.cuh"

#include <SpecialMath.h>
#include "OutWrite.h"

namespace tensorplay::cuda {
namespace {

using special_detail::binary_float_cuda;
using special_detail::shape_of;
using special_detail::typed_binary_cuda;
using special_detail::TypedMathBinary;
using tensorplay::special_math::calc_xlog1py;
using tensorplay::special_math::calc_xlogy;
using tensorplay::special_math::chebyshev_polynomial_t_forward;
using tensorplay::special_math::chebyshev_polynomial_u_forward;
using tensorplay::special_math::chebyshev_polynomial_v_forward;
using tensorplay::special_math::chebyshev_polynomial_w_forward;
using tensorplay::special_math::hermite_polynomial_h_forward;
using tensorplay::special_math::hermite_polynomial_he_forward;
using tensorplay::special_math::laguerre_polynomial_l_forward;
using tensorplay::special_math::legendre_polynomial_p_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_t_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_u_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_v_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_w_forward;
using tensorplay::special_math::zeta;
using tensorplay::special_math::zeta_scalar;

struct XLog1pyFn {
    template <typename T>
    __device__ T operator()(T x, T y) const { return calc_xlog1py(x, y); }
};

struct XLogyFn {
    template <typename T>
    __device__ T operator()(T x, T y) const { return calc_xlogy(x, y); }
};

__host__ __device__ inline float zeta_f32(float x, float q) {
    constexpr float kMachEps = 2.98023223876953125e-8f;
    static constexpr float kBernoulliDenom[12] = {
        12.0f,
        -720.0f,
        30240.0f,
        -1209600.0f,
        47900160.0f,
        -1.8924375803183791606e9f,
        7.47242496e10f,
        -2.950130727918164224e12f,
        1.1646782814350067249e14f,
        -4.5979787224074726105e15f,
        1.8152105401943546773e17f,
        -7.1661652561756670113e18f,
    };
    if (x != x || q != q) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (x == 1.0f) {
        return std::numeric_limits<float>::infinity();
    }
    if (x < 1.0f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (q <= 0.0f) {
        if (q == ::floorf(q)) {
            return std::numeric_limits<float>::infinity();
        }
        if (x != ::floorf(x)) {
            return std::numeric_limits<float>::quiet_NaN();
        }
    }
    float s = ::powf(q, -x);
    float a = q;
    float b = 0.0f;
    int i = 0;
    while ((i < 9) || (a <= 9.0f)) {
        ++i;
        a += 1.0f;
        b = ::powf(a, -x);
        s += b;
        if ((-kMachEps * s < b) && (b < kMachEps * s)) {
            return s;
        }
    }
    const float w = a;
    const float inv_w = 1.0f / w;
    s += b * w / (x - 1.0f);
    s -= 0.5f * b;
    a = 1.0f;
    float k = 0.0f;
    for (int j = 0; j < 12; ++j) {
        a *= x + k;
        b *= inv_w;
        float t = a * b / kBernoulliDenom[j];
        s += t;
        t = ::fabsf(t / s);
        if (t < kMachEps) {
            return s;
        }
        k += 1.0f;
        a *= x + k;
        b *= inv_w;
        k += 1.0f;
    }
    return s;
}

struct ZetaFn {
    __host__ __device__ double operator()(double a, double b) const { return zeta(a, b); }
    __host__ __device__ float runf(float a, float b) const { return zeta_f32(a, b); }
};

Tensor zeta_cuda(const Tensor& s, const Tensor& q) {
    return binary_float_cuda(s, q, ZetaFn{}, "zeta");
}
Tensor xlog1py_cuda(const Tensor& x, const Tensor& y) {
    return typed_binary_cuda(x, y, XLog1pyFn{});
}
Tensor xlogy_cuda(const Tensor& x, const Tensor& y) {
    return typed_binary_cuda(x, y, XLogyFn{});
}

// out= entries: the answer width is the promoted width the allocating form
// produces; matching destinations take the pass straight into their buffer.
template <typename Fn>
Tensor& typed_binary_out_cuda(const Tensor& x, const Tensor& y, Tensor& out, Fn fn) {
    DType dtype = promoteTypes(x.dtype(), y.dtype());
    if (!isFloatingType(dtype)) dtype = DType::Float32;
    const std::vector<int64_t> output_shape =
        broadcast_shapes(shape_of(x), shape_of(y));
    if (destination_takes(out, x.device(), dtype, output_shape) &&
        read_while_write_is_safe(x, out) && read_while_write_is_safe(y, out)) {
        if (out.numel() == 0) {
            return out;
        }
        Tensor lhs = (x.dtype() == dtype) ? x : x.to(dtype);
        Tensor rhs = (y.dtype() == dtype) ? y : y.to(dtype);
        switch (dtype) {
            case DType::Float32:
                if (special_detail::try_special_binary_pack<float>(lhs, rhs, out, TypedMathBinary<Fn, float>{fn}))
                    return out;
                break;
            case DType::Float64:
                if (special_detail::try_special_binary_pack<double>(lhs, rhs, out, TypedMathBinary<Fn, double>{fn}))
                    return out;
                break;
            case DType::Float16:
                if (special_detail::try_special_binary_pack<Half>(lhs, rhs, out, TypedMathBinary<Fn, Half>{fn}))
                    return out;
                break;
            case DType::BFloat16:
                if (special_detail::try_special_binary_pack<BFloat16>(lhs, rhs, out, TypedMathBinary<Fn, BFloat16>{fn}))
                    return out;
                break;
            default:
                break;
        }
        TensorIterator iter = TensorIteratorConfig()
            .check_all_same_dtype(true)
            .add_output(out)
            .add_input(lhs)
            .add_input(rhs)
            .build();
        switch (dtype) {
            case DType::Float64:
                gpu_kernel(iter, TypedMathBinary<Fn, double>{fn});
                break;
            case DType::Float16:
                gpu_kernel(iter, TypedMathBinary<Fn, Half>{fn});
                break;
            case DType::BFloat16:
                gpu_kernel(iter, TypedMathBinary<Fn, BFloat16>{fn});
                break;
            default:
                gpu_kernel(iter, TypedMathBinary<Fn, float>{fn});
                break;
        }
        return out;
    }
    return write_out(out, typed_binary_cuda(x, y, fn));
}

Tensor& xlog1py_out_cuda(const Tensor& x, const Tensor& y, Tensor& out) {
    return typed_binary_out_cuda(x, y, out, XLog1pyFn{});
}
Tensor& xlogy_out_cuda(const Tensor& x, const Tensor& y, Tensor& out) {
    return typed_binary_out_cuda(x, y, out, XLogyFn{});
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialBinaryKernels) {
    m.impl("zeta", zeta_cuda);
    m.impl("xlog1py", xlog1py_cuda);
    m.impl("xlogy", xlogy_cuda);
    m.impl("xlog1py.OutTensor", xlog1py_out_cuda);
    m.impl("xlogy.OutTensor", xlogy_out_cuda);
}

}  // namespace tensorplay::cuda
