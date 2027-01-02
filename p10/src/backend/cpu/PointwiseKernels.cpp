#include "backend/cpu/PointwiseKernelsCommon.h"

// DispatchStub instances for the tiered activation kernels; defined once here
// because the tier objects (TP_CPU_KERNEL_SRCS) each compile their own copy
// and would collide at link time.
namespace tensorplay { namespace cpu {
DEFINE_DISPATCH(sigmoid_f32_stub);
DEFINE_DISPATCH(silu_f32_stub);
DEFINE_DISPATCH(sigmoid_f64_stub);
DEFINE_DISPATCH(silu_f64_stub);
DEFINE_DISPATCH(softmax_strided_f32_stub);
DEFINE_DISPATCH(softmax_strided_f64_stub);
DEFINE_DISPATCH(softmax_row_stub);
DEFINE_DISPATCH(unary_vec_stub);
DEFINE_DISPATCH(select_vec_stub);
}} // namespace tensorplay::cpu


namespace tensorplay {
namespace cpu {

#ifdef USE_ONEDNN
void onednn_eltwise(const Tensor& src, Tensor& dst, dnnl::algorithm algo, float alpha, float beta) {
    auto& engine = OneDNNContext::get_engine();
    auto& stream = OneDNNContext::get_stream();

    // Create memory descriptors
    dnnl::memory::dims dims;
    for(auto d : src.shape()) dims.push_back(d);
    
    dnnl::memory::dims strides;
    for(auto s : src.strides()) strides.push_back(s);
    
    auto md = dnnl::memory::desc(dims, dnnl::memory::data_type::f32, strides);

    // Create primitive descriptor directly
    auto pd = dnnl::eltwise_forward::primitive_desc(
        engine,
        dnnl::prop_kind::forward_inference,
        algo,
        md,
        md,
        alpha,
        beta);
    
    auto src_mem = dnnl::memory(md, engine, src.data_ptr());
    // If inplace, dst is src
    auto dst_mem = (src.data_ptr() == dst.data_ptr()) ? src_mem : dnnl::memory(md, engine, dst.data_ptr());

    dnnl::eltwise_forward(pd).execute(stream, {
        {DNNL_ARG_SRC, src_mem},
        {DNNL_ARG_DST, dst_mem}
    });
    stream.wait();
}
#endif

// corresponding real dtype (hypot(re, im)).
Tensor complex_abs_kernel(const Tensor& self) {
    DType out_dtype = toRealValueType(self.dtype());
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), out_dtype, self.device());
    const int64_t n = self.numel();
    Tensor self_contig = self.contiguous();

    switch (self.dtype()) {
        case DType::ComplexFloat: {
            using c_t = tensorplay::complex<float>;
            const c_t* src = reinterpret_cast<const c_t*>(self_contig.data_ptr());
            float* dst = result.data_ptr<float>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i) {
                    dst[i] = std::hypot(src[i].real(), src[i].imag());
                }
            });
            break;
        }
        case DType::ComplexDouble: {
            using c_t = tensorplay::complex<double>;
            const c_t* src = reinterpret_cast<const c_t*>(self_contig.data_ptr());
            double* dst = result.data_ptr<double>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i) {
                    dst[i] = std::hypot(src[i].real(), src[i].imag());
                }
            });
            break;
        }
        case DType::ComplexHalf:
        case DType::BComplex32: {
            // Reduced complexes compute the magnitude in float32.
            if (self.dtype() == DType::ComplexHalf) {
                const tensorplay::complex<Half>* src =
                    reinterpret_cast<const tensorplay::complex<Half>*>(self_contig.data_ptr());
                Half* dst = result.data_ptr<Half>();
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) {
                        float re = static_cast<float>(src[i].real());
                        float im = static_cast<float>(src[i].imag());
                        dst[i] = static_cast<Half>(std::hypot(re, im));
                    }
                });
            } else {
                const tensorplay::complex<BFloat16>* src =
                    reinterpret_cast<const tensorplay::complex<BFloat16>*>(self_contig.data_ptr());
                BFloat16* dst = result.data_ptr<BFloat16>();
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) {
                        float re = static_cast<float>(src[i].real());
                        float im = static_cast<float>(src[i].imag());
                        dst[i] = static_cast<BFloat16>(std::hypot(re, im));
                    }
                });
            }
            break;
        }
        default: TP_THROW(TypeError, "complex abs: unsupported dtype");
    }
    return result;
}

// Implementations

// Each functor is named once and shared by the allocating form of its op and by
// the form that writes a caller's destination, so the two cannot drift apart.
static constexpr auto abs_scalar = [](auto x) {
    using T = decltype(x);
    if constexpr (std::is_unsigned_v<T>) {
        return x;
    } else {
        return std::abs(x);
    }
};

Tensor abs_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        if ((self.dtype() == DType::ComplexFloat ||
             self.dtype() == DType::ComplexDouble) &&
            self.is_contiguous() && self.numel() > 0 &&
            veccomplex::avx2_available()) {
            Tensor out = Tensor::empty(
                static_cast<std::vector<int64_t>>(self.shape()),
                toRealValueType(self.dtype()), self.device());
            if (veccomplex::try_abs(self.data_ptr(), out.data_ptr(),
                                    self.numel(), self.dtype()))
                return out;
        }
        return complex_abs_kernel(self);
    }
    return unary_op_kernel(self, abs_scalar, vecunary::VOp::Abs);
}

Tensor& abs_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, abs_kernel, abs_scalar, vecunary::VOp::Abs);
}

static constexpr auto neg_scalar = [](auto x) {
    if constexpr (std::is_same_v<decltype(x), bool>) {
        return x;  // neg of a bool keeps the bool
    } else {
        return -x;
    }
};

Tensor neg_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return cplx_unary_vec(self, veccomplex::Op::Neg,
                              [](auto x) { return -x; });
    }
    return unary_op_kernel(self, neg_scalar, vecunary::VOp::Neg);
}

Tensor& neg_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, neg_kernel, neg_scalar, vecunary::VOp::Neg);
}

static constexpr auto square_scalar = [](auto x) { return x * x; };

Tensor square_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return cplx_unary_vec(self, veccomplex::Op::Square,
                              [](auto x) { return x * x; });
    }
    return unary_op_kernel(self, square_scalar, vecunary::VOp::Square);
}

Tensor& square_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, square_kernel, square_scalar,
                            vecunary::VOp::Square);
}

static constexpr auto sign_scalar = [](auto x) {
    if constexpr (std::is_same_v<decltype(x), bool>) {
        return x ? 1 : 0;
    } else {
        using ctype = decltype(x);
        if (x > ctype(0)) return static_cast<ctype>(1);
        if (x < ctype(0)) return static_cast<ctype>(-1);
        return static_cast<ctype>(0);
    }
};

Tensor sign_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_unary_op_kernel(self, [](auto x) {
            using C = decltype(x);
            using T = typename C::value_type;
            const T m = std::abs(x);
            if (m == T(0)) return C(T(0), T(0));
            return x / C(m, T(0));
        });
    }
    return unary_op_kernel(self, sign_scalar, vecunary::VOp::Sign);
}

Tensor& sign_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, sign_kernel, sign_scalar, vecunary::VOp::Sign);
}

static constexpr auto floor_scalar = [](auto x) { return std::floor(x); };
static constexpr auto ceil_scalar = [](auto x) { return std::ceil(x); };
static constexpr auto round_scalar = [](auto x) { return std::nearbyint(x); };

Tensor floor_kernel(const Tensor& self) {
    if (isIntegralType(self.dtype())) return self.clone();
    return unary_op_kernel(self, floor_scalar, vecunary::VOp::Floor);
}

Tensor& floor_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, floor_kernel, floor_scalar,
                            vecunary::VOp::Floor, {},
                            !isIntegralType(self.dtype()));
}

Tensor ceil_kernel(const Tensor& self) {
    if (isIntegralType(self.dtype())) return self.clone();
    return unary_op_kernel(self, ceil_scalar, vecunary::VOp::Ceil);
}

Tensor& ceil_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, ceil_kernel, ceil_scalar,
                            vecunary::VOp::Ceil, {},
                            !isIntegralType(self.dtype()));
}

Tensor round_kernel(const Tensor& self) {
    if (isIntegralType(self.dtype())) return self.clone();
    return unary_op_kernel(self, round_scalar, vecunary::VOp::Round);
}

Tensor& round_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, round_kernel, round_scalar,
                            vecunary::VOp::Round, {},
                            !isIntegralType(self.dtype()));
}



#define TP_DEFINE_TRIG_PAIR(name, vop)                                         \
    static constexpr auto name##_scalar = [](auto x) { return std::name(x); }; \
    Tensor name##_kernel(const Tensor& self) {                                 \
        if (isComplexType(self.dtype()))                                       \
            return cplx_unary_vec(self, veccomplex::Op::vop,                   \
                                  [](auto x) { return tensorplay::name(x); }); \
        return unary_float_op_kernel(self, name##_scalar, vecunary::VOp::vop); \
    }                                                                          \
    Tensor& name##_out_cpu(const Tensor& self, Tensor& out) {                  \
        return unary_float_out_kernel(                                         \
            self, out, name##_kernel, name##_scalar, vecunary::VOp::vop);      \
    }

TP_DEFINE_TRIG_PAIR(acos, Acos)
TP_DEFINE_TRIG_PAIR(acosh, Acosh)
TP_DEFINE_TRIG_PAIR(asin, Asin)
TP_DEFINE_TRIG_PAIR(asinh, Asinh)
TP_DEFINE_TRIG_PAIR(atan, Atan)
TP_DEFINE_TRIG_PAIR(atanh, Atanh)
TP_DEFINE_TRIG_PAIR(cos, Cos)
TP_DEFINE_TRIG_PAIR(cosh, Cosh)
TP_DEFINE_TRIG_PAIR(sin, Sin)
TP_DEFINE_TRIG_PAIR(sinh, Sinh)
TP_DEFINE_TRIG_PAIR(tan, Tan)
#undef TP_DEFINE_TRIG_PAIR

static constexpr auto tanh_scalar = [](auto x) { return std::tanh(x); };
Tensor tanh_kernel(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 5);
    if (isComplexType(self.dtype()))
        return cplx_unary_vec(self, veccomplex::Op::Tanh,
                              [](auto x) { return tensorplay::tanh(x); });
    return unary_float_op_kernel(self, tanh_scalar, vecunary::VOp::Tanh);
}
Tensor& tanh_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_out_kernel(
        self, out, tanh_kernel, tanh_scalar, vecunary::VOp::Tanh);
}

Tensor sec_kernel_impl(const Tensor& self) {
    if (isComplexType(self.dtype()))
        return complex_unary_op_kernel(self, [](auto x) {
            using T = decltype(x);
            return static_cast<T>(1) / tensorplay::cos(x);
        });
    return unary_float_op_kernel(self, [](auto x) { return 1 / std::cos(x); });
}
Tensor csc_kernel_impl(const Tensor& self) {
    if (isComplexType(self.dtype()))
        return complex_unary_op_kernel(self, [](auto x) {
            using T = decltype(x);
            return static_cast<T>(1) / tensorplay::sin(x);
        });
    return unary_float_op_kernel(self, [](auto x) { return 1 / std::sin(x); });
}
Tensor cot_kernel_impl(const Tensor& self) {
    if (isComplexType(self.dtype()))
        return complex_unary_op_kernel(self, [](auto x) {
            using T = decltype(x);
            return static_cast<T>(1) / tensorplay::tan(x);
        });
    return unary_float_op_kernel(self, [](auto x) { return 1 / std::tan(x); });
}
Tensor tanhshrink_kernel_impl(const Tensor& self) {
    if (isComplexType(self.dtype()))
        return complex_unary_op_kernel(self, [](auto x) { return x - tensorplay::tanh(x); });
    const DType dt = self.dtype();
    if (vecunary::vec_ready() && (dt == DType::Float32 || dt == DType::Float64)) {
        Tensor sc = self.contiguous();
        Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(sc.shape()),
                                   dt, sc.device());
        const int64_t n = sc.numel();
        if (dt == DType::Float32) {
            const float* sp = sc.data_ptr<float>();
            float* dp = out.data_ptr<float>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
                constexpr int64_t kTile = 1024;
                for (int64_t t = b; t < e; t += kTile) {
                    const int64_t te = std::min(e, t + kTile);
                    vecunary::run_f32(vecunary::VOp::Tanh, {}, sp, dp, t, te);
                    for (int64_t i = t; i < te; ++i) dp[i] = sp[i] - dp[i];
                }
            });
        } else {
            const double* sp = sc.data_ptr<double>();
            double* dp = out.data_ptr<double>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
                constexpr int64_t kTile = 512;
                for (int64_t t = b; t < e; t += kTile) {
                    const int64_t te = std::min(e, t + kTile);
                    vecunary::run_f64(vecunary::VOp::Tanh, {}, sp, dp, t, te);
                    for (int64_t i = t; i < te; ++i) dp[i] = sp[i] - dp[i];
                }
            });
        }
        return out;
    }
    return unary_float_op_kernel(self, [](auto x) { return x - std::tanh(x); });
}
Tensor squared_difference_kernel_impl(const Tensor& self, const Tensor& other) {
    Tensor d = sub_kernel(self, other, Scalar(1));
    return mul_kernel(d, d);
}

static constexpr auto frac_scalar = [](auto x) { return x - std::trunc(x); };

Tensor frac_kernel(const Tensor& self) {
    if (isIntegralType(self.dtype())) {
        TP_THROW(NotImplementedError, "frac is not implemented for integral tensors");
    }
    return unary_op_kernel(self, frac_scalar, vecunary::VOp::Frac);
}

Tensor& frac_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, frac_kernel, frac_scalar,
                            vecunary::VOp::Frac, {},
                            !isIntegralType(self.dtype()));
}

static constexpr auto trunc_scalar = [](auto x) { return std::trunc(x); };

Tensor trunc_kernel(const Tensor& self) {
    if (isIntegralType(self.dtype())) return self.clone();
    return unary_op_kernel(self, trunc_scalar, vecunary::VOp::Trunc);
}

Tensor& trunc_out_cpu(const Tensor& self, Tensor& out) {
    return unary_out_kernel(self, out, trunc_kernel, trunc_scalar,
                            vecunary::VOp::Trunc, {},
                            !isIntegralType(self.dtype()));
}

static inline bool inplace_unary_vec_fast_pw(Tensor& self, vecunary::VOp op) {
    if (!self.is_contiguous() || !self.device().is_cpu() || !vecunary::vec_ready()) {
        return false;
    }
    const DType dt = self.dtype();
    if (dt != DType::Float32 && dt != DType::Float64) return false;
    const int64_t n = self.numel();
    if (n == 0) return true;
    if (dt == DType::Float32) {
        float* p = self.data_ptr<float>();
        if (n <= GRAIN_SIZE) {
            vecunary::run_f32(op, vecunary::VParams{}, p, p, 0, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                vecunary::run_f32(op, vecunary::VParams{}, p, p, b, e);
            });
        }
        return true;
    }
    double* p = self.data_ptr<double>();
    if (n <= GRAIN_SIZE) {
        vecunary::run_f64(op, vecunary::VParams{}, p, p, 0, n);
    } else {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            vecunary::run_f64(op, vecunary::VParams{}, p, p, b, e);
        });
    }
    return true;
}

Tensor& abs_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast_pw(self, vecunary::VOp::Abs)) return self;
    // The destination variant writes into the tensor itself, so the values
    // are computed where they belong instead of in a copy that is moved
    // over afterwards.
    tensorplay::detail::redispatch_abs_out_function(self, self);
    return self;
}

Tensor& neg_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast_pw(self, vecunary::VOp::Neg)) return self;
    tensorplay::detail::redispatch_neg_out_function(self, self);
    return self;
}

Tensor& sqrt_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast_pw(self, vecunary::VOp::Sqrt)) return self;
    tensorplay::detail::redispatch_sqrt_out_function(self, self);
    return self;
}

Tensor& rsqrt_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast_pw(self, vecunary::VOp::Rsqrt)) return self;
    tensorplay::detail::redispatch_rsqrt_out_function(self, self);
    return self;
}

TENSORPLAY_LIBRARY_IMPL(CPU, PointwiseKernels) {
    m.impl("abs", abs_kernel);
    m.impl("neg", neg_kernel);
    m.impl("square", square_kernel);
    m.impl("sign", sign_kernel);
    m.impl("floor", floor_kernel);
    m.impl("ceil", ceil_kernel);
    m.impl("round", round_kernel);
    m.impl("acos", acos_kernel);
    m.impl("acosh", acosh_kernel);
    m.impl("asin", asin_kernel);
    m.impl("asinh", asinh_kernel);
    m.impl("atan", atan_kernel);
    m.impl("atanh", atanh_kernel);
    m.impl("cos", cos_kernel);
    m.impl("cosh", cosh_kernel);
    m.impl("sin", sin_kernel);
    m.impl("sin.out", sin_out_cpu);
    m.impl("acos.out", acos_out_cpu);
    m.impl("acosh.out", acosh_out_cpu);
    m.impl("asin.out", asin_out_cpu);
    m.impl("asinh.out", asinh_out_cpu);
    m.impl("atan.out", atan_out_cpu);
    m.impl("atanh.out", atanh_out_cpu);
    m.impl("cos.out", cos_out_cpu);
    m.impl("cosh.out", cosh_out_cpu);
    m.impl("sinh.out", sinh_out_cpu);
    m.impl("tan.out", tan_out_cpu);
    m.impl("tanh.out", tanh_out_cpu);
    m.impl("abs.out", abs_out_cpu);
    m.impl("absolute.out", abs_out_cpu);
    m.impl("neg.out", neg_out_cpu);
    m.impl("sign.out", sign_out_cpu);
    m.impl("square.out", square_out_cpu);
    m.impl("floor.out", floor_out_cpu);
    m.impl("ceil.out", ceil_out_cpu);
    m.impl("round.out", round_out_cpu);
    m.impl("trunc.out", trunc_out_cpu);
    m.impl("frac.out", frac_out_cpu);
    m.impl("sinh", sinh_kernel);
    m.impl("tan", tan_kernel);
    m.impl("tanh", tanh_kernel);
    m.impl("frac", frac_kernel);
    m.impl("trunc", trunc_kernel);
    m.impl("sec", sec_kernel_impl);
    m.impl("csc", csc_kernel_impl);
    m.impl("cot", cot_kernel_impl);
    m.impl("tanhshrink", tanhshrink_kernel_impl);
    m.impl("squared_difference", squared_difference_kernel_impl);
    m.impl("abs_", abs_inplace_kernel);
    m.impl("neg_", neg_inplace_kernel);
    m.impl("sqrt_", sqrt_inplace_kernel);
    m.impl("rsqrt_", rsqrt_inplace_kernel);
}

} // namespace cpu
} // namespace tensorplay
