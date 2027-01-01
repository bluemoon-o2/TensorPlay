#include "backend/cpu/PointwiseKernelsCommon.h"
#include "cpu/VecUnaryPrimitives.h"

namespace tensorplay {
namespace cpu {

static Tensor relu_impl(const Tensor& self, const Tensor* destination);

Tensor relu_kernel(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 10);

    return relu_impl(self, nullptr);
}

// The destination-writing pair of relu: a judged destination is written by the
// same contiguous-float pass, so an out= call stops allocating a temporary and
// copying it over.
Tensor& relu_out_cpu(const Tensor& self, Tensor& out) {
    if (!isQuantizedType(self.dtype()) &&
        vecunary::vec_ready() && self.dtype() == DType::Float32 &&
        self.is_contiguous() && destination_writable(self, out, DType::Float32)) {
        relu_impl(self, &out);
        return out;
    }
    return write_out(out, relu_kernel(self));
}

static Tensor relu_impl(const Tensor& self, const Tensor* destination) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 10);

    // oneDNN eltwise rejected here (was: numel >= 4096): primitive
    // construction costs ~5us per call and measured *slower* than the native
    // kernels rather than oneDNN for ReLU.

    // Vectorized path for contiguous Float32 (see cpu/VecUnary.h).  The old
    // __AVX512F__/__AVX2__ blocks here were dead code: this TU compiles
    // without ISA flags, so dispatch goes through VecUnary's per-function
    // target attributes instead.  Non-AVX2 hosts fall through to the generic
    // kernel below.
    if (vecunary::vec_ready() && self.dtype() == DType::Float32 && self.is_contiguous()) {
        // A judged destination is written in place of a fresh tensor.
        Tensor result = destination != nullptr
            ? *destination
            : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
        const int64_t n = self.numel();
        const float* src = self.data_ptr<float>();
        float* dst = result.data_ptr<float>();
        if (n <= 32768) {
            vecunary::run_f32(vecunary::VOp::Relu, vecunary::VParams{}, src, dst, 0, n);
        } else {
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                vecunary::run_f32(vecunary::VOp::Relu, vecunary::VParams{}, src, dst, begin, end);
            });
        }
         return result;
    }

    return unary_op_kernel(self, [](auto x) {
        using T = decltype(x);
        if constexpr (std::is_unsigned_v<T>) {
            return x;
        } else {
            return x < static_cast<T>(0) ? static_cast<T>(0) : x;
        }
    }, vecunary::VOp::Relu, {}, destination);
}

Tensor& relu_inplace_kernel(Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::relu_inplace(self);

    // Keep OneDNN for out-of-place ReLU, but use the SIMD/scalar path here.
    // Vectorized path for contiguous Float32 (see cpu/VecUnary.h); the old
    // __AVX512F__/__AVX2__ blocks were dead code in this TU and the #else arm
    // was a serial full-tensor loop.  Non-AVX2 hosts fall through to the
    // parallel generic branch below.
    if (vecunary::vec_ready() && self.is_contiguous() &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        int64_t n = self.numel();
        if (self.dtype() == DType::Float32) {
            float* data = self.data_ptr<float>();
            if (n <= kUnaryGrain) {
                vecunary::run_f32(vecunary::VOp::Relu, vecunary::VParams{}, data, data, 0, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    vecunary::run_f32(vecunary::VOp::Relu, vecunary::VParams{}, data, data, begin, end);
                });
            }
        } else {
            double* data = self.data_ptr<double>();
            if (n <= kUnaryGrain) {
                vecunary::run_f64(vecunary::VOp::Relu, vecunary::VParams{}, data, data, 0, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    vecunary::run_f64(vecunary::VOp::Relu, vecunary::VParams{}, data, data, begin, end);
                });
            }
        }
         return self;
    }

    // Generic fallback
    int64_t n = self.numel();
    
    #define OP_CASE(ctype, name) \
    case DType::name: { \
        ctype* data = self.data_ptr<ctype>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
        for(int64_t i = begin; i < end; ++i) { \
            if constexpr (!std::is_unsigned_v<ctype>) { \
                data[i] = data[i] < static_cast<ctype>(0) ? static_cast<ctype>(0) : data[i]; \
            } \
        } \
        }); \
        break; \
    }

    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(OP_CASE)
        default: {
             // Debug info
             std::cerr << "Unsupported dtype: " << (int)self.dtype() << " for relu_inplace" << std::endl;
             TP_THROW(TypeError, "Unsupported dtype");
        }
    }
    #undef OP_CASE
    
    return self;
}

// Defined below; used by the public gelu entry points above them.
Tensor gelu_tanh_impl(const Tensor& self);
Tensor gelu_backward_impl(const Tensor& grad_output, const Tensor& self, const std::string& approximate);

// GELU's exact form: 0.5 * x * (1 + erf(x * M_SQRT1_2)).
static constexpr auto gelu_none_map = [](auto x) {
    using T = decltype(x);
    constexpr T kAlpha = static_cast<T>(0.70710678118654752440); // M_SQRT1_2
    return static_cast<T>(0.5) * x * (static_cast<T>(1) + std::erf(x * kAlpha));
};

Tensor gelu_kernel(const Tensor& self, const std::string& approximate) {
    reject_boolean_operand(self);
    if (isQuantizedType(self.dtype())) { TP_CHECK(approximate == "none" || approximate == "tanh", "GELU approximation must be none or tanh"); return quantized::activation(self, approximate == "tanh" ? 9 : 8); }

    // GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))); tanh approximation from
    if (approximate == "tanh") {
        return gelu_tanh_impl(self);
    } else if (approximate != "none") {
        TP_THROW(ValueError, "approximate argument must be either none or tanh, but got " + approximate);
    }
    return unary_float_op_kernel(self, gelu_none_map, vecunary::VOp::GeluNone);
}

Tensor gelu_backward_kernel(const Tensor& grad_output, const Tensor& self, const std::string& approximate) {
    return gelu_backward_impl(grad_output, self, approximate);
}

// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
static constexpr auto silu_map = [](auto x) {
    using T = decltype(x);
    return x / (static_cast<T>(1) + std::exp(-x));
};

// The hand-written body the two packed float widths keep.  `dst` is whatever
// buffer the caller already judged: the fresh one the allocating form made, or
// the destination an out call handed in.
static void silu_stub_body(const Tensor& self, Tensor& dst) {
    const int64_t n = self.numel();
    if (self.dtype() == DType::Float32) {
        const float* src = self.data_ptr<float>();
        float* out = dst.data_ptr<float>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
            silu_f32_stub(DeviceType::CPU, src + b, out + b, e - b);
        });
    } else {
        const double* src = self.data_ptr<double>();
        double* out = dst.data_ptr<double>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
            silu_f64_stub(DeviceType::CPU, src + b, out + b, e - b);
        });
    }
}

static bool silu_keeps_stub(const Tensor& self) {
    const DType dt = self.dtype();
    if (dt == DType::Float32 && vecunary::vec_ready()) {
        // VecUnary's inline AVX-512/AVX2/NEON VOp::Silu uses range-checked fast
        // exp + 1-NR reciprocal, beating the SLEEF-backed stub by 5-10x on AVX-512.
        return false;
    }
    return self.is_contiguous() &&
           (dt == DType::Float32 || dt == DType::Float64);
}

Tensor silu_kernel(const Tensor& self) {
    reject_boolean_operand(self);
    if (silu_keeps_stub(self)) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()), self.dtype(),
            self.device());
        silu_stub_body(self, result);
        return result;
    }
    return unary_float_op_kernel(self, silu_map, vecunary::VOp::Silu);
}

Tensor& silu_out_cpu(const Tensor& self, Tensor& out) {
    const DType want =
        isIntegralType(self.dtype()) ? DType::Float32 : self.dtype();
    // The stub walks both buffers in element order, so the destination has to be
    // packed and free of any overlap with the operand it reads.
    if (silu_keeps_stub(self) &&
        destination_takes_flat(out, self.device(), want,
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        silu_stub_body(self, out);
        return out;
    }
    return unary_float_out_kernel(self, out, silu_kernel, silu_map,
                                  vecunary::VOp::Silu);
}

// Fused gated activation primitives.  These belong with the existing SiLU
// native/GatedLinearUnit.cpp rather than introducing an LLM-specific kernel
// bucket.  The packed form follows the decoder convention [gate | up].
namespace {

inline void check_silu_mul_inputs(const Tensor& gate, const Tensor& up,
                                  const char* op) {
    if (gate.device() != up.device()) {
        TP_THROW(DeviceMismatchError, op,
                 ": gate and up must be on the same device");
    }
    if (gate.shape() != up.shape()) {
        TP_THROW(RuntimeError, op, ": gate and up must have the same shape");
    }
    if (gate.dtype() != up.dtype()) {
        TP_THROW(RuntimeError, op, ": gate and up must have the same dtype");
    }
    if (!isFloatingType(gate.dtype())) {
        TP_THROW(NotImplementedError, op,
                 ": only floating point dtypes are supported");
    }
}

template <typename T, typename Acc>
void silu_mul_loop(const T* gate, const T* up, T* output, int64_t n) {
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const Acc x = static_cast<Acc>(gate[i]);
            const Acc y = static_cast<Acc>(up[i]);
            const Acc sigmoid = Acc(1) / (Acc(1) + std::exp(-x));
            output[i] = static_cast<T>(x * sigmoid * y);
        }
    });
}

template <typename T, typename Acc>
void silu_and_mul_loop(const T* input, T* output, int64_t n,
                       int64_t half_width) {
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t row = i / half_width;
            const int64_t col = i - row * half_width;
            const int64_t base = row * (2 * half_width);
            const Acc gate = static_cast<Acc>(input[base + col]);
            const Acc up = static_cast<Acc>(input[base + half_width + col]);
            const Acc sigmoid = Acc(1) / (Acc(1) + std::exp(-gate));
            output[i] = static_cast<T>(gate * sigmoid * up);
        }
    });
}

template <typename T>
Tensor silu_mul_typed(const Tensor& gate, const Tensor& up) {
    Tensor gate_c = gate.is_contiguous() ? gate : gate.contiguous();
    Tensor up_c = up.is_contiguous() ? up : up.contiguous();
    Tensor output = Tensor::empty(
        static_cast<std::vector<int64_t>>(gate_c.shape()), gate_c.dtype(),
        gate_c.device());
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    silu_mul_loop<T, Acc>(gate_c.data_ptr<T>(), up_c.data_ptr<T>(),
                          output.data_ptr<T>(), gate_c.numel());
    return output;
}

template <typename T>
Tensor silu_and_mul_typed(const Tensor& input) {
    Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    std::vector<int64_t> output_shape =
        static_cast<std::vector<int64_t>>(input_c.shape());
    const int64_t packed_width = output_shape.back();
    output_shape.back() = packed_width / 2;
    Tensor output = Tensor::empty(output_shape, input_c.dtype(),
                                  input_c.device());
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    silu_and_mul_loop<T, Acc>(input_c.data_ptr<T>(), output.data_ptr<T>(),
                              input_c.numel() / 2, packed_width / 2);
    return output;
}

// y = silu(gate) * up, so the two branch gradients are
// d/dgate = grad * up * silu'(gate) and d/dup = grad * silu(gate), with
// silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x))).
template <typename T, typename Acc>
void silu_mul_backward_loop(const T* grad, const T* gate, const T* up,
                            T* gate_grad, T* up_grad, int64_t n) {
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const Acc g = static_cast<Acc>(gate[i]);
            const Acc u = static_cast<Acc>(up[i]);
            const Acc dy = static_cast<Acc>(grad[i]);
            const Acc sigmoid = Acc(1) / (Acc(1) + std::exp(-g));
            const Acc silu = g * sigmoid;
            gate_grad[i] = static_cast<T>(
                dy * u * sigmoid * (Acc(1) + g * (Acc(1) - sigmoid)));
            up_grad[i] = static_cast<T>(dy * silu);
        }
    });
}

template <typename T>
std::tuple<Tensor, Tensor> silu_mul_backward_typed(const Tensor& grad,
                                                   const Tensor& gate,
                                                   const Tensor& up) {
    Tensor grad_c = grad.is_contiguous() ? grad : grad.contiguous();
    Tensor gate_c = gate.is_contiguous() ? gate : gate.contiguous();
    Tensor up_c = up.is_contiguous() ? up : up.contiguous();
    Tensor gate_grad = Tensor::empty(
        static_cast<std::vector<int64_t>>(gate_c.shape()), gate_c.dtype(),
        gate_c.device());
    Tensor up_grad = Tensor::empty(
        static_cast<std::vector<int64_t>>(up_c.shape()), up_c.dtype(),
        up_c.device());
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    silu_mul_backward_loop<T, Acc>(
        grad_c.data_ptr<T>(), gate_c.data_ptr<T>(), up_c.data_ptr<T>(),
        gate_grad.data_ptr<T>(), up_grad.data_ptr<T>(), gate_c.numel());
    return {gate_grad, up_grad};
}

template <typename T, typename Acc>
void silu_and_mul_backward_loop(const T* grad, const T* input, T* grad_input,
                                int64_t n, int64_t half_width) {
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t row = i / half_width;
            const int64_t col = i - row * half_width;
            const int64_t base = row * (2 * half_width);
            const Acc g = static_cast<Acc>(input[base + col]);
            const Acc u = static_cast<Acc>(input[base + half_width + col]);
            const Acc dy = static_cast<Acc>(grad[i]);
            const Acc sigmoid = Acc(1) / (Acc(1) + std::exp(-g));
            const Acc silu = g * sigmoid;
            grad_input[base + col] = static_cast<T>(
                dy * u * sigmoid * (Acc(1) + g * (Acc(1) - sigmoid)));
            grad_input[base + half_width + col] =
                static_cast<T>(dy * silu);
        }
    });
}

template <typename T>
Tensor silu_and_mul_backward_typed(const Tensor& grad, const Tensor& input) {
    Tensor grad_c = grad.is_contiguous() ? grad : grad.contiguous();
    Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor grad_input = Tensor::empty(
        static_cast<std::vector<int64_t>>(input_c.shape()), input_c.dtype(),
        input_c.device());
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    silu_and_mul_backward_loop<T, Acc>(
        grad_c.data_ptr<T>(), input_c.data_ptr<T>(),
        grad_input.data_ptr<T>(), grad_c.numel(),
        input_c.size(-1) / 2);
    return grad_input;
}

inline void check_silu_mul_grad(const Tensor& grad, const Tensor& gate,
                                const Tensor& up, const char* op) {
    check_silu_mul_inputs(gate, up, op);
    if (grad.device() != gate.device() || grad.dtype() != gate.dtype() ||
        grad.shape() != gate.shape()) {
        TP_THROW(RuntimeError, op,
                 ": grad must match gate in shape, dtype, and device");
    }
}

inline void check_silu_and_mul_grad(const Tensor& grad, const Tensor& input,
                                    const char* op) {
    if (grad.device() != input.device() || grad.dtype() != input.dtype()) {
        TP_THROW(RuntimeError, op,
                 ": grad must match input in dtype and device");
    }
    if (grad.dim() != input.dim()) {
        TP_THROW(RuntimeError, op, ": grad must match the input rank");
    }
    for (int64_t d = 0; d + 1 < input.dim(); ++d) {
        if (grad.size(d) != input.size(d)) {
            TP_THROW(RuntimeError, op, ": grad shape mismatch");
        }
    }
    if (grad.size(-1) * 2 != input.size(-1)) {
        TP_THROW(RuntimeError, op, ": grad must hold half the packed width");
    }
}

} // namespace

Tensor silu_mul_cpu(const Tensor& gate, const Tensor& up) {
    check_silu_mul_inputs(gate, up, "silu_mul");
    switch (gate.dtype()) {
        case DType::Float32:
            return silu_mul_typed<float>(gate, up);
        case DType::Float64:
            return silu_mul_typed<double>(gate, up);
        case DType::Float16:
            return silu_mul_typed<Half>(gate, up);
        case DType::BFloat16:
            return silu_mul_typed<BFloat16>(gate, up);
        default:
            TP_THROW(NotImplementedError, "silu_mul: unsupported dtype");
    }
}

Tensor fused_swiglu_cpu(const Tensor& gate, const Tensor& up) {
    return silu_mul_cpu(gate, up);
}

Tensor silu_and_mul_cpu(const Tensor& input) {
    if (input.dim() < 1) {
        TP_THROW(RuntimeError,
                 "silu_and_mul: input must have at least one dimension");
    }
    const int64_t width = input.size(-1);
    if ((width & 1) != 0) {
        TP_THROW(RuntimeError,
                 "silu_and_mul: the packed last dimension must be even");
    }
    if (!isFloatingType(input.dtype())) {
        TP_THROW(NotImplementedError,
                 "silu_and_mul: only floating point dtypes are supported");
    }
    switch (input.dtype()) {
        case DType::Float32:
            return silu_and_mul_typed<float>(input);
        case DType::Float64:
            return silu_and_mul_typed<double>(input);
        case DType::Float16:
            return silu_and_mul_typed<Half>(input);
        case DType::BFloat16:
            return silu_and_mul_typed<BFloat16>(input);
        default:
            TP_THROW(NotImplementedError, "silu_and_mul: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> silu_mul_backward_cpu(const Tensor& grad,
                                                 const Tensor& gate,
                                                 const Tensor& up) {
    check_silu_mul_grad(grad, gate, up, "silu_mul_backward");
    switch (gate.dtype()) {
        case DType::Float32:
            return silu_mul_backward_typed<float>(grad, gate, up);
        case DType::Float64:
            return silu_mul_backward_typed<double>(grad, gate, up);
        case DType::Float16:
            return silu_mul_backward_typed<Half>(grad, gate, up);
        case DType::BFloat16:
            return silu_mul_backward_typed<BFloat16>(grad, gate, up);
        default:
            TP_THROW(NotImplementedError,
                     "silu_mul_backward: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> fused_swiglu_backward_cpu(const Tensor& grad,
                                                     const Tensor& gate,
                                                     const Tensor& up) {
    return silu_mul_backward_cpu(grad, gate, up);
}

Tensor silu_and_mul_backward_cpu(const Tensor& grad, const Tensor& input) {
    check_silu_and_mul_grad(grad, input, "silu_and_mul_backward");
    switch (input.dtype()) {
        case DType::Float32:
            return silu_and_mul_backward_typed<float>(grad, input);
        case DType::Float64:
            return silu_and_mul_backward_typed<double>(grad, input);
        case DType::Float16:
            return silu_and_mul_backward_typed<Half>(grad, input);
        case DType::BFloat16:
            return silu_and_mul_backward_typed<BFloat16>(grad, input);
        default:
            TP_THROW(NotImplementedError,
                     "silu_and_mul_backward: unsupported dtype");
    }
}


// Each backward map is written once, as a functor over the element's own width,
// and both spellings run it: the allocating one evaluates it in the widening
// math type the lanes use, and the destination-writing one lets the iterator
// hand it the elements at the width the answer comes in.
static inline float gelu_none_scalar(float x) {
    constexpr float kAlpha = 0.70710678118654752440f; // M_SQRT1_2
    return x * 0.5f * (1.0f + std::erf(x * kAlpha));
}
static inline float gelu_tanh_scalar(float x) {
    constexpr float kBeta = 1.41421356237309504880f * 1.12837916709551257390f * 0.5f; // M_SQRT2 * M_2_SQRTPI * 0.5
    constexpr float kKappa = 0.044715f;
    float x_cube = x * x * x;
    float inner = kBeta * (x + kKappa * x_cube);
    return 0.5f * x * (1.0f + std::tanh(inner));
}
static inline float gelu_backward_none_scalar(float dy, float x) {
    //   kAlpha = M_SQRT1_2; kBeta = M_2_SQRTPI * M_SQRT1_2 * 0.5
    //   cdf = 0.5*(1+erf(x*kAlpha)); pdf = kBeta*exp(-x*x*0.5); return dy*(cdf + x*pdf);
    constexpr float kAlpha = 0.70710678118654752440f;
    constexpr float kBeta = 1.12837916709551257390f * 0.70710678118654752440f * 0.5f;
    float cdf = 0.5f * (1.0f + std::erf(x * kAlpha));
    float pdf = kBeta * std::exp(x * x * -0.5f);
    return dy * (cdf + x * pdf);
}
static inline double gelu_tanh_scalar(double x) {
    constexpr double kBeta = 1.41421356237309504880 * 1.12837916709551257390 * 0.5;
    constexpr double kKappa = 0.044715;
    double inner = kBeta * (x + kKappa * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(inner));
}
static inline double gelu_backward_none_scalar(double dy, double x) {
    constexpr double kAlpha = 0.70710678118654752440;
    constexpr double kBeta = 1.12837916709551257390 * 0.70710678118654752440 * 0.5;
    double cdf = 0.5 * (1.0 + std::erf(x * kAlpha));
    double pdf = kBeta * std::exp(x * x * -0.5);
    return dy * (cdf + x * pdf);
}
static inline double gelu_backward_tanh_scalar(double dy, double x) {
    constexpr double kBeta = 1.41421356237309504880 * 1.12837916709551257390 * 0.5;
    constexpr double kKappa = 0.044715;
    double x_sq = x * x;
    double inner = kBeta * (x + kKappa * x_sq * x);
    double tanh_inner = std::tanh(inner);
    double right_derivative =
        0.5 * x * (1.0 - tanh_inner * tanh_inner) * kBeta * (1.0 + 3.0 * kKappa * x_sq);
    return dy * (0.5 * (1.0 + tanh_inner) + right_derivative);
}
static inline float gelu_backward_tanh_scalar(float dy, float x) {
    constexpr float kBeta = 1.41421356237309504880f * 1.12837916709551257390f * 0.5f;
    constexpr float kKappa = 0.044715f;
    float x_sq = x * x;
    float x_cube = x_sq * x;
    float inner = kBeta * (x + kKappa * x_cube);
    float tanh_inner = std::tanh(inner);
    float left = 0.5f * x;
    float right = 1.0f + tanh_inner;
    float left_derivative = 0.5f * right;
    float tanh_derivative = 1.0f - tanh_inner * tanh_inner;
    float inner_derivative = kBeta * (1.0f + 3.0f * kKappa * x_sq);
    float right_derivative = left * tanh_derivative * inner_derivative;
    return dy * (left_derivative + right_derivative);
}

// The gradient of either GELU approximation: the forward's own derivative times
// the incoming gradient.  Both spellings of gelu_backward run one of these.
struct GeluBackwardNone {
    template <typename T>
    inline T operator()(T dy, T x) const {
        using M = activation_math_t<T>;
        return static_cast<T>(gelu_backward_none_scalar(static_cast<M>(dy),
                                                        static_cast<M>(x)));
    }
};

struct GeluBackwardTanh {
    template <typename T>
    inline T operator()(T dy, T x) const {
        using M = activation_math_t<T>;
        return static_cast<T>(gelu_backward_tanh_scalar(static_cast<M>(dy),
                                                        static_cast<M>(x)));
    }
};

// The tanh approximation of GELU, evaluated in the widening math type the
// vector lanes use.
static constexpr auto gelu_tanh_map = [](auto x) {
    using T = decltype(x);
    return static_cast<T>(gelu_tanh_scalar(static_cast<activation_math_t<T>>(x)));
};

Tensor gelu_tanh_impl(const Tensor& self) {
    return unary_float_op_kernel(self, gelu_tanh_map, vecunary::VOp::GeluTanh);
}

// The destination-writing pair of gelu: whichever approximation the caller
// asked for, the same map is what the allocating kernel runs.
Tensor& gelu_out_cpu(const Tensor& self, const std::string& approximate,
                     Tensor& out) {
    const std::string approx = approximate;
    auto allocating = [approx](const Tensor& v) { return gelu_kernel(v, approx); };
    if (approximate == "none") {
        return unary_float_out_kernel(self, out, allocating, gelu_none_map,
                                      vecunary::VOp::GeluNone);
    }
    if (approximate == "tanh") {
        return unary_float_out_kernel(self, out, allocating, gelu_tanh_map,
                                      vecunary::VOp::GeluTanh);
    }
    return write_out(out, allocating(self));
}

#if defined(__x86_64__) || defined(_M_X64)
namespace {

// Exact GELU derivative on 8 float lanes, reusing a single exp(-0.5*x^2)
// for both erf(x / sqrt(2)) and pdf = kBeta * exp(-0.5*x^2).
TP_TARGET_AVX2_FMA_INLINE
inline __m256 gelu_bwd_none_vec_f32(__m256 dy, __m256 x) {
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 kAlpha = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 kBeta = _mm256_set1_ps(0.39894228040143267794f);
    const __m256 kP = _mm256_set1_ps(0.3275911f);
    const __m256 kExpFloor = _mm256_set1_ps(-87.33654475055310f);

    const __m256 z = _mm256_mul_ps(x, kAlpha);
    const __m256 abs_z = _mm256_andnot_ps(signbit, z);
    const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(kP, abs_z, one));
    __m256 p = _mm256_set1_ps(1.061405429f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);

    const __m256 arg = _mm256_mul_ps(_mm256_mul_ps(x, x), _mm256_set1_ps(-0.5f));
    const __m256 raw_decay =
        vecunary::v_exp_f32_fast(_mm256_max_ps(kExpFloor, arg));
    // Zero lanes strictly below the underflow floor while preserving NaN.
    const __m256 decay =
        _mm256_and_ps(raw_decay, _mm256_cmp_ps(arg, kExpFloor, _CMP_NLE_UQ));
    const __m256 erf_abs = _mm256_fnmadd_ps(p, decay, one);
    const __m256 erf_z = _mm256_or_ps(_mm256_and_ps(signbit, z), erf_abs);
    const __m256 cdf = _mm256_mul_ps(half, _mm256_add_ps(one, erf_z));
    const __m256 pdf = _mm256_mul_ps(kBeta, decay);
    return _mm256_mul_ps(dy, _mm256_fmadd_ps(x, pdf, cdf));
}

// Tanh-approximated GELU derivative on 8 float lanes using inline v_tanh_f32.
TP_TARGET_AVX2_FMA_INLINE
inline __m256 gelu_bwd_tanh_vec_f32(__m256 dy, __m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 kBeta = _mm256_set1_ps(0.79788456080286535588f);
    const __m256 kKappa = _mm256_set1_ps(0.044715f);
    const __m256 kThreeKappa = _mm256_set1_ps(3.0f * 0.044715f);

    const __m256 x_sq = _mm256_mul_ps(x, x);
    const __m256 inner =
        _mm256_mul_ps(_mm256_mul_ps(kBeta, x), _mm256_fmadd_ps(kKappa, x_sq, one));
    const __m256 tanh_inner = vecunary::v_tanh_f32(inner);
    const __m256 left_deriv = _mm256_mul_ps(half, _mm256_add_ps(one, tanh_inner));
    const __m256 tanh_deriv = _mm256_fnmadd_ps(tanh_inner, tanh_inner, one);
    const __m256 inner_deriv =
        _mm256_mul_ps(kBeta, _mm256_fmadd_ps(kThreeKappa, x_sq, one));
    const __m256 right_deriv =
        _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(half, x), tanh_deriv), inner_deriv);
    return _mm256_mul_ps(dy, _mm256_add_ps(left_deriv, right_deriv));
}

template <bool TanhMode, bool GradScalar>
TP_TARGET_AVX2_FMA
void gelu_bwd_f32_avx2(const float* dy, const float* x, float* dst, int64_t n) {
    const __m256 g0 = GradScalar ? _mm256_set1_ps(dy[0]) : _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 dy0 = GradScalar ? g0 : _mm256_loadu_ps(dy + i);
        const __m256 dy1 = GradScalar ? g0 : _mm256_loadu_ps(dy + i + 8);
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);
        if constexpr (TanhMode) {
            _mm256_storeu_ps(dst + i,     gelu_bwd_tanh_vec_f32(dy0, x0));
            _mm256_storeu_ps(dst + i + 8, gelu_bwd_tanh_vec_f32(dy1, x1));
        } else {
            _mm256_storeu_ps(dst + i,     gelu_bwd_none_vec_f32(dy0, x0));
            _mm256_storeu_ps(dst + i + 8, gelu_bwd_none_vec_f32(dy1, x1));
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 dy0 = GradScalar ? g0 : _mm256_loadu_ps(dy + i);
        const __m256 x0 = _mm256_loadu_ps(x + i);
        if constexpr (TanhMode) {
            _mm256_storeu_ps(dst + i, gelu_bwd_tanh_vec_f32(dy0, x0));
        } else {
            _mm256_storeu_ps(dst + i, gelu_bwd_none_vec_f32(dy0, x0));
        }
    }
    const float gs = GradScalar ? dy[0] : 0.0f;
    for (; i < n; ++i) {
        const float g = GradScalar ? gs : dy[i];
        dst[i] = TanhMode ? gelu_backward_tanh_scalar(g, x[i])
                          : gelu_backward_none_scalar(g, x[i]);
    }
}

template <bool TanhMode, bool GradScalar>
TP_TARGET_AVX2_FMA
void gelu_bwd_f64_avx2(const double* dy, const double* x, double* dst, int64_t n) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d g0 = GradScalar ? _mm256_set1_pd(dy[0]) : _mm256_setzero_pd();
    int64_t i = 0;
    if constexpr (!TanhMode) {
        const __m256d kAlpha = _mm256_set1_pd(0.70710678118654752440);
        const __m256d kBeta = _mm256_set1_pd(0.39894228040143267794);
        const __m256d neg_half = _mm256_set1_pd(-0.5);
        for (; i + 4 <= n; i += 4) {
            const __m256d dy0 = GradScalar ? g0 : _mm256_loadu_pd(dy + i);
            const __m256d x0 = _mm256_loadu_pd(x + i);
            const __m256d cdf =
                _mm256_mul_pd(half, _mm256_add_pd(one, tpsleef::erf(_mm256_mul_pd(x0, kAlpha))));
            const __m256d pdf =
                _mm256_mul_pd(kBeta, vecunary::v_exp_f64(_mm256_mul_pd(_mm256_mul_pd(x0, x0), neg_half)));
            _mm256_storeu_pd(dst + i, _mm256_mul_pd(dy0, _mm256_fmadd_pd(x0, pdf, cdf)));
        }
    } else {
        const __m256d kBeta = _mm256_set1_pd(0.79788456080286535588);
        const __m256d kKappa = _mm256_set1_pd(0.044715);
        const __m256d kThreeKappa = _mm256_set1_pd(3.0 * 0.044715);
        for (; i + 4 <= n; i += 4) {
            const __m256d dy0 = GradScalar ? g0 : _mm256_loadu_pd(dy + i);
            const __m256d x0 = _mm256_loadu_pd(x + i);
            const __m256d x_sq = _mm256_mul_pd(x0, x0);
            const __m256d inner =
                _mm256_mul_pd(_mm256_mul_pd(kBeta, x0), _mm256_fmadd_pd(kKappa, x_sq, one));
            const __m256d th = vecunary::v_tanh_f64(inner);
            const __m256d left_d = _mm256_mul_pd(half, _mm256_add_pd(one, th));
            const __m256d th_d = _mm256_fnmadd_pd(th, th, one);
            const __m256d in_d = _mm256_mul_pd(kBeta, _mm256_fmadd_pd(kThreeKappa, x_sq, one));
            const __m256d right_d = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(half, x0), th_d), in_d);
            _mm256_storeu_pd(dst + i, _mm256_mul_pd(dy0, _mm256_add_pd(left_d, right_d)));
        }
    }
    const double gs = GradScalar ? dy[0] : 0.0;
    for (; i < n; ++i) {
        const double g = GradScalar ? gs : dy[i];
        dst[i] = TanhMode ? gelu_backward_tanh_scalar(g, x[i])
                          : gelu_backward_none_scalar(g, x[i]);
    }
}

template <bool TanhMode, bool GradScalar>
TP_TARGET_AVX2_FMA
void gelu_bwd_bf16_avx2(const uint16_t* dy, const uint16_t* x, uint16_t* dst, int64_t n) {
    const float gs = GradScalar ? vecreduced::widen_bf16_one(dy[0]) : 0.0f;
    const __m256 g0 = _mm256_set1_ps(gs);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 dy0 = GradScalar ? g0 : vecreduced::widen_bf16_8(dy + i);
        const __m256 x0 = vecreduced::widen_bf16_8(x + i);
        const __m256 r = TanhMode ? gelu_bwd_tanh_vec_f32(dy0, x0)
                                  : gelu_bwd_none_vec_f32(dy0, x0);
        vecreduced::store_bf16_8(dst + i, r);
    }
    for (; i < n; ++i) {
        const float g = GradScalar ? gs : vecreduced::widen_bf16_one(dy[i]);
        const float xv = vecreduced::widen_bf16_one(x[i]);
        dst[i] = vecreduced::narrow_bf16_one(
            TanhMode ? gelu_backward_tanh_scalar(g, xv)
                     : gelu_backward_none_scalar(g, xv));
    }
}

template <bool TanhMode, bool GradScalar>
TP_TARGET_AVX2_FMA_F16C
void gelu_bwd_f16_avx2(const uint16_t* dy, const uint16_t* x, uint16_t* dst, int64_t n) {
    const float gs = GradScalar ? vecreduced::widen_one(dy[0]) : 0.0f;
    const __m256 g0 = _mm256_set1_ps(gs);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 dy0 = GradScalar ? g0 : vecreduced::widen8(dy + i);
        const __m256 x0 = vecreduced::widen8(x + i);
        const __m256 r = TanhMode ? gelu_bwd_tanh_vec_f32(dy0, x0)
                                  : gelu_bwd_none_vec_f32(dy0, x0);
        vecreduced::lay_f16_8<false>(dst + i, r);
    }
    for (; i < n; ++i) {
        const float g = GradScalar ? gs : vecreduced::widen_one(dy[i]);
        const float xv = vecreduced::widen_one(x[i]);
        dst[i] = vecreduced::narrow_one(
            TanhMode ? gelu_backward_tanh_scalar(g, xv)
                     : gelu_backward_none_scalar(g, xv));
    }
}

template <bool TanhMode>
Tensor gelu_bwd_vec_dispatch(const Tensor& grad_output, const Tensor& self) {
    const DType dt = grad_output.dtype();
    const int64_t n = grad_output.numel();
    Tensor result = Tensor::empty(
        static_cast<std::vector<int64_t>>(grad_output.shape()), dt, grad_output.device());
    if (n == 0) return result;
    const bool grad_scalar = is_zero_stride_scalar(grad_output);
    Tensor g_c = grad_scalar ? grad_output : grad_output.contiguous();
    Tensor x_c = self.contiguous();
    if (dt == DType::Float32) {
        const float* gp = g_c.data_ptr<float>();
        const float* xp = x_c.data_ptr<float>();
        float* dp = result.data_ptr<float>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
            if (grad_scalar) {
                gelu_bwd_f32_avx2<TanhMode, true>(gp, xp + begin, dp + begin, end - begin);
            } else {
                gelu_bwd_f32_avx2<TanhMode, false>(gp + begin, xp + begin, dp + begin, end - begin);
            }
        });
    } else if (dt == DType::Float64) {
        const double* gp = g_c.data_ptr<double>();
        const double* xp = x_c.data_ptr<double>();
        double* dp = result.data_ptr<double>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
            if (grad_scalar) {
                gelu_bwd_f64_avx2<TanhMode, true>(gp, xp + begin, dp + begin, end - begin);
            } else {
                gelu_bwd_f64_avx2<TanhMode, false>(gp + begin, xp + begin, dp + begin, end - begin);
            }
        });
    } else if (dt == DType::BFloat16) {
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(g_c.data_ptr<BFloat16>());
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_c.data_ptr<BFloat16>());
        uint16_t* dp = reinterpret_cast<uint16_t*>(result.data_ptr<BFloat16>());
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
            if (grad_scalar) {
                gelu_bwd_bf16_avx2<TanhMode, true>(gp, xp + begin, dp + begin, end - begin);
            } else {
                gelu_bwd_bf16_avx2<TanhMode, false>(gp + begin, xp + begin, dp + begin, end - begin);
            }
        });
    } else {
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(g_c.data_ptr<Half>());
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_c.data_ptr<Half>());
        uint16_t* dp = reinterpret_cast<uint16_t*>(result.data_ptr<Half>());
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
            if (grad_scalar) {
                gelu_bwd_f16_avx2<TanhMode, true>(gp, xp + begin, dp + begin, end - begin);
            } else {
                gelu_bwd_f16_avx2<TanhMode, false>(gp + begin, xp + begin, dp + begin, end - begin);
            }
        });
    }
    return result;
}

} // namespace
#endif

Tensor gelu_backward_impl(const Tensor& grad_output, const Tensor& self, const std::string& approximate) {
    const bool is_none = (approximate == "none");
    const bool is_tanh = (approximate == "tanh");
    if (!is_none && !is_tanh) {
        TP_THROW(ValueError, "approximate argument must be either none or tanh, but got " + approximate);
    }
#if defined(__x86_64__) || defined(_M_X64)
    const DType dt = grad_output.dtype();
    const bool vec_dt =
        (dt == DType::Float32 || dt == DType::Float64 || dt == DType::BFloat16 ||
         (dt == DType::Float16 && vecreduced::f16c_available()));
    if (vec_dt && self.dtype() == dt && grad_output.numel() == self.numel() &&
        vecunary::avx2_available() && vecunary::fma_available()) {
        return is_none ? gelu_bwd_vec_dispatch<false>(grad_output, self)
                       : gelu_bwd_vec_dispatch<true>(grad_output, self);
    }
#endif
    if (is_none) {
        return activation_backward_kernel(grad_output, self, GeluBackwardNone{});
    }
    return activation_backward_kernel(grad_output, self, GeluBackwardTanh{});
}

// The destination-writing pair of gelu_backward: the approximation chooses the
// derivative, and the gradient lands in the caller's own tensor.
Tensor& gelu_backward_grad_input_cpu(const Tensor& grad_output, const Tensor& self,
                                     const std::string& approximate,
                                     Tensor& grad_input) {
    const std::string approx = approximate;
    const auto allocating = [approx](const Tensor& g, const Tensor& s) {
        return gelu_backward_impl(g, s, approx);
    };
    if (approximate == "none") {
        return activation_backward_out_kernel(grad_output, self, grad_input,
                                              "gelu_backward", allocating,
                                              GeluBackwardNone{}, /*refuse_a_cast=*/true);
    }
    if (approximate == "tanh") {
        return activation_backward_out_kernel(grad_output, self, grad_input,
                                              "gelu_backward", allocating,
                                              GeluBackwardTanh{}, /*refuse_a_cast=*/true);
    }
    // An approximation neither spelling knows is refused by the allocating map.
    return write_backward_out("gelu_backward", allocating(grad_output, self),
                              grad_input, /*refuse_a_cast=*/true);
}

// Every element outside [min, max] is pulled to the nearer bound; inside it the
// operand passes through.  The bounds are read back through the element's own
// width, as the vector lanes hold them.
struct HardtanhAt {
    double lo;
    double hi;

    template <typename T>
    inline T operator()(T x) const {
        const T low = static_cast<T>(lo);
        const T high = static_cast<T>(hi);
        return x < low ? low : (x > high ? high : x);
    }
};

Tensor hardtanh_kernel_impl(const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    reject_boolean_operand(self);
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 7, min_val.toDouble(), max_val.toDouble());

    vecunary::VParams prm;
    prm.p0 = min_val.toDouble();
    prm.p1 = max_val.toDouble();
    return unary_float_op_kernel(self, HardtanhAt{min_val.toDouble(), max_val.toDouble()},
                                 vecunary::VOp::Hardtanh, prm);
}

Tensor& hardtanh_out_cpu(const Tensor& self, const Scalar& min_val,
                         const Scalar& max_val, Tensor& out) {
    const double lo = min_val.toDouble();
    const double hi = max_val.toDouble();
    // A packet is clamped within its own grid: the bounds only narrow the codes
    // the packet already carries, so the answer is a packet drawn at the input's
    // scale and offset rather than a fill of whatever grid the destination was
    // made with.  Bringing that answer over replaces the destination.
    if (isQuantizedType(self.dtype())) {
        out = quantized::activation(self, 7, lo, hi);
        return out;
    }
    vecunary::VParams prm;
    prm.p0 = lo;
    prm.p1 = hi;
    return unary_float_out_kernel(
        self, out, [lo, hi](const Tensor& v) {
            return hardtanh_kernel_impl(v, Scalar(lo), Scalar(hi));
        },
        HardtanhAt{lo, hi}, vecunary::VOp::Hardtanh, prm);
}

// Inside the bounds the gradient passes through; at or beyond either bound the
// forward stopped moving, so nothing of it reaches back.  The bounds are compared
// at the wider of the two, as the scalar form does.
struct HardtanhBackwardAt {
    double lo;
    double hi;

    template <typename T>
    inline T operator()(T dy, T x) const {
        using M = activation_math_t<T>;
        const M g = static_cast<M>(dy);
        const M v = static_cast<M>(x);
        return static_cast<T>(v <= lo || v >= hi ? M(0) : g);
    }
};

#if defined(__x86_64__) || defined(_M_X64)
namespace {
template <bool GradScalar>
TP_TARGET_AVX2
void hardtanh_bwd_f32_avx2(const float* dy, const float* x, float* dst, int64_t n,
                           float lo, float hi) {
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vhi = _mm256_set1_ps(hi);
    const __m256 g0 = GradScalar ? _mm256_set1_ps(dy[0]) : _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);
        const __m256 x2 = _mm256_loadu_ps(x + i + 16);
        const __m256 x3 = _mm256_loadu_ps(x + i + 24);
        const __m256 m0 = _mm256_or_ps(_mm256_cmp_ps(x0, vlo, _CMP_LE_OQ), _mm256_cmp_ps(x0, vhi, _CMP_GE_OQ));
        const __m256 m1 = _mm256_or_ps(_mm256_cmp_ps(x1, vlo, _CMP_LE_OQ), _mm256_cmp_ps(x1, vhi, _CMP_GE_OQ));
        const __m256 m2 = _mm256_or_ps(_mm256_cmp_ps(x2, vlo, _CMP_LE_OQ), _mm256_cmp_ps(x2, vhi, _CMP_GE_OQ));
        const __m256 m3 = _mm256_or_ps(_mm256_cmp_ps(x3, vlo, _CMP_LE_OQ), _mm256_cmp_ps(x3, vhi, _CMP_GE_OQ));
        _mm256_storeu_ps(dst + i,      _mm256_andnot_ps(m0, GradScalar ? g0 : _mm256_loadu_ps(dy + i)));
        _mm256_storeu_ps(dst + i + 8,  _mm256_andnot_ps(m1, GradScalar ? g0 : _mm256_loadu_ps(dy + i + 8)));
        _mm256_storeu_ps(dst + i + 16, _mm256_andnot_ps(m2, GradScalar ? g0 : _mm256_loadu_ps(dy + i + 16)));
        _mm256_storeu_ps(dst + i + 24, _mm256_andnot_ps(m3, GradScalar ? g0 : _mm256_loadu_ps(dy + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 m0 = _mm256_or_ps(_mm256_cmp_ps(x0, vlo, _CMP_LE_OQ), _mm256_cmp_ps(x0, vhi, _CMP_GE_OQ));
        _mm256_storeu_ps(dst + i, _mm256_andnot_ps(m0, GradScalar ? g0 : _mm256_loadu_ps(dy + i)));
    }
    const float gs = GradScalar ? dy[0] : 0.0f;
    for (; i < n; ++i) {
        dst[i] = (x[i] <= lo || x[i] >= hi) ? 0.0f : (GradScalar ? gs : dy[i]);
    }
}
} // namespace
#endif

Tensor hardtanh_backward_kernel_impl(const Tensor& grad_output, const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    double lo = min_val.toDouble();
    double hi = max_val.toDouble();
#if defined(__x86_64__) || defined(_M_X64)
    if (grad_output.dtype() == DType::Float32 && self.dtype() == DType::Float32 &&
        grad_output.numel() == self.numel() && vecunary::avx2_available()) {
        const int64_t n = grad_output.numel();
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(grad_output.shape()),
            DType::Float32, grad_output.device());
        if (n == 0) return result;
        const bool grad_scalar = is_zero_stride_scalar(grad_output);
        Tensor g_c = grad_scalar ? grad_output : grad_output.contiguous();
        Tensor x_c = self.contiguous();
        const float* gp = g_c.data_ptr<float>();
        const float* xp = x_c.data_ptr<float>();
        float* dp = result.data_ptr<float>();
        const float lof = static_cast<float>(lo);
        const float hif = static_cast<float>(hi);
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
            if (grad_scalar) {
                hardtanh_bwd_f32_avx2<true>(gp, xp + begin, dp + begin, end - begin, lof, hif);
            } else {
                hardtanh_bwd_f32_avx2<false>(gp + begin, xp + begin, dp + begin, end - begin, lof, hif);
            }
        });
        return result;
    }
#endif
    return activation_backward_kernel(grad_output, self, HardtanhBackwardAt{lo, hi});
}

Tensor& hardtanh_backward_grad_input_cpu(const Tensor& grad_output, const Tensor& self,
                                         const Scalar& min_val, const Scalar& max_val,
                                         Tensor& grad_input) {
    const double lo = min_val.toDouble();
    const double hi = max_val.toDouble();
    return activation_backward_out_kernel(
        grad_output, self, grad_input, "hardtanh_backward",
        [lo, hi](const Tensor& g, const Tensor& s) {
            return hardtanh_backward_kernel_impl(g, s, Scalar(lo), Scalar(hi));
        },
        HardtanhBackwardAt{lo, hi}, /*refuse_a_cast=*/false);
}

Tensor relu6_kernel_impl(const Tensor& self) {
    return hardtanh_kernel_impl(self, Scalar(0.0), Scalar(6.0));
}

// x * relu6(x + 3) / 6, with the clamp taken in the widening math type the
// vector lanes use.

TENSORPLAY_LIBRARY_IMPL(CPU, PointwiseActivationsA) {
    m.impl("relu", relu_kernel);
    m.impl("relu.out", relu_out_cpu);
    m.impl("relu_", relu_inplace_kernel);
    m.impl("gelu", gelu_kernel);
    m.impl("gelu.out", gelu_out_cpu);
    m.impl("gelu_backward", gelu_backward_kernel);
    m.impl("gelu_backward.grad_input", gelu_backward_grad_input_cpu);
    m.impl("silu", silu_kernel);
    m.impl("silu.out", silu_out_cpu);
    m.impl("silu_mul", silu_mul_cpu);
    m.impl("fused_swiglu", fused_swiglu_cpu);
    m.impl("silu_and_mul", silu_and_mul_cpu);
    m.impl("silu_mul_backward", silu_mul_backward_cpu);
    m.impl("fused_swiglu_backward", fused_swiglu_backward_cpu);
    m.impl("silu_and_mul_backward", silu_and_mul_backward_cpu);
    m.impl("hardtanh", hardtanh_kernel_impl);
    m.impl("hardtanh.out", hardtanh_out_cpu);
    m.impl("hardtanh_backward", hardtanh_backward_kernel_impl);
    m.impl("hardtanh_backward.grad_input", hardtanh_backward_grad_input_cpu);
    m.impl("relu6", relu6_kernel_impl);
    m.impl("swish", silu_kernel);
}

} // namespace cpu
} // namespace tensorplay
