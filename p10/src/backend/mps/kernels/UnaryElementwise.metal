// Single-dispatch elementwise unary, activation, clamp, and activation-backward
// kernels supporting float, half, and bfloat (with FP32 internal math).

#include <metal_stdlib>
#include <metal_simdgroup>

#include "common.h"

using namespace metal;
using p10::metal::ILP_PER_THREAD;

struct erf_op {
  // Error function, faithfully rounded to within ~1 ULP in FP32.
  static inline float apply_f(float a) {
    if (::metal::isinf(a)) {
      return ::metal::copysign(1.0f, a);
    }
    const float t = ::metal::abs(a);
    const float s = a * a;
    if (t > 0.927734375f) {
      float r = ::metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
      const float u = ::metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
      r = ::metal::fma(r, s, u);
      r = ::metal::fma(r, t, -1.06777877e-1f);
      r = ::metal::fma(r, t, -6.34846687e-1f);
      r = ::metal::fma(r, t, -1.28717512e-1f);
      r = ::metal::fma(r, t, -t);
      r = 1.0f - ::metal::exp(r);
      return ::metal::copysign(r, a);
    }
    float r = -5.96761703e-4f;
    r = ::metal::fma(r, s, 4.99119423e-3f);
    r = ::metal::fma(r, s, -2.67681349e-2f);
    r = ::metal::fma(r, s, 1.12819925e-1f);
    r = ::metal::fma(r, s, -3.76125336e-1f);
    r = ::metal::fma(r, s, 1.28379166e-1f);
    return ::metal::fma(r, a, a);
  }
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(apply_f(static_cast<float>(x)));
  }
};

struct erfc_op {
  // Tail-accurate complementary error function: 1 - erf(x) near zero and a
  // degree-9 rational fit of (1 + 2|x|) * exp(x^2) * erfc(|x|) - 1 for larger
  // arguments, avoiding catastrophic cancellation in the positive tail.
  static inline float apply_f(float xf) {
    if ((as_type<uint>(xf) & 0x7FFFFFFFu) > 0x7F800000u) {
      return xf;
    }
    const float a = ::metal::abs(xf);
    if (a <= 0.927734375f) {
      return 1.0f - erf_op::apply_f(xf);
    }
    const float t = (a > 10.5f) ? 10.5f : a;
    const float q = (t - 4.0f) / (t + 4.0f);
    float p = 5.271875e-03f;
    p = ::metal::fma(p, q, -1.6534764e-02f);
    p = ::metal::fma(p, q, 3.702093e-02f);
    p = ::metal::fma(p, q, -6.6275224e-02f);
    p = ::metal::fma(p, q, 9.375815e-02f);
    p = ::metal::fma(p, q, -1.01042934e-01f);
    p = ::metal::fma(p, q, 6.809548e-02f);
    p = ::metal::fma(p, q, 1.5379757e-02f);
    p = ::metal::fma(p, q, -1.396211e-01f);
    p = ::metal::fma(p, q, 2.3299512e-01f);
    const float s = t * t;
    float e = ::metal::precise::exp(-s);
    e = ::metal::fma(-e, ::metal::fma(t, t, -s), e);
    const float r = ((1.0f + p) / ::metal::fma(2.0f, t, 1.0f)) * e;
    return xf < 0.0f ? (2.0f - r) : r;
  }
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(apply_f(static_cast<float>(x)));
  }
};

struct exp_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::exp(static_cast<float>(x)));
  }
};

struct expm1_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    if (::metal::abs(a) < 1e-4f) {
      return static_cast<T>(a + 0.5f * a * a);
    }
    return static_cast<T>(::metal::precise::exp(a) - 1.0f);
  }
};

struct sqrt_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::precise::sqrt(static_cast<float>(x)));
  }
};

struct rsqrt_op {
  // Reciprocal of precise sqrt so x == 0 -> +inf and x < 0 -> NaN.
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(1.0f /
                          ::metal::precise::sqrt(static_cast<float>(x)));
  }
};

struct abs_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::abs(static_cast<float>(x)));
  }
};

struct relu_op {
  // Preserves NaN because NaN < 0 is false.
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return a < 0.0f ? static_cast<T>(0.0f) : x;
  }
};

struct neg_op {
  // Multiply by -1 so signed zero flips sign cleanly.
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(-1.0f * static_cast<float>(x));
  }
};

struct square_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return static_cast<T>(a * a);
  }
};

struct reciprocal_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(1.0f / static_cast<float>(x));
  }
};

struct log_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::log(static_cast<float>(x)));
  }
};

struct log1p_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    const float xp1 = 1.0f + a;
    if (xp1 == 1.0f) {
      return static_cast<T>(a);
    }
    float rc = ::metal::precise::log(xp1);
    if (a > -0.5f && a < 0.5f) {
      rc *= a / (xp1 - 1.0f);
    }
    return static_cast<T>(rc);
  }
};

struct sin_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::sin(static_cast<float>(x)));
  }
};

struct cos_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::cos(static_cast<float>(x)));
  }
};

// Overflow-safe tanh: clamps finite/infinite inputs to [-10, 10] (where FP32
// tanh is already +-1.0f) so fast-math exp(2z) never overflows to inf/inf=NaN,
// while preserving NaN inputs.
inline float safe_tanh_f(float z) {
  if (::metal::isnan(z)) {
    return z;
  }
  return ::metal::tanh(::metal::clamp(z, -10.0f, 10.0f));
}

struct tanh_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(safe_tanh_f(static_cast<float>(x)));
  }
};

struct floor_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::floor(static_cast<float>(x)));
  }
};

struct ceil_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::ceil(static_cast<float>(x)));
  }
};

struct round_op {
  // Round half to even.
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::rint(static_cast<float>(x)));
  }
};

struct trunc_op {
  template <typename T>
  static inline T apply(T x) {
    return static_cast<T>(::metal::trunc(static_cast<float>(x)));
  }
};

struct sign_op {
  // Zero keeps its sign bit and NaN stays NaN.
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return a > 0.0f ? static_cast<T>(1.0f)
                    : (a < 0.0f ? static_cast<T>(-1.0f) : x);
  }
};

struct sigmoid_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return static_cast<T>(1.0f / (1.0f + ::metal::exp(-a)));
  }
};

struct silu_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return static_cast<T>(a / (1.0f + ::metal::exp(-a)));
  }
};

struct gelu_none_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    return static_cast<T>(0.5f * a * (1.0f + erf_op::apply_f(a * kInvSqrt2)));
  }
};

struct gelu_tanh_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (a + 0.044715f * a * a * a);
    return static_cast<T>(0.5f * a * (1.0f + safe_tanh_f(inner)));
  }
};

struct hardsigmoid_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return static_cast<T>(::metal::clamp(a * (1.0f / 6.0f) + 0.5f, 0.0f, 1.0f));
  }
};

struct hardswish_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return static_cast<T>(
        a * ::metal::clamp(a * (1.0f / 6.0f) + 0.5f, 0.0f, 1.0f));
  }
};

struct mish_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    const float sp =
        a > 20.0f ? a : ::metal::log(1.0f + ::metal::exp(a));
    return static_cast<T>(a * safe_tanh_f(sp));
  }
};

struct tanhshrink_op {
  template <typename T>
  static inline T apply(T x) {
    const float a = static_cast<float>(x);
    return static_cast<T>(a - safe_tanh_f(a));
  }
};

template <typename T, typename Op>
kernel void unary_elementwise(device T* out [[buffer(0)]],
                              device const T* src [[buffer(1)]],
                              constant uint& numel [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
    array<T, ILP_PER_THREAD> values;
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      values[j] = src[first + j];
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      values[j] = Op::apply(values[j]);
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = values[j];
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = Op::apply(src[i]);
    }
  }
}

#define REGISTER_UNARY_ELEMENTWISE(OP, DTYPE)     \
  template [[host_name("unary_" #OP "_" #DTYPE)]] \
  kernel void unary_elementwise<DTYPE, OP##_op>(  \
      device DTYPE* out [[buffer(0)]],            \
      device const DTYPE* src [[buffer(1)]],      \
      constant uint& numel [[buffer(2)]],         \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_UNARY_FLOAT_DTYPES(OP)    \
  REGISTER_UNARY_ELEMENTWISE(OP, float)    \
  REGISTER_UNARY_ELEMENTWISE(OP, half)     \
  REGISTER_UNARY_ELEMENTWISE(OP, bfloat)

template <typename Op>
inline float4 apply_unary4(float4 v) {
  return float4(Op::apply(v.x), Op::apply(v.y), Op::apply(v.z),
                Op::apply(v.w));
}

template <typename Op>
kernel void unary_elementwise_vec(device float4* out [[buffer(0)]],
                                  device const float4* src [[buffer(1)]],
                                  constant uint& nvec [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
  if (tid < nvec) {
    out[tid] = apply_unary4<Op>(src[tid]);
  }
}

#define REGISTER_UNARY_ELEMENTWISE_VEC(OP)           \
  template [[host_name("unary_vec_" #OP "_float")]]  \
  kernel void unary_elementwise_vec<OP##_op>(        \
      device float4* out [[buffer(0)]],              \
      device const float4* src [[buffer(1)]],        \
      constant uint& nvec [[buffer(2)]],             \
      uint tid [[thread_position_in_grid]]);

// Clamps a contiguous operand into [lo, hi] in FP32, preserving NaNs.
inline float clamp_scalar_f(float x, float lo, float hi) {
  const float y = ::metal::max(x, lo);
  const float z = ::metal::min(y, hi);
  return ::metal::isnan(x) ? x : z;
}

template <typename T>
kernel void clamp_elementwise(device T* out [[buffer(0)]],
                              device const T* src [[buffer(1)]],
                              constant uint& numel [[buffer(2)]],
                              constant float& lo [[buffer(3)]],
                              constant float& hi [[buffer(4)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
    array<T, ILP_PER_THREAD> values;
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      values[j] = static_cast<T>(
          clamp_scalar_f(static_cast<float>(src[first + j]), lo, hi));
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = values[j];
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = static_cast<T>(
          clamp_scalar_f(static_cast<float>(src[i]), lo, hi));
    }
  }
}

#define REGISTER_CLAMP(DTYPE)                                           \
  template [[host_name("clamp_elementwise_" #DTYPE)]] kernel void       \
  clamp_elementwise<DTYPE>(device DTYPE * out [[buffer(0)]],            \
                           device const DTYPE * src [[buffer(1)]],      \
                           constant uint & numel [[buffer(2)]],         \
                           constant float & lo [[buffer(3)]],           \
                           constant float & hi [[buffer(4)]],           \
                           uint tid [[thread_position_in_grid]]);

REGISTER_CLAMP(float)
REGISTER_CLAMP(half)
REGISTER_CLAMP(bfloat)

inline float4 clamp4(float4 v, float lo, float hi) {
  return float4(clamp_scalar_f(v.x, lo, hi), clamp_scalar_f(v.y, lo, hi),
                clamp_scalar_f(v.z, lo, hi), clamp_scalar_f(v.w, lo, hi));
}

kernel void clamp_elementwise_vec_float(device float4* out [[buffer(0)]],
                                        device const float4* src [[buffer(1)]],
                                        constant uint& nvec [[buffer(2)]],
                                        constant float& lo [[buffer(3)]],
                                        constant float& hi [[buffer(4)]],
                                        uint tid [[thread_position_in_grid]]) {
  if (tid < nvec) {
    out[tid] = clamp4(src[tid], lo, hi);
  }
}

// ---------------------------------------------------------------------------
// Activation backward kernels: silu_backward, gelu_backward (none / tanh)
// ---------------------------------------------------------------------------

struct silu_bwd_op {
  static inline float apply(float dy, float x) {
    const float s = 1.0f / (1.0f + ::metal::exp(-x));
    return dy * s * (1.0f + x * (1.0f - s));
  }
};

struct gelu_none_bwd_op {
  static inline float apply(float dy, float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    constexpr float kInvSqrt2Pi = 0.3989422804014326779f;
    const float cdf = 0.5f * (1.0f + erf_op::apply_f(x * kInvSqrt2));
    const float pdf = kInvSqrt2Pi * ::metal::exp(-0.5f * x * x);
    return dy * (cdf + x * pdf);
  }
};

struct gelu_tanh_bwd_op {
  static inline float apply(float dy, float x) {
    if (x >= 10.0f) {
      return dy;
    }
    if (x <= -10.0f) {
      return 0.0f;
    }
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float x2 = x * x;
    const float inner = kSqrt2OverPi * (x + kCoeff * x2 * x);
    const float t = safe_tanh_f(inner);
    const float sech2 = 1.0f - t * t;
    const float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kCoeff * x2);
    return dy * (0.5f * (1.0f + t) + 0.5f * x * sech2 * d_inner);
  }
};

template <typename T, typename Op>
kernel void activation_backward_dense(device T* out [[buffer(0)]],
                                      device const T* grad_out [[buffer(1)]],
                                      device const T* self [[buffer(2)]],
                                      constant uint& numel [[buffer(3)]],
                                      uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
    array<T, ILP_PER_THREAD> values;
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      values[j] = static_cast<T>(
          Op::apply(static_cast<float>(grad_out[first + j]),
                    static_cast<float>(self[first + j])));
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = values[j];
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = static_cast<T>(
          Op::apply(static_cast<float>(grad_out[i]),
                    static_cast<float>(self[i])));
    }
  }
}

#define REGISTER_ACTIVATION_BWD(NAME, OP, DTYPE)                      \
  template [[host_name(#NAME "_" #DTYPE)]] kernel void                \
  activation_backward_dense<DTYPE, OP>(                               \
      device DTYPE * out [[buffer(0)]],                               \
      device const DTYPE * grad_out [[buffer(1)]],                    \
      device const DTYPE * self [[buffer(2)]],                        \
      constant uint & numel [[buffer(3)]],                            \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_ACTIVATION_BWD_ALL(NAME, OP) \
  REGISTER_ACTIVATION_BWD(NAME, OP, float)    \
  REGISTER_ACTIVATION_BWD(NAME, OP, half)     \
  REGISTER_ACTIVATION_BWD(NAME, OP, bfloat)

struct tanh_bwd_op {
  static inline float apply(float dy, float y) {
    return dy * (1.0f - y * y);
  }
};

struct sigmoid_bwd_op {
  static inline float apply(float dy, float y) {
    return dy * y * (1.0f - y);
  }
};

struct hardsigmoid_bwd_op {
  static inline float apply(float dy, float x) {
    return (x <= -3.0f || x >= 3.0f) ? 0.0f : (dy * (1.0f / 6.0f));
  }
};

struct hardswish_bwd_op {
  static inline float apply(float dy, float x) {
    return x <= -3.0f ? 0.0f
                      : (x < 3.0f ? dy * (x * (1.0f / 3.0f) + 0.5f) : dy);
  }
};

struct mish_bwd_op {
  static inline float apply(float dy, float x) {
    const float sp = x > 20.0f ? x : ::metal::log(1.0f + ::metal::exp(x));
    const float t = safe_tanh_f(sp);
    const float sech2 = 1.0f - t * t;
    const float s = 1.0f / (1.0f + ::metal::exp(-x));
    return dy * (t + x * sech2 * s);
  }
};

REGISTER_ACTIVATION_BWD_ALL(silu_backward, silu_bwd_op)
REGISTER_ACTIVATION_BWD_ALL(gelu_none_backward, gelu_none_bwd_op)
REGISTER_ACTIVATION_BWD_ALL(gelu_tanh_backward, gelu_tanh_bwd_op)
REGISTER_ACTIVATION_BWD_ALL(tanh_backward, tanh_bwd_op)
REGISTER_ACTIVATION_BWD_ALL(sigmoid_backward, sigmoid_bwd_op)
REGISTER_ACTIVATION_BWD_ALL(hardsigmoid_backward, hardsigmoid_bwd_op)
REGISTER_ACTIVATION_BWD_ALL(hardswish_backward, hardswish_bwd_op)
REGISTER_ACTIVATION_BWD_ALL(mish_backward, mish_bwd_op)

// True zero-allocation in-place ReLU (device T* avoids constant-cache aliasing).
template <typename T>
kernel void inplace_relu(device T* self [[buffer(0)]],
                         constant uint& numel [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const T v = self[first + j];
      if (static_cast<float>(v) < 0.0f) {
        self[first + j] = static_cast<T>(0.0f);
      }
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      const T v = self[i];
      if (static_cast<float>(v) < 0.0f) {
        self[i] = static_cast<T>(0.0f);
      }
    }
  }
}

#define REGISTER_INPLACE_RELU(DTYPE)                             \
  template [[host_name("inplace_relu_" #DTYPE)]] kernel void     \
  inplace_relu<DTYPE>(device DTYPE * self [[buffer(0)]],         \
                      constant uint & numel [[buffer(1)]],       \
                      uint tid [[thread_position_in_grid]]);

REGISTER_INPLACE_RELU(float)
REGISTER_INPLACE_RELU(half)
REGISTER_INPLACE_RELU(bfloat)

// Parameterized activation forward & backward kernels (single-dispatch native Metal).
struct ActParam4 {
  uint numel;
  uint flag;
  float p0;
  float p1;
  float p2;
  float pad0;
};

template <typename T>
kernel void leaky_relu_fwd(device T* out [[buffer(0)]],
                           device const T* src [[buffer(1)]],
                           constant ActParam4& p [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float slope = p.p0;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const T v = src[first + j];
      const float a = static_cast<float>(v);
      out[first + j] = a > 0.0f ? v : static_cast<T>(a * slope);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const T v = src[i];
      const float a = static_cast<float>(v);
      out[i] = a > 0.0f ? v : static_cast<T>(a * slope);
    }
  }
}

template <typename T>
kernel void elu_fwd(device T* out [[buffer(0)]],
                    device const T* src [[buffer(1)]],
                    constant ActParam4& p [[buffer(2)]],
                    uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float alpha = p.p0;
  const float scale = p.p1;
  const float in_scale = p.p2;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float a = static_cast<float>(src[first + j]);
      const float r = (a > 0.0f)
          ? (scale * a)
          : (scale * alpha * (::metal::exp(a * in_scale) - 1.0f));
      out[first + j] = static_cast<T>(r);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float a = static_cast<float>(src[i]);
      const float r = (a > 0.0f)
          ? (scale * a)
          : (scale * alpha * (::metal::exp(a * in_scale) - 1.0f));
      out[i] = static_cast<T>(r);
    }
  }
}

template <typename T>
kernel void threshold_backward_dense(device T* out [[buffer(0)]],
                                     device const T* grad_out [[buffer(1)]],
                                     device const T* self [[buffer(2)]],
                                     constant ActParam4& p [[buffer(3)]],
                                     uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float thresh = p.p0;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float x = static_cast<float>(self[first + j]);
      out[first + j] = (x > thresh) ? grad_out[first + j] : static_cast<T>(0.0f);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float x = static_cast<float>(self[i]);
      out[i] = (x > thresh) ? grad_out[i] : static_cast<T>(0.0f);
    }
  }
}

template <typename T>
kernel void leaky_relu_backward_dense(device T* out [[buffer(0)]],
                                      device const T* grad_out [[buffer(1)]],
                                      device const T* self [[buffer(2)]],
                                      constant ActParam4& p [[buffer(3)]],
                                      uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float slope = p.p0;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float x = static_cast<float>(self[first + j]);
      const float dy = static_cast<float>(grad_out[first + j]);
      out[first + j] = static_cast<T>((x > 0.0f) ? dy : (dy * slope));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float x = static_cast<float>(self[i]);
      const float dy = static_cast<float>(grad_out[i]);
      out[i] = static_cast<T>((x > 0.0f) ? dy : (dy * slope));
    }
  }
}

template <typename T>
kernel void elu_backward_dense(device T* out [[buffer(0)]],
                               device const T* grad_out [[buffer(1)]],
                               device const T* self_or_res [[buffer(2)]],
                               constant ActParam4& p [[buffer(3)]],
                               uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float negcoef = p.p0 * p.p1;
  const float poscoef = p.p1;
  const float negiptcoef = p.p2;
  const bool is_result = (p.flag != 0u);
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float b = static_cast<float>(self_or_res[first + j]);
      const float dy = static_cast<float>(grad_out[first + j]);
      const float r = (b <= 0.0f)
          ? (is_result ? (dy * negiptcoef * (b + negcoef))
                       : (dy * negiptcoef * negcoef * ::metal::exp(b * negiptcoef)))
          : (dy * poscoef);
      out[first + j] = static_cast<T>(r);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float b = static_cast<float>(self_or_res[i]);
      const float dy = static_cast<float>(grad_out[i]);
      const float r = (b <= 0.0f)
          ? (is_result ? (dy * negiptcoef * (b + negcoef))
                       : (dy * negiptcoef * negcoef * ::metal::exp(b * negiptcoef)))
          : (dy * poscoef);
      out[i] = static_cast<T>(r);
    }
  }
}

template <typename T>
kernel void hardtanh_backward_dense(device T* out [[buffer(0)]],
                                    device const T* grad_out [[buffer(1)]],
                                    device const T* self [[buffer(2)]],
                                    constant ActParam4& p [[buffer(3)]],
                                    uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float lo = p.p0;
  const float hi = p.p1;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float x = static_cast<float>(self[first + j]);
      out[first + j] = (x <= lo || x >= hi) ? static_cast<T>(0.0f) : grad_out[first + j];
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float x = static_cast<float>(self[i]);
      out[i] = (x <= lo || x >= hi) ? static_cast<T>(0.0f) : grad_out[i];
    }
  }
}

template <typename T>
kernel void softplus_backward_dense(device T* out [[buffer(0)]],
                                    device const T* grad_out [[buffer(1)]],
                                    device const T* self [[buffer(2)]],
                                    constant ActParam4& p [[buffer(3)]],
                                    uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float beta = p.p0;
  const float thresh = p.p1;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float x = static_cast<float>(self[first + j]);
      const float dy = static_cast<float>(grad_out[first + j]);
      const float bx = x * beta;
      out[first + j] = static_cast<T>(
          (bx > thresh) ? dy : (dy / (1.0f + ::metal::exp(-bx))));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float x = static_cast<float>(self[i]);
      const float dy = static_cast<float>(grad_out[i]);
      const float bx = x * beta;
      out[i] = static_cast<T>(
          (bx > thresh) ? dy : (dy / (1.0f + ::metal::exp(-bx))));
    }
  }
}

#define REGISTER_ACT_FWD_PARAM(NAME, FN, DTYPE)                      \
  template [[host_name(#NAME "_" #DTYPE)]] kernel void               \
  FN<DTYPE>(device DTYPE * out [[buffer(0)]],                        \
            device const DTYPE * src [[buffer(1)]],                  \
            constant ActParam4 & p [[buffer(2)]],                    \
            uint tid [[thread_position_in_grid]]);

#define REGISTER_ACT_BWD_PARAM(NAME, FN, DTYPE)                      \
  template [[host_name(#NAME "_" #DTYPE)]] kernel void               \
  FN<DTYPE>(device DTYPE * out [[buffer(0)]],                        \
            device const DTYPE * grad_out [[buffer(1)]],             \
            device const DTYPE * self [[buffer(2)]],                 \
            constant ActParam4 & p [[buffer(3)]],                    \
            uint tid [[thread_position_in_grid]]);

#define REGISTER_ACT_FWD_PARAM_ALL(NAME, FN) \
  REGISTER_ACT_FWD_PARAM(NAME, FN, float)    \
  REGISTER_ACT_FWD_PARAM(NAME, FN, half)     \
  REGISTER_ACT_FWD_PARAM(NAME, FN, bfloat)

#define REGISTER_ACT_BWD_PARAM_ALL(NAME, FN) \
  REGISTER_ACT_BWD_PARAM(NAME, FN, float)    \
  REGISTER_ACT_BWD_PARAM(NAME, FN, half)     \
  REGISTER_ACT_BWD_PARAM(NAME, FN, bfloat)

REGISTER_ACT_FWD_PARAM_ALL(leaky_relu_fwd, leaky_relu_fwd)
REGISTER_ACT_FWD_PARAM_ALL(elu_fwd, elu_fwd)
REGISTER_ACT_BWD_PARAM_ALL(threshold_backward, threshold_backward_dense)
REGISTER_ACT_BWD_PARAM_ALL(leaky_relu_backward, leaky_relu_backward_dense)
REGISTER_ACT_BWD_PARAM_ALL(elu_backward, elu_backward_dense)
REGISTER_ACT_BWD_PARAM_ALL(hardtanh_backward, hardtanh_backward_dense)
REGISTER_ACT_BWD_PARAM_ALL(softplus_backward, softplus_backward_dense)

// ---------------------------------------------------------------------------
// Fused pointwise loss kernels (MSE, L1, Smooth L1, Huber, BCE-with-logits)
// ---------------------------------------------------------------------------

struct LossElemParams {
  uint numel;
  uint flags;  // bit 0: scalar grad_out, bit 1: has weight, bit 2: has pos_weight
  float p0;    // beta / delta / scale
  float p1;    // secondary scale (for bwd)
};

template <typename T>
kernel void mse_elem_fwd(device T* out [[buffer(0)]],
                         device const T* inp [[buffer(1)]],
                         device const T* tgt [[buffer(2)]],
                         constant LossElemParams& p [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float d = static_cast<float>(inp[first + j]) -
                      static_cast<float>(tgt[first + j]);
      out[first + j] = static_cast<T>(d * d);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float d = static_cast<float>(inp[i]) - static_cast<float>(tgt[i]);
      out[i] = static_cast<T>(d * d);
    }
  }
}

template <typename T>
kernel void mse_elem_bwd(device T* out [[buffer(0)]],
                         device const T* grad_out [[buffer(1)]],
                         device const T* inp [[buffer(2)]],
                         device const T* tgt [[buffer(3)]],
                         constant LossElemParams& p [[buffer(4)]],
                         uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const float norm = p.p0;
  const float g0 = scalar_g ? (norm * static_cast<float>(grad_out[0])) : 0.0f;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float d = static_cast<float>(inp[first + j]) -
                      static_cast<float>(tgt[first + j]);
      const float coeff =
          scalar_g ? g0 : (norm * static_cast<float>(grad_out[first + j]));
      out[first + j] = static_cast<T>(d * coeff);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float d = static_cast<float>(inp[i]) - static_cast<float>(tgt[i]);
      const float coeff =
          scalar_g ? g0 : (norm * static_cast<float>(grad_out[i]));
      out[i] = static_cast<T>(d * coeff);
    }
  }
}

template <typename T>
kernel void l1_elem_fwd(device T* out [[buffer(0)]],
                        device const T* inp [[buffer(1)]],
                        device const T* tgt [[buffer(2)]],
                        constant LossElemParams& p [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(::metal::abs(
          static_cast<float>(inp[first + j]) -
          static_cast<float>(tgt[first + j])));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(::metal::abs(
          static_cast<float>(inp[i]) - static_cast<float>(tgt[i])));
    }
  }
}

template <typename T>
kernel void smooth_l1_elem_fwd(device T* out [[buffer(0)]],
                               device const T* inp [[buffer(1)]],
                               device const T* tgt [[buffer(2)]],
                               constant LossElemParams& p [[buffer(3)]],
                               uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float beta = p.p0;
  const float inv_beta = (beta > 0.0f) ? (0.5f / beta) : 0.0f;
  const float half_beta = 0.5f * beta;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float a = ::metal::abs(static_cast<float>(inp[i]) -
                                 static_cast<float>(tgt[i]));
    const float r = (a < beta) ? (a * a * inv_beta) : (a - half_beta);
    out[i] = static_cast<T>(r);
  }
}

template <typename T>
kernel void smooth_l1_elem_bwd(device T* out [[buffer(0)]],
                               device const T* grad_out [[buffer(1)]],
                               device const T* inp [[buffer(2)]],
                               device const T* tgt [[buffer(3)]],
                               constant LossElemParams& p [[buffer(4)]],
                               uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const float beta = p.p0;
  const float norm = p.p1;
  const float g0 = scalar_g ? (norm * static_cast<float>(grad_out[0])) : 0.0f;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float d = static_cast<float>(inp[i]) - static_cast<float>(tgt[i]);
    const float a = ::metal::abs(d);
    const float gi = (a < beta) ? (d / beta) : (d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f));
    const float coeff = scalar_g ? g0 : (norm * static_cast<float>(grad_out[i]));
    out[i] = static_cast<T>(gi * coeff);
  }
}

template <typename T>
kernel void huber_elem_fwd(device T* out [[buffer(0)]],
                           device const T* inp [[buffer(1)]],
                           device const T* tgt [[buffer(2)]],
                           constant LossElemParams& p [[buffer(3)]],
                           uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float delta = p.p0;
  const float half_delta = 0.5f * delta;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float a = ::metal::abs(static_cast<float>(inp[i]) -
                                 static_cast<float>(tgt[i]));
    const float r = (a < delta) ? (0.5f * a * a) : (delta * (a - half_delta));
    out[i] = static_cast<T>(r);
  }
}

template <typename T>
kernel void huber_elem_bwd(device T* out [[buffer(0)]],
                           device const T* grad_out [[buffer(1)]],
                           device const T* inp [[buffer(2)]],
                           device const T* tgt [[buffer(3)]],
                           constant LossElemParams& p [[buffer(4)]],
                           uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const float delta = p.p0;
  const float norm = p.p1;
  const float g0 = scalar_g ? (norm * static_cast<float>(grad_out[0])) : 0.0f;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float d = static_cast<float>(inp[i]) - static_cast<float>(tgt[i]);
    const float a = ::metal::abs(d);
    const float gi = (a < delta) ? d : (delta * (d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f)));
    const float coeff = scalar_g ? g0 : (norm * static_cast<float>(grad_out[i]));
    out[i] = static_cast<T>(gi * coeff);
  }
}

template <typename T>
kernel void bce_logits_elem_fwd(device T* out [[buffer(0)]],
                                device const T* inp [[buffer(1)]],
                                device const T* tgt [[buffer(2)]],
                                device const T* weight [[buffer(3)]],
                                device const T* pos_weight [[buffer(4)]],
                                constant LossElemParams& p [[buffer(5)]],
                                uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool has_w = (p.flags & 2u) != 0u;
  const bool has_pw = (p.flags & 4u) != 0u;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float x = static_cast<float>(inp[i]);
    const float y = static_cast<float>(tgt[i]);
    const float max_val = ::metal::max(-x, 0.0f);
    const float log_term =
        ::metal::log(::metal::exp(-max_val) + ::metal::exp(-x - max_val)) +
        max_val;
    float loss;
    if (has_pw) {
      const float log_w = (static_cast<float>(pos_weight[i]) - 1.0f) * y + 1.0f;
      loss = (1.0f - y) * x + log_w * log_term;
    } else {
      loss = (1.0f - y) * x + log_term;
    }
    if (has_w) {
      loss *= static_cast<float>(weight[i]);
    }
    out[i] = static_cast<T>(loss);
  }
}

template <typename T>
kernel void bce_logits_elem_bwd(device T* out [[buffer(0)]],
                                device const T* grad_out [[buffer(1)]],
                                device const T* inp [[buffer(2)]],
                                device const T* tgt [[buffer(3)]],
                                device const T* weight [[buffer(4)]],
                                device const T* pos_weight [[buffer(5)]],
                                constant LossElemParams& p [[buffer(6)]],
                                uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const bool has_w = (p.flags & 2u) != 0u;
  const bool has_pw = (p.flags & 4u) != 0u;
  const float norm = p.p0;
  const float g0 = scalar_g ? (norm * static_cast<float>(grad_out[0])) : 0.0f;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float x = static_cast<float>(inp[i]);
    const float y = static_cast<float>(tgt[i]);
    const float sig = 1.0f / (1.0f + ::metal::exp(-x));
    float g;
    if (has_pw) {
      const float pw = static_cast<float>(pos_weight[i]);
      g = pw * y * (sig - 1.0f) + (1.0f - y) * sig;
    } else {
      g = sig - y;
    }
    if (has_w) {
      g *= static_cast<float>(weight[i]);
    }
    const float coeff = scalar_g ? g0 : (norm * static_cast<float>(grad_out[i]));
    out[i] = static_cast<T>(g * coeff);
  }
}

#define REGISTER_LOSS_FWD2(NAME, FN, DTYPE)                          \
  template [[host_name(#NAME "_" #DTYPE)]] kernel void               \
  FN<DTYPE>(device DTYPE * out [[buffer(0)]],                        \
            device const DTYPE * inp [[buffer(1)]],                  \
            device const DTYPE * tgt [[buffer(2)]],                  \
            constant LossElemParams & p [[buffer(3)]],               \
            uint tid [[thread_position_in_grid]]);

#define REGISTER_LOSS_BWD3(NAME, FN, DTYPE)                          \
  template [[host_name(#NAME "_" #DTYPE)]] kernel void               \
  FN<DTYPE>(device DTYPE * out [[buffer(0)]],                        \
            device const DTYPE * grad_out [[buffer(1)]],             \
            device const DTYPE * inp [[buffer(2)]],                  \
            device const DTYPE * tgt [[buffer(3)]],                  \
            constant LossElemParams & p [[buffer(4)]],               \
            uint tid [[thread_position_in_grid]]);

#define REGISTER_BCE_LOGITS(DTYPE)                                   \
  template [[host_name("bce_logits_elem_fwd_" #DTYPE)]] kernel void  \
  bce_logits_elem_fwd<DTYPE>(                                        \
      device DTYPE * out [[buffer(0)]],                              \
      device const DTYPE * inp [[buffer(1)]],                        \
      device const DTYPE * tgt [[buffer(2)]],                        \
      device const DTYPE * weight [[buffer(3)]],                     \
      device const DTYPE * pos_weight [[buffer(4)]],                 \
      constant LossElemParams & p [[buffer(5)]],                     \
      uint tid [[thread_position_in_grid]]);                         \
  template [[host_name("bce_logits_elem_bwd_" #DTYPE)]] kernel void  \
  bce_logits_elem_bwd<DTYPE>(                                        \
      device DTYPE * out [[buffer(0)]],                              \
      device const DTYPE * grad_out [[buffer(1)]],                   \
      device const DTYPE * inp [[buffer(2)]],                        \
      device const DTYPE * tgt [[buffer(3)]],                        \
      device const DTYPE * weight [[buffer(4)]],                     \
      device const DTYPE * pos_weight [[buffer(5)]],                 \
      constant LossElemParams & p [[buffer(6)]],                     \
      uint tid [[thread_position_in_grid]]);

template <typename T>
kernel void bce_elem_fwd(device T* out [[buffer(0)]],
                         device const T* inp [[buffer(1)]],
                         device const T* tgt [[buffer(2)]],
                         device const T* weight [[buffer(3)]],
                         constant LossElemParams& p [[buffer(4)]],
                         uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool has_w = (p.flags & 2u) != 0u;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float x = static_cast<float>(inp[i]);
    const float y = static_cast<float>(tgt[i]);
    const float log_x = ::metal::max(::metal::log(x), -100.0f);
    const float log_1mx = ::metal::max(::metal::log(1.0f - x), -100.0f);
    float loss = -(y * log_x + (1.0f - y) * log_1mx);
    if (has_w) {
      loss *= static_cast<float>(weight[i]);
    }
    out[i] = static_cast<T>(loss);
  }
}

template <typename T>
kernel void bce_elem_bwd(device T* out [[buffer(0)]],
                         device const T* grad_out [[buffer(1)]],
                         device const T* inp [[buffer(2)]],
                         device const T* tgt [[buffer(3)]],
                         device const T* weight [[buffer(4)]],
                         constant LossElemParams& p [[buffer(5)]],
                         uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const bool has_w = (p.flags & 2u) != 0u;
  const float norm = p.p0;
  const float g0 = scalar_g ? (norm * static_cast<float>(grad_out[0])) : 0.0f;
  for (uint i = first; i < min(first + ILP_PER_THREAD, p.numel); ++i) {
    const float x = static_cast<float>(inp[i]);
    const float y = static_cast<float>(tgt[i]);
    const float denom = ::metal::max(x * (1.0f - x), 1e-12f);
    float g = (x - y) / denom;
    if (has_w) {
      g *= static_cast<float>(weight[i]);
    }
    const float coeff = scalar_g ? g0 : (norm * static_cast<float>(grad_out[i]));
    out[i] = static_cast<T>(g * coeff);
  }
}

#define REGISTER_BCE(DTYPE)                                          \
  template [[host_name("bce_elem_fwd_" #DTYPE)]] kernel void         \
  bce_elem_fwd<DTYPE>(                                               \
      device DTYPE * out [[buffer(0)]],                              \
      device const DTYPE * inp [[buffer(1)]],                        \
      device const DTYPE * tgt [[buffer(2)]],                        \
      device const DTYPE * weight [[buffer(3)]],                     \
      constant LossElemParams & p [[buffer(4)]],                     \
      uint tid [[thread_position_in_grid]]);                         \
  template [[host_name("bce_elem_bwd_" #DTYPE)]] kernel void         \
  bce_elem_bwd<DTYPE>(                                               \
      device DTYPE * out [[buffer(0)]],                              \
      device const DTYPE * grad_out [[buffer(1)]],                   \
      device const DTYPE * inp [[buffer(2)]],                        \
      device const DTYPE * tgt [[buffer(3)]],                        \
      device const DTYPE * weight [[buffer(4)]],                     \
      constant LossElemParams & p [[buffer(5)]],                     \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_LOSS_ELEM_ALL(DTYPE)                  \
  REGISTER_LOSS_FWD2(mse_elem_fwd, mse_elem_fwd, DTYPE)             \
  REGISTER_LOSS_BWD3(mse_elem_bwd, mse_elem_bwd, DTYPE)             \
  REGISTER_LOSS_FWD2(l1_elem_fwd, l1_elem_fwd, DTYPE)               \
  REGISTER_LOSS_FWD2(smooth_l1_elem_fwd, smooth_l1_elem_fwd, DTYPE) \
  REGISTER_LOSS_BWD3(smooth_l1_elem_bwd, smooth_l1_elem_bwd, DTYPE) \
  REGISTER_LOSS_FWD2(huber_elem_fwd, huber_elem_fwd, DTYPE)         \
  REGISTER_LOSS_BWD3(huber_elem_bwd, huber_elem_bwd, DTYPE)         \
  REGISTER_BCE(DTYPE)                                               \
  REGISTER_BCE_LOGITS(DTYPE)

REGISTER_LOSS_ELEM_ALL(float)
REGISTER_LOSS_ELEM_ALL(half)
REGISTER_LOSS_ELEM_ALL(bfloat)

// Unary instantiations (float, half, bfloat).
REGISTER_UNARY_FLOAT_DTYPES(exp)
REGISTER_UNARY_FLOAT_DTYPES(expm1)
REGISTER_UNARY_FLOAT_DTYPES(sqrt)
REGISTER_UNARY_FLOAT_DTYPES(rsqrt)
REGISTER_UNARY_FLOAT_DTYPES(abs)
REGISTER_UNARY_FLOAT_DTYPES(relu)
REGISTER_UNARY_FLOAT_DTYPES(neg)
REGISTER_UNARY_FLOAT_DTYPES(square)
REGISTER_UNARY_FLOAT_DTYPES(reciprocal)
REGISTER_UNARY_FLOAT_DTYPES(log)
REGISTER_UNARY_FLOAT_DTYPES(log1p)
REGISTER_UNARY_FLOAT_DTYPES(sin)
REGISTER_UNARY_FLOAT_DTYPES(cos)
REGISTER_UNARY_FLOAT_DTYPES(tanh)
REGISTER_UNARY_FLOAT_DTYPES(floor)
REGISTER_UNARY_FLOAT_DTYPES(ceil)
REGISTER_UNARY_FLOAT_DTYPES(round)
REGISTER_UNARY_FLOAT_DTYPES(trunc)
REGISTER_UNARY_FLOAT_DTYPES(sign)
REGISTER_UNARY_FLOAT_DTYPES(erf)
REGISTER_UNARY_FLOAT_DTYPES(erfc)
REGISTER_UNARY_FLOAT_DTYPES(sigmoid)
REGISTER_UNARY_FLOAT_DTYPES(silu)
REGISTER_UNARY_FLOAT_DTYPES(gelu_none)
REGISTER_UNARY_FLOAT_DTYPES(gelu_tanh)
REGISTER_UNARY_FLOAT_DTYPES(hardsigmoid)
REGISTER_UNARY_FLOAT_DTYPES(hardswish)
REGISTER_UNARY_FLOAT_DTYPES(mish)
REGISTER_UNARY_FLOAT_DTYPES(tanhshrink)

REGISTER_UNARY_ELEMENTWISE_VEC(exp)
REGISTER_UNARY_ELEMENTWISE_VEC(expm1)
REGISTER_UNARY_ELEMENTWISE_VEC(sqrt)
REGISTER_UNARY_ELEMENTWISE_VEC(rsqrt)
REGISTER_UNARY_ELEMENTWISE_VEC(abs)
REGISTER_UNARY_ELEMENTWISE_VEC(relu)
REGISTER_UNARY_ELEMENTWISE_VEC(neg)
REGISTER_UNARY_ELEMENTWISE_VEC(square)
REGISTER_UNARY_ELEMENTWISE_VEC(reciprocal)
REGISTER_UNARY_ELEMENTWISE_VEC(log)
REGISTER_UNARY_ELEMENTWISE_VEC(log1p)
REGISTER_UNARY_ELEMENTWISE_VEC(sin)
REGISTER_UNARY_ELEMENTWISE_VEC(cos)
REGISTER_UNARY_ELEMENTWISE_VEC(tanh)
REGISTER_UNARY_ELEMENTWISE_VEC(floor)
REGISTER_UNARY_ELEMENTWISE_VEC(ceil)
REGISTER_UNARY_ELEMENTWISE_VEC(round)
REGISTER_UNARY_ELEMENTWISE_VEC(trunc)
REGISTER_UNARY_ELEMENTWISE_VEC(sign)
REGISTER_UNARY_ELEMENTWISE_VEC(erf)
REGISTER_UNARY_ELEMENTWISE_VEC(erfc)
REGISTER_UNARY_ELEMENTWISE_VEC(sigmoid)
REGISTER_UNARY_ELEMENTWISE_VEC(silu)
REGISTER_UNARY_ELEMENTWISE_VEC(gelu_none)
REGISTER_UNARY_ELEMENTWISE_VEC(gelu_tanh)
REGISTER_UNARY_ELEMENTWISE_VEC(hardsigmoid)
REGISTER_UNARY_ELEMENTWISE_VEC(hardswish)
REGISTER_UNARY_ELEMENTWISE_VEC(mish)
REGISTER_UNARY_ELEMENTWISE_VEC(tanhshrink)

// Native Metal bitwise_not (logical NOT on bool, bitwise complement on ints).
template <typename T>
inline T bitwise_not_elem(T v) {
  return static_cast<T>(~v);
}

inline bool bitwise_not_elem(bool v) {
  return !v;
}

template <typename T>
kernel void dense_bitwise_not(device T* out [[buffer(0)]],
                              device const T* src [[buffer(1)]],
                              constant uint& numel [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = bitwise_not_elem(src[first + j]);
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = bitwise_not_elem(src[i]);
    }
  }
}

#define REGISTER_DENSE_BITWISE_NOT(DTYPE)                                    \
  template [[host_name("dense_bitwise_not_" #DTYPE)]] kernel void            \
  dense_bitwise_not<DTYPE>(device DTYPE * out [[buffer(0)]],                 \
                           device const DTYPE * src [[buffer(1)]],           \
                           constant uint & numel [[buffer(2)]],              \
                           uint tid [[thread_position_in_grid]]);

REGISTER_DENSE_BITWISE_NOT(bool)
REGISTER_DENSE_BITWISE_NOT(uchar)
REGISTER_DENSE_BITWISE_NOT(char)
REGISTER_DENSE_BITWISE_NOT(short)
REGISTER_DENSE_BITWISE_NOT(int)
REGISTER_DENSE_BITWISE_NOT(long)

// Native Metal clamp_backward (flag bit 0 = has_min, bit 1 = has_max).
template <typename T>
kernel void clamp_backward_dense(device T* out [[buffer(0)]],
                                 device const T* grad_out [[buffer(1)]],
                                 device const T* self [[buffer(2)]],
                                 constant ActParam4& p [[buffer(3)]],
                                 uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool has_min = (p.flag & 1u) != 0u;
  const bool has_max = (p.flag & 2u) != 0u;
  const float lo = p.p0;
  const float hi = p.p1;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float x = static_cast<float>(self[first + j]);
      const bool keep = ::metal::isnan(x) ||
          ((!has_min || x >= lo) && (!has_max || x <= hi));
      out[first + j] = keep ? grad_out[first + j] : static_cast<T>(0.0f);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float x = static_cast<float>(self[i]);
      const bool keep = ::metal::isnan(x) ||
          ((!has_min || x >= lo) && (!has_max || x <= hi));
      out[i] = keep ? grad_out[i] : static_cast<T>(0.0f);
    }
  }
}

#define REGISTER_CLAMP_BWD(DTYPE)                                              \
  template [[host_name("clamp_backward_" #DTYPE)]] kernel void                 \
  clamp_backward_dense<DTYPE>(device DTYPE * out [[buffer(0)]],                \
                              device const DTYPE * grad_out [[buffer(1)]],     \
                              device const DTYPE * self [[buffer(2)]],         \
                              constant ActParam4 & p [[buffer(3)]],            \
                              uint tid [[thread_position_in_grid]]);

REGISTER_CLAMP_BWD(float)
REGISTER_CLAMP_BWD(half)
REGISTER_CLAMP_BWD(bfloat)

// Single-dispatch zero-temp-tensor fused MSE reduction (sum or mean via p.p0).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]]
void mse_reduce_fwd(device T* out [[buffer(0)]],
                    device const T* inp [[buffer(1)]],
                    device const T* tgt [[buffer(2)]],
                    constant LossElemParams& p [[buffer(3)]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sgid [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  float acc = 0.0f;
  for (uint i = tid; i < p.numel; i += 256u) {
    const float d = static_cast<float>(inp[i]) - static_cast<float>(tgt[i]);
    acc += d * d;
  }
  acc = simd_sum(acc);
  threadgroup float partials[8];
  if (lane == 0u) {
    partials[sgid] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgid == 0u) {
    float v = (lane < 8u) ? partials[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) {
      out[0] = static_cast<T>(v * p.p0);
    }
  }
}

#define REGISTER_MSE_REDUCE_FWD(DTYPE)                                         \
  template [[host_name("mse_reduce_fwd_" #DTYPE)]] kernel void                 \
  mse_reduce_fwd<DTYPE>(device DTYPE * out [[buffer(0)]],                      \
                        device const DTYPE * inp [[buffer(1)]],                \
                        device const DTYPE * tgt [[buffer(2)]],                \
                        constant LossElemParams & p [[buffer(3)]],             \
                        uint tid [[thread_index_in_threadgroup]],              \
                        uint sgid [[simdgroup_index_in_threadgroup]],          \
                        uint lane [[thread_index_in_simdgroup]]);

REGISTER_MSE_REDUCE_FWD(float)
REGISTER_MSE_REDUCE_FWD(half)
REGISTER_MSE_REDUCE_FWD(bfloat)

// ---------------------------------------------------------------------------
// Extended unary math, float/int predicates, and parameterized activation bwd
// ---------------------------------------------------------------------------

constant constexpr float kUnaryPi = 3.14159265358979323846f;
constant constexpr float kUnaryDeg2Rad = 0.01745329251994329577f;
constant constexpr float kUnaryRad2Deg = 57.2957795130823208768f;
constant constexpr float kUnaryLogPi = 1.14472988584940017414f;
constant constexpr float kUnaryHalfLogTwoPi = 0.91893853320467274178f;
constant constexpr float kUnaryTwoOverSqrtPi = 1.12837916709551257390f;
constant constexpr float kSeluScale = 1.05070098735548049342f;
constant constexpr float kSeluAlphaScale = 1.75809934084737685994f;

constant constexpr float kGammaNumC[8] = {
    -1.71618513886549492534e+0f, 2.47656508055759199108e+1f,
    -3.79804256470945635098e+2f, 6.29331155312818442661e+2f,
    8.66966202790413211295e+2f,  -3.14512729688483675254e+4f,
    -3.61444134186911729807e+4f, 6.64561438202405440628e+4f};

constant constexpr float kGammaDenC[8] = {
    -3.08402300119738975254e+1f, 3.15350626979604161529e+2f,
    -1.01515636749021914166e+3f, -3.10777167157231109440e+3f,
    2.25381184209801510330e+4f,  4.75584627752788110768e+3f,
    -1.34659959864969306392e+5f, -1.15132259675553483497e+5f};

constant constexpr float kLgammaSeriesC[8] = {
    1.0f / 12.0f,        -1.0f / 360.0f,      1.0f / 1260.0f,
    -1.0f / 1680.0f,     1.0f / 1188.0f,      -691.0f / 360360.0f,
    1.0f / 156.0f,       -3617.0f / 122400.0f};

constant constexpr float kDigammaAsympA[7] = {
    8.33333333333333333333e-2f, -2.10927960927960927961e-2f,
    7.57575757575757575758e-3f, -4.16666666666666666667e-3f,
    3.96825396825396825397e-3f, -8.33333333333333333333e-3f,
    8.33333333333333333333e-2f};

constant constexpr float kI0ChebA[30] = {
    -4.41534164647933937950e-18f, 3.33079451882223809783e-17f,
    -2.43127984654795469359e-16f, 1.71539128555513303061e-15f,
    -1.16853328779934516808e-14f, 7.67618549860493561688e-14f,
    -4.85644678311192946090e-13f, 2.95505266312963983461e-12f,
    -1.72682629144155570723e-11f, 9.67580903537323691224e-11f,
    -5.18979560163526290666e-10f, 2.65982372468238665035e-9f,
    -1.30002500998624804212e-8f,  6.04699502254191894932e-8f,
    -2.67079385394061173391e-7f,  1.11738753912010371815e-6f,
    -4.41673835845875056359e-6f,  1.64484480707288970893e-5f,
    -5.75419501008210370398e-5f,  1.88502885095841655729e-4f,
    -5.76375574538582365885e-4f,  1.63947561694133579842e-3f,
    -4.32430999505057594430e-3f,  1.05464603945949983183e-2f,
    -2.37374148058994688156e-2f,  4.93052842396707084878e-2f,
    -9.49010970480476444210e-2f,  1.71620901522208775349e-1f,
    -3.04682672343198398683e-1f,  6.76795274409476084995e-1f};

constant constexpr float kI0ChebB[25] = {
    -7.23318048787475395456e-18f, -4.83050448594418207126e-18f,
    4.46562142029675999901e-17f,  3.46122286769746109310e-17f,
    -2.82762398051658348494e-16f, -3.42548561967721913462e-16f,
    1.77256013305652638360e-15f,  3.81168066935262242075e-15f,
    -9.55484669882830764870e-15f, -4.15056934728722208663e-14f,
    1.54008621752140982691e-14f,  3.85277838274214270114e-13f,
    7.18012445138366623367e-13f,  -1.79417853150680611778e-12f,
    -1.32158118404477131188e-11f, -3.14991652796324136454e-11f,
    1.18891471078464383424e-11f,  4.94060238822496958910e-10f,
    3.39623202570838634515e-9f,   2.26666899049817806459e-8f,
    2.04891858946906374183e-7f,   2.89137052083475648297e-6f,
    6.88975834691682398426e-5f,   3.36911647825569408990e-3f,
    8.04490411014108831608e-1f};

inline float unary_expm1_f(float a) {
  if (::metal::abs(a) < 1e-4f) {
    return ::metal::fma(0.5f * a, a, a);
  }
  return ::metal::precise::exp(a) - 1.0f;
}

inline float unary_log1p_f(float x) {
  const float xp1 = 1.0f + x;
  if (xp1 == 1.0f) {
    return x;
  }
  float rc = ::metal::precise::log(xp1);
  if (x > -0.5f && x < 0.5f) {
    rc *= x / (xp1 - 1.0f);
  }
  return rc;
}

inline float unary_chbevl_f(float x, constant const float* coeffs, int len) {
  float b0 = coeffs[0];
  float b1 = 0.0f;
  float b2 = 0.0f;
  for (int i = 1; i < len; ++i) {
    b2 = b1;
    b1 = b0;
    b0 = ::metal::fma(x, b1, coeffs[i] - b2);
  }
  return 0.5f * (b0 - b2);
}

inline float unary_erfinv_f(float y) {
  if (::metal::isnan(y)) {
    return y;
  }
  const float y_abs = ::metal::abs(y);
  if (y_abs > 1.0f) {
    return NAN;
  }
  if (y_abs == 1.0f) {
    return ::metal::copysign(INFINITY, y);
  }
  float x;
  if (y_abs <= 0.7f) {
    const float z = y * y;
    const float num =
        (((-0.140543331f * z + 0.914624893f) * z - 1.645349621f) * z +
         0.886226899f);
    const float den =
        ((((0.012229801f * z - 0.329097515f) * z + 1.442710462f) * z -
          2.118377725f) *
             z +
         1.0f);
    x = y * num / den;
  } else {
    const float z = ::metal::precise::sqrt(
        -::metal::precise::log((1.0f - y_abs) * 0.5f));
    const float num =
        (((1.641345311f * z + 3.429567803f) * z - 1.624906493f) * z -
         1.970840454f);
    const float den = (1.637067800f * z + 3.543889200f) * z + 1.0f;
    x = ::metal::copysign(num, y) / den;
  }
  // One Newton-Raphson polish step with faithful erf_op::apply_f.
  const float deriv = kUnaryTwoOverSqrtPi * ::metal::precise::exp(-x * x);
  if (deriv > 0.0f) {
    x -= (erf_op::apply_f(x) - y) / deriv;
  }
  return x;
}

inline float unary_lgamma_f(float x);

inline float unary_gamma_pos_f(float x) {
  if (x < 0.001f) {
    return 1.0f / (x * (1.0f + 0.5772156649f * x));
  }
  if (x >= 12.0f) {
    return ::metal::precise::exp(unary_lgamma_f(x));
  }
  float y = 1.0f + ::metal::fract(x);
  const float z = y - 1.0f;
  float num = 0.0f;
  float den = 1.0f;
  for (int i = 0; i < 8; ++i) {
    num = (num + kGammaNumC[i]) * z;
    den = den * z + kGammaDenC[i];
  }
  float result = num / den + 1.0f;
  if (x < 1.0f) {
    result /= z;
  } else {
    const int n = static_cast<int>(::metal::floor(x));
    for (int i = 1; i < n; ++i) {
      result *= y;
      y += 1.0f;
    }
  }
  return result;
}

inline float unary_lgamma_f(float x) {
  if (::metal::isnan(x)) {
    return x;
  }
  if (::metal::isinf(x)) {
    return INFINITY;
  }
  const float abs_x = ::metal::abs(x);
  if (abs_x == 0.0f) {
    return INFINITY;
  }
  if (x < 0.0f && x == ::metal::trunc(x)) {
    return INFINITY;
  }
  float rc;
  if (abs_x < 12.0f) {
    rc = ::metal::precise::log(::metal::abs(unary_gamma_pos_f(abs_x)));
  } else {
    const float z = 1.0f / (abs_x * abs_x);
    float sum = kLgammaSeriesC[7];
    for (int i = 6; i >= 0; --i) {
      sum = ::metal::fma(sum, z, kLgammaSeriesC[i]);
    }
    rc = (abs_x - 0.5f) * ::metal::precise::log(abs_x) - abs_x +
         kUnaryHalfLogTwoPi + (sum / abs_x);
  }
  if (x >= 0.0f) {
    return rc;
  }
  const float log_arg = abs_x * ::metal::abs(::metal::sinpi(abs_x));
  return kUnaryLogPi - rc - ::metal::precise::log(log_arg);
}

inline float unary_digamma_pos_f(float v) {
  float r = 0.0f;
  while (v < 10.0f) {
    r -= 1.0f / v;
    v += 1.0f;
  }
  if (v == 10.0f) {
    return r + 2.25175258906672110764f;
  }
  float y = 0.0f;
  if (v < 1.0e17f) {
    const float z = 1.0f / (v * v);
    y = kDigammaAsympA[0];
    for (int i = 1; i < 7; ++i) {
      y = ::metal::fma(y, z, kDigammaAsympA[i]);
    }
    y *= z;
  }
  return r + ::metal::precise::log(v) - (0.5f / v) - y;
}

inline float unary_digamma_f(float v) {
  if (::metal::isnan(v)) {
    return v;
  }
  if (v == 0.0f) {
    return ::metal::copysign(INFINITY, -v);
  }
  if (v < 0.0f) {
    if (v == ::metal::trunc(v)) {
      return NAN;
    }
    const float frac = ::metal::fract(v);
    return unary_digamma_pos_f(1.0f - v) -
           kUnaryPi * (::metal::cospi(frac) / ::metal::sinpi(frac));
  }
  return unary_digamma_pos_f(v);
}

inline float unary_i0_f(float x_in) {
  if (::metal::isnan(x_in)) {
    return x_in;
  }
  const float x = ::metal::abs(x_in);
  if (::metal::isinf(x)) {
    return INFINITY;
  }
  if (x <= 8.0f) {
    const float y = x * 0.5f - 2.0f;
    return ::metal::precise::exp(x) * unary_chbevl_f(y, kI0ChebA, 30);
  }
  return (::metal::precise::exp(x) * unary_chbevl_f(32.0f / x - 2.0f, kI0ChebB, 25)) /
         ::metal::precise::sqrt(x);
}

// Predicate op_id: 0=isnan, 1=isinf, 2=isposinf, 3=isneginf, 4=signbit.
inline bool eval_float_pred(float a, uint op_id) {
  switch (op_id) {
    case 0u:
      return ::metal::isnan(a);
    case 1u:
      return ::metal::isinf(a);
    case 2u:
      return a == INFINITY;
    case 3u:
      return a == -INFINITY;
    case 4u:
      return ::metal::signbit(a);
    default:
      return false;
  }
}

struct PredParams {
  uint numel;
  uint op_id;
};

template <typename T>
kernel void unary_pred_dense(device bool* out [[buffer(0)]],
                             device const T* src [[buffer(1)]],
                             constant PredParams& p [[buffer(2)]],
                             uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint op = p.op_id;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = eval_float_pred(static_cast<float>(src[first + j]), op);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = eval_float_pred(static_cast<float>(src[i]), op);
    }
  }
}

template <typename T>
kernel void int_signbit_dense(device bool* out [[buffer(0)]],
                              device const T* src [[buffer(1)]],
                              constant uint& numel [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = src[first + j] < static_cast<T>(0);
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = src[i] < static_cast<T>(0);
    }
  }
}

#define REGISTER_UNARY_PRED(DTYPE)                                       \
  template [[host_name("unary_pred_dense_" #DTYPE)]] kernel void         \
  unary_pred_dense<DTYPE>(device bool * out [[buffer(0)]],               \
                          device const DTYPE * src [[buffer(1)]],        \
                          constant PredParams & p [[buffer(2)]],         \
                          uint tid [[thread_position_in_grid]]);

#define REGISTER_INT_SIGNBIT(DTYPE)                                      \
  template [[host_name("int_signbit_dense_" #DTYPE)]] kernel void        \
  int_signbit_dense<DTYPE>(device bool * out [[buffer(0)]],              \
                           device const DTYPE * src [[buffer(1)]],       \
                           constant uint & numel [[buffer(2)]],          \
                           uint tid [[thread_position_in_grid]]);

REGISTER_UNARY_PRED(float)
REGISTER_UNARY_PRED(half)
REGISTER_UNARY_PRED(bfloat)

REGISTER_INT_SIGNBIT(char)
REGISTER_INT_SIGNBIT(short)
REGISTER_INT_SIGNBIT(int)
REGISTER_INT_SIGNBIT(long)

// Extended unary math/activation dispatch (flag = op_id 0..19).
template <typename T>
inline float eval_unary_ext(float a, constant ActParam4& p) {
  switch (p.flag) {
    case 0u:  // exp2
      return ::metal::precise::exp2(a);
    case 1u: {  // sinc
      if (a == 0.0f) {
        return 1.0f;
      }
      const float px = kUnaryPi * a;
      return ::metal::precise::sin(px) / px;
    }
    case 2u:  // deg2rad
      return a * kUnaryDeg2Rad;
    case 3u:  // rad2deg
      return a * kUnaryRad2Deg;
    case 4u:  // sec
      return 1.0f / ::metal::precise::cos(a);
    case 5u:  // csc
      return 1.0f / ::metal::precise::sin(a);
    case 6u:  // cot
      return ::metal::precise::cos(a) / ::metal::precise::sin(a);
    case 7u:  // selu
      return a > 0.0f ? (kSeluScale * a) : (kSeluAlphaScale * unary_expm1_f(a));
    case 8u:  // relu6
      return ::metal::isnan(a) ? a : ::metal::clamp(a, 0.0f, 6.0f);
    case 9u: {  // log_sigmoid
      const float z = ::metal::min(a, 0.0f);
      return z - unary_log1p_f(::metal::precise::exp(-::metal::abs(a)));
    }
    case 10u:  // threshold
      return a <= p.p0 ? p.p1 : a;
    case 11u: {  // hardshrink (p0 pre-rounded to T on host)
      const float lim = p.p0;
      return (a >= -lim && a <= lim) ? 0.0f : a;
    }
    case 12u: {  // softshrink (p0 pre-rounded to T on host)
      const float lim = p.p0;
      if (a > lim) {
        return a - lim;
      }
      if (a < -lim) {
        return a + lim;
      }
      return a * 0.0f;
    }
    case 13u: {  // logit (p0 < 0 => no eps)
      float x = a;
      if (!::metal::isnan(x) && p.p0 >= 0.0f) {
        x = ::metal::clamp(x, p.p0, 1.0f - p.p0);
      }
      return ::metal::precise::log(x / (1.0f - x));
    }
    case 14u: {  // nan_to_num (p0=nan, p1=posinf, p2=neginf)
      if (::metal::isnan(a)) {
        return p.p0;
      }
      if (a == INFINITY) {
        return p.p1;
      }
      if (a == -INFINITY) {
        return p.p2;
      }
      return a;
    }
    case 15u:  // erfinv
      return unary_erfinv_f(a);
    case 16u:  // lgamma
      return unary_lgamma_f(a);
    case 17u:  // digamma
      return unary_digamma_f(a);
    case 18u:  // i0
      return unary_i0_f(a);
    case 19u:  // fused_mul_add_scalar
      return ::metal::fma(a, p.p0, p.p1);
    default:
      return a;
  }
}

template <typename T>
kernel void unary_ext_dense(device T* out [[buffer(0)]],
                            device const T* src [[buffer(1)]],
                            constant ActParam4& p [[buffer(2)]],
                            uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] =
          static_cast<T>(eval_unary_ext<T>(static_cast<float>(src[first + j]), p));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(eval_unary_ext<T>(static_cast<float>(src[i]), p));
    }
  }
}

// Extended activation backward (flag: 0=log_sigmoid_bwd, 1=shrink_bwd, 2=logit_bwd).
template <typename T>
inline float eval_act_bwd_ext(float dy, float x, constant ActParam4& p) {
  switch (p.flag) {
    case 0u: {  // log_sigmoid_backward
      if (x >= 0.0f) {
        const float emx = ::metal::precise::exp(-x);
        return dy * (emx / (1.0f + emx));
      }
      return dy / (1.0f + ::metal::precise::exp(x));
    }
    case 1u: {  // hardshrink_backward & softshrink_backward (p0 pre-rounded on host)
      const float lim = p.p0;
      return (x >= -lim && x <= lim) ? 0.0f : dy;
    }
    case 2u: {  // logit_backward (p0 < 0 => no eps; p0 pre-rounded on host)
      if (::metal::isnan(x)) {
        return NAN;
      }
      if (p.p0 < 0.0f) {
        if (x < 0.0f || x > 1.0f) {
          return NAN;
        }
        if (x == 0.0f || x == 1.0f) {
          return dy * INFINITY;
        }
        return dy / (x * (1.0f - x));
      }
      const float lo = p.p0;
      const float hi = 1.0f - lo;
      if (x < lo || x > hi) {
        return 0.0f;
      }
      if (x == 0.0f || x == 1.0f) {
        return dy * INFINITY;
      }
      return dy / (x * (1.0f - x));
    }
    default:
      return dy;
  }
}

template <typename T>
kernel void act_bwd_ext_dense(device T* out [[buffer(0)]],
                              device const T* grad_out [[buffer(1)]],
                              device const T* self [[buffer(2)]],
                              constant ActParam4& p [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(eval_act_bwd_ext<T>(
          static_cast<float>(grad_out[first + j]),
          static_cast<float>(self[first + j]), p));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(eval_act_bwd_ext<T>(
          static_cast<float>(grad_out[i]), static_cast<float>(self[i]), p));
    }
  }
}

#define REGISTER_UNARY_EXT(DTYPE)                                       \
  template [[host_name("unary_ext_dense_" #DTYPE)]] kernel void         \
  unary_ext_dense<DTYPE>(device DTYPE * out [[buffer(0)]],              \
                         device const DTYPE * src [[buffer(1)]],        \
                         constant ActParam4 & p [[buffer(2)]],          \
                         uint tid [[thread_position_in_grid]]);         \
  template [[host_name("act_bwd_ext_dense_" #DTYPE)]] kernel void       \
  act_bwd_ext_dense<DTYPE>(device DTYPE * out [[buffer(0)]],            \
                           device const DTYPE * grad_out [[buffer(1)]], \
                           device const DTYPE * self [[buffer(2)]],     \
                           constant ActParam4 & p [[buffer(3)]],        \
                           uint tid [[thread_position_in_grid]]);

REGISTER_UNARY_EXT(float)
REGISTER_UNARY_EXT(half)
REGISTER_UNARY_EXT(bfloat)

// ---------------------------------------------------------------------------
// Special unary math, frexp, forward-mode dual unary AD, and SNN LIF kernels
// ---------------------------------------------------------------------------

inline bool sp_isnan_f(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool sp_isinf_f(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

inline bool sp_isposinf_f(float x) {
  return as_type<uint>(x) == 0x7F800000u;
}

inline bool sp_isneginf_f(float x) {
  return as_type<uint>(x) == 0xFF800000u;
}

inline float sp_polevl_f(float x, constant const float* coeffs, int deg) {
  float acc = coeffs[0];
  for (int i = 1; i <= deg; ++i) {
    acc = ::metal::fma(acc, x, coeffs[i]);
  }
  return acc;
}

constant constexpr float kAiryAN[8] = {
    +3.46538101525629032477e-01f, +1.20075952739645805542e+01f,
    +7.62796053615234516538e+01f, +1.68089224934630576269e+02f,
    +1.59756391350164413639e+02f, +7.05360906840444183113e+01f,
    +1.40264691163389668864e+01f, +9.99999999999999995305e-01f};
constant constexpr float kAiryAD[8] = {
    +5.67594532638770212846e-01f, +1.47562562584847203173e+01f,
    +8.45138970141474626562e+01f, +1.77318088145400459522e+02f,
    +1.64234692871529701831e+02f, +7.14778400825575695274e+01f,
    +1.40959135607834029598e+01f, +1.00000000000000000470e+00f};
constant constexpr float kAiryAFN[9] = {
    -1.31696323418331795333e-01f, -6.26456544431912369773e-01f,
    -6.93158036036933542233e-01f, -2.79779981545119124951e-01f,
    -4.91900132609500318020e-02f, -4.06265923594885404393e-03f,
    -1.59276496239262096340e-04f, -2.77649108155232920844e-06f,
    -1.67787698489114633780e-08f};
constant constexpr float kAiryAFD[9] = {
    +1.33560420706553243746e+01f, +3.26825032795224613948e+01f,
    +2.67367040941499554804e+01f, +9.18707402907259625840e+00f,
    +1.47529146771666414581e+00f, +1.15687173795188044134e-01f,
    +4.40291641615211203805e-03f, +7.54720348287414296618e-05f,
    +4.51850092970580378464e-07f};
constant constexpr float kAiryAGN[11] = {
    +1.97339932091685679179e-02f, +3.91103029615688277255e-01f,
    +1.06579897599595591108e+00f, +9.39169229816650230044e-01f,
    +3.51465656105547619242e-01f, +6.33888919628925490927e-02f,
    +5.85804113048388458567e-03f, +2.82851600836737019778e-04f,
    +6.98793669997260967291e-06f, +8.11789239554389293311e-08f,
    +3.41551784765923618484e-10f};
constant constexpr float kAiryAGD[10] = {
    +9.30892908077441974853e+00f, +1.98352928718312140417e+01f,
    +1.55646628932864612953e+01f, +5.47686069422975497931e+00f,
    +9.54293611618961883998e-01f, +8.64580826352392193095e-02f,
    +4.12656523824222607191e-03f, +1.01259085116509135510e-04f,
    +1.17166733214413521882e-06f, +4.91834570062930015649e-09f};

constant constexpr float kBessel0PP[7] = {
    +7.96936729297347051624e-04f, +8.28352392107440799803e-02f,
    +1.23953371646414299388e+00f, +5.44725003058768775090e+00f,
    +8.74716500199817011941e+00f, +5.30324038235394892183e+00f,
    +9.99999999999999997821e-01f};
constant constexpr float kBessel0PQ[7] = {
    +9.24408810558863637013e-04f, +8.56288474354474431428e-02f,
    +1.25352743901058953537e+00f, +5.47097740330417105182e+00f,
    +8.76190883237069594232e+00f, +5.30605288235394617618e+00f,
    +1.00000000000000000218e+00f};
constant constexpr float kBessel0QP[8] = {
    -1.13663838898469149931e-02f, -1.28252718670509318512e+00f,
    -1.95539544257735972385e+01f, -9.32060152123768231369e+01f,
    -1.77681167980488050595e+02f, -1.47077505154951170175e+02f,
    -5.14105326766599330220e+01f, -6.05014350600728481186e+00f};
constant constexpr float kBessel0QQ[7] = {
    +6.43178256118178023184e+01f, +8.56430025976980587198e+02f,
    +3.88240183605401609683e+03f, +7.24046774195652478189e+03f,
    +5.93072701187316984827e+03f, +2.06209331660327847417e+03f,
    +2.42005740240291393179e+02f};
constant constexpr float kBesselJ0RP[4] = {
    -4.79443220978201773821e+09f, +1.95617491946556577543e+12f,
    -2.49248344360967716204e+14f, +9.70862251047306323952e+15f};
constant constexpr float kBesselJ0RQ[8] = {
    +4.99563147152651017219e+02f, +1.73785401676374683123e+05f,
    +4.84409658339962045305e+07f, +1.11855537045356834862e+10f,
    +2.11277520115489217587e+12f, +3.10518229857422583814e+14f,
    +3.18121955943204943306e+16f, +1.71086294081043136091e+18f};
constant constexpr float kBesselY0YP[8] = {
    +1.55924367855235737965e+04f, -1.46639295903971606143e+07f,
    +5.43526477051876500413e+09f, -9.82136065717911466409e+11f,
    +8.75906394395366999549e+13f, -3.46628303384729719441e+15f,
    +4.42733268572569800351e+16f, -1.84950800436986690637e+16f};
constant constexpr float kBesselY0YQ[7] = {
    +1.04128353664259848412e+03f, +6.26107330137134956842e+05f,
    +2.68919633393814121987e+08f, +8.64002487103935000337e+10f,
    +2.02979612750105546709e+13f, +3.17157752842975028269e+15f,
    +2.50596256172653059228e+17f};

constant constexpr float kBessel1PP[7] = {
    +7.62125616208173112003e-04f, +7.31397056940917570436e-02f,
    +1.12719608129684925192e+00f, +5.11207951146807644818e+00f,
    +8.42404590141772420927e+00f, +5.21451598682361504063e+00f,
    +1.00000000000000000254e+00f};
constant constexpr float kBessel1PQ[7] = {
    +5.71323128072548699714e-04f, +6.88455908754495404082e-02f,
    +1.10514232634061696926e+00f, +5.07386386128601488557e+00f,
    +8.39985554327604159757e+00f, +5.20982848682361821619e+00f,
    +9.99999999999999997461e-01f};
constant constexpr float kBessel1QP[8] = {
    +5.10862594750176621635e-02f, +4.98213872951233449420e+00f,
    +7.58238284132545283818e+01f, +3.66779609360150777800e+02f,
    +7.10856304998926107277e+02f, +5.97489612400613639965e+02f,
    +2.11688757100572135698e+02f, +2.52070205858023719784e+01f};
constant constexpr float kBessel1QQ[7] = {
    +7.42373277035675149943e+01f, +1.05644886038262816351e+03f,
    +4.98641058337653607651e+03f, +9.56231892404756170795e+03f,
    +7.99704160447350683650e+03f, +2.82619278517639096600e+03f,
    +3.36093607810698293419e+02f};
constant constexpr float kBesselJ1RP[4] = {
    -8.99971225705559398224e+08f, +4.52228297998194034323e+11f,
    -7.27494245221818276015e+13f, +3.68295732863852883286e+15f};
constant constexpr float kBesselJ1RQ[8] = {
    +6.20836478118054335476e+02f, +2.56987256757748830383e+05f,
    +8.35146791431949253037e+07f, +2.21511595479792499675e+10f,
    +4.74914122079991414898e+12f, +7.84369607876235854894e+14f,
    +8.95222336184627338078e+16f, +5.32278620332680085395e+18f};
constant constexpr float kBesselY1YP[6] = {
    +1.26320474790178026440e+09f, -6.47355876379160291031e+11f,
    +1.14509511541823727583e+14f, -8.12770255501325109621e+15f,
    +2.02439475713594898196e+17f, -7.78877196265950026825e+17f};
constant constexpr float kBesselY1YQ[8] = {
    +5.94301592346128195359e+02f, +2.35564092943068577943e+05f,
    +7.34811944459721705660e+07f, +1.87601316108706159478e+10f,
    +3.88231277496238566008e+12f, +6.20557727146953693363e+14f,
    +6.87141087355300489866e+16f, +3.97270608116560655612e+18f};

constant constexpr float kI1ChebA[29] = {
    +2.77791411276104639959e-18f, -2.11142121435816608115e-17f,
    +1.55363195773620046921e-16f, -1.10559694773538630805e-15f,
    +7.60068429473540693410e-15f, -5.04218550472791168711e-14f,
    +3.22379336594557470981e-13f, -1.98397439776494371520e-12f,
    +1.17361862988909016308e-11f, -6.66348972350202774223e-11f,
    +3.62559028155211703701e-10f, -1.88724975172282928790e-09f,
    +9.38153738649577178388e-09f, -4.44505912879632808065e-08f,
    +2.00329475355213526229e-07f, -8.56872026469545474066e-07f,
    +3.47025130813767847674e-06f, -1.32731636560394358279e-05f,
    +4.78156510755005422638e-05f, -1.61760815825896745588e-04f,
    +5.12285956168575772895e-04f, -1.51357245063125314899e-03f,
    +4.15642294431288815669e-03f, -1.05640848946261981558e-02f,
    +2.47264490306265168283e-02f, -5.29459812080949914269e-02f,
    +1.02643658689847095384e-01f, -1.76416518357834055153e-01f,
    +2.52587186443633654823e-01f};
constant constexpr float kI1ChebB[25] = {
    +7.51729631084210481353e-18f, +4.41434832307170791151e-18f,
    -4.65030536848935832153e-17f, -3.20952592199342395980e-17f,
    +2.96262899764595013876e-16f, +3.30820231092092828324e-16f,
    -1.88035477551078244854e-15f, -3.81440307243700780478e-15f,
    +1.04202769841288027642e-14f, +4.27244001671195135429e-14f,
    -2.10154184277266431302e-14f, -4.08355111109219731823e-13f,
    -7.19855177624590851209e-13f, +2.03562854414708950722e-12f,
    +1.41258074366137813316e-11f, +3.25260358301548823856e-11f,
    -1.89749581235054123450e-11f, -5.58974346219658380687e-10f,
    -3.83538038596423702205e-09f, -2.63146884688951950684e-08f,
    -2.51223623787020892529e-07f, -3.88256480887769039346e-06f,
    -1.10588938762623716291e-04f, -9.76109749136146840777e-03f,
    +7.78576235018280120474e-01f};

constant constexpr float kK0ChebA[10] = {
    +1.37446543561352307156e-16f, +4.25981614279661018399e-14f,
    +1.03496952576338420167e-11f, +1.90451637722020886025e-09f,
    +2.53479107902614945675e-07f, +2.28621210311945178607e-05f,
    +1.26461541144692592338e-03f, +3.59799365153615016266e-02f,
    +3.44289899924628486886e-01f, -5.35327393233902768720e-01f};
constant constexpr float kK0ChebB[25] = {
    +5.30043377268626276149e-18f, -1.64758043015242134646e-17f,
    +5.21039150503902756861e-17f, -1.67823109680541210385e-16f,
    +5.51205597852431940784e-16f, -1.84859337734377901440e-15f,
    +6.34007647740507060557e-15f, -2.22751332699166985548e-14f,
    +8.03289077536357521100e-14f, -2.98009692317273043925e-13f,
    +1.14034058820847496303e-12f, -4.51459788337394416547e-12f,
    +1.85594911495471785253e-11f, -7.95748924447710747776e-11f,
    +3.57739728140030116597e-10f, -1.69753450938905987466e-09f,
    +8.57403401741422608519e-09f, -4.66048989768794782956e-08f,
    +2.76681363944501510342e-07f, -1.83175552271911948767e-06f,
    +1.39498137188764993662e-05f, -1.28495495816278026384e-04f,
    +1.56988388573005337491e-03f, -3.14481013119645005427e-02f,
    +2.44030308206595545468e+00f};

constant constexpr float kK1ChebA[11] = {
    -7.02386347938628759343e-18f, -2.42744985051936593393e-15f,
    -6.66690169419932900609e-13f, -1.41148839263352776110e-10f,
    -2.21338763073472585583e-08f, -2.43340614156596823496e-06f,
    -1.73028895751305206302e-04f, -6.97572385963986435018e-03f,
    -1.22611180822657148235e-01f, -3.53155960776544875667e-01f,
    +1.52530022733894777053e+00f};
constant constexpr float kK1ChebB[25] = {
    -5.75674448366501715755e-18f, +1.79405087314755922667e-17f,
    -5.68946255844285935196e-17f, +1.83809354436663880070e-16f,
    -6.05704724837331885336e-16f, +2.03870316562433424052e-15f,
    -7.01983709041831346144e-15f, +2.47715442448130437068e-14f,
    -8.97670518232499435011e-14f, +3.34841966607842919884e-13f,
    -1.28917396095102890680e-12f, +5.13963967348173025100e-12f,
    -2.12996783842756842877e-11f, +9.21831518760500529508e-11f,
    -4.19035475934189648750e-10f, +2.01504975519703286596e-09f,
    -1.03457624656780970260e-08f, +5.74108412545004946722e-08f,
    -3.50196060308781257119e-07f, +2.40648494783721712015e-06f,
    -1.93619797416608296024e-05f, +1.95215518471351631108e-04f,
    -2.85781685962277938680e-03f, +1.03923736576817238437e-01f,
    +2.72062619048444266945e+00f};

constant constexpr float kNdtriP0[5] = {
    -5.99633501014107895267e+01f, 9.80010754185999661536e+01f,
    -5.66762857469070293439e+01f, 1.39312609387279679503e+01f,
    -1.23916583867381258016e+00f};
constant constexpr float kNdtriQ0[9] = {
    1.00000000000000000000e+00f,  1.95448858338141759834e+00f,
    4.67627912898881538453e+00f,  8.63602421390890590575e+01f,
    -2.25462687854119370527e+02f, 2.00260212380060660359e+02f,
    -8.20372256168333339912e+01f, 1.59056225126211695515e+01f,
    -1.18331621121330003142e+00f};
constant constexpr float kNdtriP1[9] = {
    4.05544892305962419923e+00f,  3.15251094599893866154e+01f,
    5.71628192246421288162e+01f,  4.40805073893200834700e+01f,
    1.46849561928858024014e+01f,  2.18663306850790267539e+00f,
    -1.40256079171354495875e-01f, -3.50424626827848203418e-02f,
    -8.57456785154685413611e-04f};
constant constexpr float kNdtriQ1[9] = {
    1.00000000000000000000e+00f,  1.57799883256466749731e+01f,
    4.53907635128879210584e+01f,  4.13172038254672030440e+01f,
    1.50425385692907503408e+01f,  2.50464946208309415979e+00f,
    -1.42182922854787788574e-01f, -3.80806407691578277194e-02f,
    -9.33259480895457427372e-04f};
constant constexpr float kNdtriP2[9] = {
    3.23774891776946035970e+00f, 6.91522889068984211695e+00f,
    3.93881025292474443415e+00f, 1.33303460815807542389e+00f,
    2.01485389549179081538e-01f, 1.23716634817820021358e-02f,
    3.01581553508235416007e-04f, 2.65806974686737550832e-06f,
    6.23974539184983293730e-09f};
constant constexpr float kNdtriQ2[9] = {
    1.00000000000000000000e+00f, 6.02427039364742014255e+00f,
    3.67983563856160859403e+00f, 1.37702099489081330271e+00f,
    2.16236993594496635890e-01f, 1.34204006088543189037e-02f,
    3.28014464682127739104e-04f, 2.89247864745380683936e-06f,
    6.79019408009981274425e-09f};

constant constexpr float kZetaBernoulliU[12] = {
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
    -7.1661652561756670113e18f};

constant constexpr float kErfcxTab[100][5] = {
    {0.70878032454106438663e-3f, 0.71234091047026302958e-3f, 0.35779077297597742384e-5f, 0.17403143962587937815e-7f, 0.81710660047307788845e-10f},
    {0.21479143208285144230e-2f, 0.72686402367379996033e-3f, 0.36843175430938995552e-5f, 0.18071841272149201685e-7f, 0.85496449296040325555e-10f},
    {0.36165255935630175090e-2f, 0.74182092323555510862e-3f, 0.37948319957528242260e-5f, 0.18771627021793087350e-7f, 0.89484715122415089123e-10f},
    {0.51154983860031979264e-2f, 0.75722840734791660540e-3f, 0.39096425726735703941e-5f, 0.19504168704300468210e-7f, 0.93687503063178993915e-10f},
    {0.66457513172673049824e-2f, 0.77310406054447454920e-3f, 0.40289510589399439385e-5f, 0.20271233238288381092e-7f, 0.98117631321709100264e-10f},
    {0.82082389970241207883e-2f, 0.78946629611881710721e-3f, 0.41529701552622656574e-5f, 0.21074693344544655714e-7f, 0.10278874108587317989e-9f},
    {0.98039537275352193165e-2f, 0.80633440108342840956e-3f, 0.42819241329736982942e-5f, 0.21916534346907168612e-7f, 0.10771535136565470914e-9f},
    {0.11433927298290302370e-1f, 0.82372858383196561209e-3f, 0.44160495311765438816e-5f, 0.22798861426211986056e-7f, 0.11291291745879239736e-9f},
    {0.13099232878814653979e-1f, 0.84167002467906968214e-3f, 0.45555958988457506002e-5f, 0.23723907357214175198e-7f, 0.11839789326602695603e-9f},
    {0.14800987015587535621e-1f, 0.86018092946345943214e-3f, 0.47008265848816866105e-5f, 0.24694040760197315333e-7f, 0.12418779768752299093e-9f},
    {0.16540351739394069380e-1f, 0.87928458641241463952e-3f, 0.48520195793001753903e-5f, 0.25711774900881709176e-7f, 0.13030128534230822419e-9f},
    {0.18318536789842392647e-1f, 0.89900542647891721692e-3f, 0.50094684089553365810e-5f, 0.26779777074218070482e-7f, 0.13675822186304615566e-9f},
    {0.20136801964214276775e-1f, 0.91936908737673676012e-3f, 0.51734830914104276820e-5f, 0.27900878609710432673e-7f, 0.14357976402809042257e-9f},
    {0.21996459598282740954e-1f, 0.94040248155366777784e-3f, 0.53443911508041164739e-5f, 0.29078085538049374673e-7f, 0.15078844500329731137e-9f},
    {0.23898877187226319502e-1f, 0.96213386835900177540e-3f, 0.55225386998049012752e-5f, 0.30314589961047687059e-7f, 0.15840826497296335264e-9f},
    {0.25845480155298518485e-1f, 0.98459293067820123389e-3f, 0.57082915920051843672e-5f, 0.31613782169164830118e-7f, 0.16646478745529630813e-9f},
    {0.27837754783474696598e-1f, 0.10078108563256892757e-2f, 0.59020366493792212221e-5f, 0.32979263553246520417e-7f, 0.17498524159268458073e-9f},
    {0.29877251304899307550e-1f, 0.10318204245057349310e-2f, 0.61041829697162055093e-5f, 0.34414860359542720579e-7f, 0.18399863072934089607e-9f},
    {0.31965587178596443475e-1f, 0.10566560976716574401e-2f, 0.63151633192414586770e-5f, 0.35924638339521924242e-7f, 0.19353584758781174038e-9f},
    {0.34104450552588334840e-1f, 0.10823541191350532574e-2f, 0.65354356159553934436e-5f, 0.37512918348533521149e-7f, 0.20362979635817883229e-9f},
    {0.36295603928292425716e-1f, 0.11089526167995268200e-2f, 0.67654845095518363577e-5f, 0.39184292949913591646e-7f, 0.21431552202133775150e-9f},
    {0.38540888038840509795e-1f, 0.11364917134175420009e-2f, 0.70058230641246312003e-5f, 0.40943644083718586939e-7f, 0.22563034723692881631e-9f},
    {0.40842225954785960651e-1f, 0.11650136437945673891e-2f, 0.72569945502343006619e-5f, 0.42796161861855042273e-7f, 0.23761401711005024162e-9f},
    {0.43201627431540222422e-1f, 0.11945628793917272199e-2f, 0.75195743532849206263e-5f, 0.44747364553960993492e-7f, 0.25030885216472953674e-9f},
    {0.45621193513810471438e-1f, 0.12251862608067529503e-2f, 0.77941720055551920319e-5f, 0.46803119830954460212e-7f, 0.26375990983978426273e-9f},
    {0.48103121413299865517e-1f, 0.12569331386432195113e-2f, 0.80814333496367673980e-5f, 0.48969667335682018324e-7f, 0.27801515481905748484e-9f},
    {0.50649709676983338501e-1f, 0.12898555233099055810e-2f, 0.83820428414568799654e-5f, 0.51253642652551838659e-7f, 0.29312563849675507232e-9f},
    {0.53263363664388864181e-1f, 0.13240082443256975769e-2f, 0.86967260015007658418e-5f, 0.53662102750396795566e-7f, 0.30914568786634796807e-9f},
    {0.55946601353500013794e-1f, 0.13594491197408190706e-2f, 0.90262520233016380987e-5f, 0.56202552975056695376e-7f, 0.32613310410503135996e-9f},
    {0.58702059496154081813e-1f, 0.13962391363223647892e-2f, 0.93714365487312784270e-5f, 0.58882975670265286526e-7f, 0.34414937110591753387e-9f},
    {0.61532500145144778048e-1f, 0.14344426411912015247e-2f, 0.97331446201016809696e-5f, 0.61711860507347175097e-7f, 0.36325987418295300221e-9f},
    {0.64440817576653297993e-1f, 0.14741275456383131151e-2f, 0.10112293819576437838e-4f, 0.64698236605933246196e-7f, 0.38353412915303665586e-9f},
    {0.67430045633130393282e-1f, 0.15153655418916540370e-2f, 0.10509857606888328667e-4f, 0.67851706529363332855e-7f, 0.40504602194811140006e-9f},
    {0.70503365513338850709e-1f, 0.15582323336495709827e-2f, 0.10926868866865231089e-4f, 0.71182482239613507542e-7f, 0.42787405890153386710e-9f},
    {0.73664114037944596353e-1f, 0.16028078812438820413e-2f, 0.11364423678778207991e-4f, 0.74701423097423182009e-7f, 0.45210162777476488324e-9f},
    {0.76915792420819562379e-1f, 0.16491766623447889354e-2f, 0.11823685320041302169e-4f, 0.78420075993781544386e-7f, 0.47781726956916478925e-9f},
    {0.80262075578094612819e-1f, 0.16974279491709504117e-2f, 0.12305888517309891674e-4f, 0.82350717698979042290e-7f, 0.50511496109857113929e-9f},
    {0.83706822008980357446e-1f, 0.17476561032212656962e-2f, 0.12812343958540763368e-4f, 0.86506399515036435592e-7f, 0.53409440823869467453e-9f},
    {0.87254084284461718231e-1f, 0.17999608886001962327e-2f, 0.13344443080089492218e-4f, 0.90900994316429008631e-7f, 0.56486134972616465316e-9f},
    {0.90908120182172748487e-1f, 0.18544478050657699758e-2f, 0.13903663143426120077e-4f, 0.95549246062549906177e-7f, 0.59752787125242054315e-9f},
    {0.94673404508075481121e-1f, 0.19112284419887303347e-2f, 0.14491572616545004930e-4f, 0.10046682186333613697e-6f, 0.63221272959791000515e-9f},
    {0.98554641648004456555e-1f, 0.19704208544725622126e-2f, 0.15109836875625443935e-4f, 0.10567036667675984067e-6f, 0.66904168640019354565e-9f},
    {0.10255677889470089531e0f, 0.20321499629472857418e-2f, 0.15760224242962179564e-4f, 0.11117756071353507391e-6f, 0.70814785110097658502e-9f},
    {0.10668502059865093318e0f, 0.20965479776148731610e-2f, 0.16444612377624983565e-4f, 0.11700717962026152749e-6f, 0.74967203250938418991e-9f},
    {0.11094484319386444474e0f, 0.21637548491908170841e-2f, 0.17164995035719657111e-4f, 0.12317915750735938089e-6f, 0.79376309831499633734e-9f},
    {0.11534201115268804714e0f, 0.22339187474546420375e-2f, 0.17923489217504226813e-4f, 0.12971465288245997681e-6f, 0.84057834180389073587e-9f},
    {0.11988259392684094740e0f, 0.23071965691918689601e-2f, 0.18722342718958935446e-4f, 0.13663611754337957520e-6f, 0.89028385488493287005e-9f},
    {0.12457298393509812907e0f, 0.23837544771809575380e-2f, 0.19563942105711612475e-4f, 0.14396736847739470782e-6f, 0.94305490646459247016e-9f},
    {0.12941991566142438816e0f, 0.24637684719508859484e-2f, 0.20450821127475879816e-4f, 0.15173366280523906622e-6f, 0.99907632506389027739e-9f},
    {0.13443048593088696613e0f, 0.25474249981080823877e-2f, 0.21385669591362915223e-4f, 0.15996177579900443030e-6f, 0.10585428844575134013e-8f},
    {0.13961217543434561353e0f, 0.26349215871051761416e-2f, 0.22371342712572567744e-4f, 0.16868008199296822247e-6f, 0.11216596910444996246e-8f},
    {0.14497287157673800690e0f, 0.27264675383982439814e-2f, 0.23410870961050950197e-4f, 0.17791863939526376477e-6f, 0.11886425714330958106e-8f},
    {0.15052089272774618151e0f, 0.28222846410136238008e-2f, 0.24507470422713397006e-4f, 0.18770927679626136909e-6f, 0.12597184587583370712e-8f},
    {0.15626501395774612325e0f, 0.29226079376196624949e-2f, 0.25664553693768450545e-4f, 0.19808568415654461964e-6f, 0.13351257759815557897e-8f},
    {0.16221449434620737567e0f, 0.30276865332726475672e-2f, 0.26885741326534564336e-4f, 0.20908350604346384143e-6f, 0.14151148144240728728e-8f},
    {0.16837910595412130659e0f, 0.31377844510793082301e-2f, 0.28174873844911175026e-4f, 0.22074043807045782387e-6f, 0.14999481055996090039e-8f},
    {0.17476916455659369953e0f, 0.32531815370903068316e-2f, 0.29536024347344364074e-4f, 0.23309632627767074202e-6f, 0.15899007843582444846e-8f},
    {0.18139556223643701364e0f, 0.33741744168096996041e-2f, 0.30973511714709500836e-4f, 0.24619326937592290996e-6f, 0.16852609412267750744e-8f},
    {0.18826980194443664549e0f, 0.35010775057740317997e-2f, 0.32491914440014267480e-4f, 0.26007572375886319028e-6f, 0.17863299617388376116e-8f},
    {0.19540403413693967350e0f, 0.36342240767211326315e-2f, 0.34096085096200907289e-4f, 0.27479061117017637474e-6f, 0.18934228504790032826e-8f},
    {0.20281109560651886959e0f, 0.37739673859323597060e-2f, 0.35791165457592409054e-4f, 0.29038742889416172404e-6f, 0.20068685374849001770e-8f},
    {0.21050455062669334978e0f, 0.39206818613925652425e-2f, 0.37582602289680101704e-4f, 0.30691836231886877385e-6f, 0.21270101645763677824e-8f},
    {0.21849873453703332479e0f, 0.40747643554689586041e-2f, 0.39476163820986711501e-4f, 0.32443839970139918836e-6f, 0.22542053491518680200e-8f},
    {0.22680879990043229327e0f, 0.42366354648628516935e-2f, 0.41477956909656896779e-4f, 0.34300544894502810002e-6f, 0.23888264229264067658e-8f},
    {0.23545076536988703937e0f, 0.44067409206365170888e-2f, 0.43594444916224700881e-4f, 0.36268045617760415178e-6f, 0.25312606430853202748e-8f},
    {0.24444156740777432838e0f, 0.45855530511605787178e-2f, 0.45832466292683085475e-4f, 0.38352752590033030472e-6f, 0.26819103733055603460e-8f},
    {0.25379911500634264643e0f, 0.47735723208650032167e-2f, 0.48199253896534185372e-4f, 0.40561404245564732314e-6f, 0.28411932320871165585e-8f},
    {0.26354234756393613032e0f, 0.49713289477083781266e-2f, 0.50702455036930367504e-4f, 0.42901079254268185722e-6f, 0.30095422058900481753e-8f},
    {0.27369129607732343398e0f, 0.51793846023052643767e-2f, 0.53350152258326602629e-4f, 0.45379208848865015485e-6f, 0.31874057245814381257e-8f},
    {0.28426714781640316172e0f, 0.53983341916695141966e-2f, 0.56150884865255810638e-4f, 0.48003589196494734238e-6f, 0.33752476967570796349e-8f},
    {0.29529231465348519920e0f, 0.56288077305420795663e-2f, 0.59113671189913307427e-4f, 0.50782393781744840482e-6f, 0.35735475025851713168e-8f},
    {0.30679050522528838613e0f, 0.58714723032745403331e-2f, 0.62248031602197686791e-4f, 0.53724185766200945789e-6f, 0.37827999418960232678e-8f},
    {0.31878680111173319425e0f, 0.61270341192339103514e-2f, 0.65564012259707640976e-4f, 0.56837930287837738996e-6f, 0.40035151353392378882e-8f},
    {0.33130773722152622027e0f, 0.63962406646798080903e-2f, 0.69072209592942396666e-4f, 0.60133006661885941812e-6f, 0.42362183765883466691e-8f},
    {0.34438138658041336523e0f, 0.66798829540414007258e-2f, 0.72783795518603561144e-4f, 0.63619220443228800680e-6f, 0.44814499336514453364e-8f},
    {0.35803744972380175583e0f, 0.69787978834882685031e-2f, 0.76710543371454822497e-4f, 0.67306815308917386747e-6f, 0.47397647975845228205e-8f},
    {0.37230734890119724188e0f, 0.72938706896461381003e-2f, 0.80864854542670714092e-4f, 0.71206484718062688779e-6f, 0.50117323769745883805e-8f},
    {0.38722432730555448223e0f, 0.76260375162549802745e-2f, 0.85259785810004603848e-4f, 0.75329383305171327677e-6f, 0.52979361368388119355e-8f},
    {0.40282355354616940667e0f, 0.79762880915029728079e-2f, 0.89909077342438246452e-4f, 0.79687137961956194579e-6f, 0.55989731807360403195e-8f},
    {0.41914223158913787649e0f, 0.83456685186950463538e-2f, 0.94827181359250161335e-4f, 0.84291858561783141014e-6f, 0.59154537751083485684e-8f},
    {0.43621971639463786896e0f, 0.87352841828289495773e-2f, 0.10002929142066799966e-3f, 0.89156148280219880024e-6f, 0.62480008150788597147e-8f},
    {0.45409763548534330981e0f, 0.91463027755548240654e-2f, 0.10553137232446167258e-3f, 0.94293113464638623798e-6f, 0.65972492312219959885e-8f},
    {0.47282001668512331468e0f, 0.95799574408860463394e-2f, 0.11135019058000067469e-3f, 0.99716373005509038080e-6f, 0.69638453369956970347e-8f},
    {0.49243342227179841649e0f, 0.10037550043909497071e-1f, 0.11750334542845234952e-3f, 0.10544006716188967172e-5f, 0.73484461168242224872e-8f},
    {0.51298708979209258326e0f, 0.10520454564612427224e-1f, 0.12400930037494996655e-3f, 0.11147886579371265246e-5f, 0.77517184550568711454e-8f},
    {0.53453307979101369843e0f, 0.11030120618800726938e-1f, 0.13088741519572269581e-3f, 0.11784797595374515432e-5f, 0.81743383063044825400e-8f},
    {0.55712643071169299478e0f, 0.11568077107929735233e-1f, 0.13815797838036651289e-3f, 0.12456314879260904558e-5f, 0.86169898078969313597e-8f},
    {0.58082532122519320968e0f, 0.12135935999503877077e-1f, 0.14584223996665838559e-3f, 0.13164068573095710742e-5f, 0.90803643355106020163e-8f},
    {0.60569124025293375554e0f, 0.12735396239525550361e-1f, 0.15396244472258863344e-3f, 0.13909744385382818253e-5f, 0.95651595032306228245e-8f},
    {0.63178916494715716894e0f, 0.13368247798287030927e-1f, 0.16254186562762076141e-3f, 0.14695084048334056083e-5f, 0.10072078109604152350e-7f},
    {0.65918774689725319200e0f, 0.14036375850601992063e-1f, 0.17160483760259706354e-3f, 0.15521885688723188371e-5f, 0.10601827031535280590e-7f},
    {0.68795950683174433822e0f, 0.14741765091365869084e-1f, 0.18117679143520433835e-3f, 0.16392004108230585213e-5f, 0.11155116068018043001e-7f},
    {0.71818103808729967036e0f, 0.15486504187117112279e-1f, 0.19128428784550923217e-3f, 0.17307350969359975848e-5f, 0.11732656736113607751e-7f},
    {0.74993321911726254661e0f, 0.16272790364044783382e-1f, 0.20195505163377912645e-3f, 0.18269894883203346953e-5f, 0.12335161021630225535e-7f},
    {0.78330143531283492729e0f, 0.17102934132652429240e-1f, 0.21321800585063327041e-3f, 0.19281661395543913713e-5f, 0.12963340087354341574e-7f},
    {0.81837581041023811832e0f, 0.17979364149044223802e-1f, 0.22510330592753129006e-3f, 0.20344732868018175389e-5f, 0.13617902941839949718e-7f},
    {0.85525144775685126237e0f, 0.18904632212547561026e-1f, 0.23764237370371255638e-3f, 0.21461248251306387979e-5f, 0.14299555071870523786e-7f},
    {0.89402868170849933734e0f, 0.19881418399127202569e-1f, 0.25086793128395995798e-3f, 0.22633402747585233180e-5f, 0.15008997042116532283e-7f},
    {0.93481333942870796363e0f, 0.20912536329780368893e-1f, 0.26481403465998477969e-3f, 0.23863447359754921676e-5f, 0.15746923065472184451e-7f},
    {0.97771701335885035464e0f, 0.22000938572830479551e-1f, 0.27951610702682383001e-3f, 0.25153688325245314530e-5f, 0.16514019547822821453e-7f},
};

inline float sp_airy_ai_f(float x) {
  if (sp_isnan_f(x) || sp_isinf_f(x)) {
    return NAN;
  }
  if (x > 103.892f) {
    return 0.0f;
  }
  if (x < -2.09f) {
    const float sx = ::metal::precise::sqrt(-x);
    const float z = 1.0f / (-2.0f * x * sx / 3.0f);
    const float z2 = z * z;
    const float afn = sp_polevl_f(z2, kAiryAFN, 8);
    const float afd = sp_polevl_f(z2, kAiryAFD, 8);
    const float agn = sp_polevl_f(z2, kAiryAGN, 10);
    const float agd = sp_polevl_f(z2, kAiryAGD, 9);
    const float t = -2.0f * x * sx / 3.0f + 0.25f * kUnaryPi;
    return (0.56418958354775628695f / ::metal::precise::sqrt(sx)) *
           (::metal::precise::sin(t) * (1.0f + z2 * afn / afd) -
            ::metal::precise::cos(t) * (z * agn / agd));
  }
  if (x >= 2.09f) {
    const float sx = ::metal::precise::sqrt(x);
    const float zeta = 2.0f * x * sx / 3.0f;
    const float invz = 1.0f / zeta;
    const float an = sp_polevl_f(invz, kAiryAN, 7);
    const float ad = sp_polevl_f(invz, kAiryAD, 7);
    return 0.56418958354775628695f * (an / ad) /
           (2.0f * ::metal::precise::sqrt(sx) * ::metal::precise::exp(zeta));
  }
  float f = 1.0f;
  float g = x;
  float k = 1.0f;
  float m = 1.0f;
  float n = x;
  const float z = x * x * x;
  for (int iter = 0; iter < 128; ++iter) {
    m *= z;
    k += 1.0f;
    m /= k;
    n *= z;
    k += 1.0f;
    n /= k;
    m /= k;
    f += m;
    k += 1.0f;
    n /= k;
    g += n;
    if (::metal::abs(m / f) <= 1.1920929e-7f) {
      break;
    }
  }
  return 0.35502805388781723926f * f - 0.25881940379280679841f * g;
}

inline float sp_bessel_j0_f(float x_in) {
  if (sp_isnan_f(x_in)) {
    return x_in;
  }
  const float x = ::metal::abs(x_in);
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (x <= 5.0f) {
    if (x < 1.0e-5f) {
      return 1.0f - 0.25f * x * x;
    }
    const float x2 = x * x;
    const float rp = sp_polevl_f(x2, kBesselJ0RP, 3);
    const float rq = sp_polevl_f(x2, kBesselJ0RQ, 7);
    return (x2 - 5.78318596294678452118f) * (x2 - 30.4712623436620863991f) *
           (rp / rq);
  }
  const float z = 25.0f / (x * x);
  const float pp = sp_polevl_f(z, kBessel0PP, 6);
  const float pq = sp_polevl_f(z, kBessel0PQ, 6);
  const float qp = sp_polevl_f(z, kBessel0QP, 7);
  const float qq = sp_polevl_f(z, kBessel0QQ, 6);
  const float th = x - 0.78539816339744830962f;
  return ((pp / pq) * ::metal::precise::cos(th) -
          (5.0f / x) * (qp / qq) * ::metal::precise::sin(th)) *
         0.79788456080286535588f / ::metal::precise::sqrt(x);
}

inline float sp_bessel_y0_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (x == 0.0f) {
    return -INFINITY;
  }
  if (x < 0.0f) {
    return NAN;
  }
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (x <= 5.0f) {
    const float x2 = x * x;
    const float yp = sp_polevl_f(x2, kBesselY0YP, 7);
    const float yq = sp_polevl_f(x2, kBesselY0YQ, 6);
    return yp / yq +
           0.63661977236758134308f * ::metal::precise::log(x) *
               sp_bessel_j0_f(x);
  }
  const float z = 25.0f / (x * x);
  const float pp = sp_polevl_f(z, kBessel0PP, 6);
  const float pq = sp_polevl_f(z, kBessel0PQ, 6);
  const float qp = sp_polevl_f(z, kBessel0QP, 7);
  const float qq = sp_polevl_f(z, kBessel0QQ, 6);
  const float th = x - 0.78539816339744830962f;
  return ((pp / pq) * ::metal::precise::sin(th) +
          (5.0f / x) * (qp / qq) * ::metal::precise::cos(th)) *
         0.79788456080286535588f / ::metal::precise::sqrt(x);
}

inline float sp_bessel_j1_f(float x_in) {
  if (sp_isnan_f(x_in)) {
    return x_in;
  }
  const float x = ::metal::abs(x_in);
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  float res;
  if (x <= 5.0f) {
    const float x2 = x * x;
    const float rp = sp_polevl_f(x2, kBesselJ1RP, 3);
    const float rq = sp_polevl_f(x2, kBesselJ1RQ, 7);
    res = (rp / rq) * x * (x2 - 14.6819706421238932572f) *
          (x2 - 49.2184563216946036703f);
  } else {
    const float inv5 = 5.0f / x;
    const float z = inv5 * inv5;
    const float pp = sp_polevl_f(z, kBessel1PP, 6);
    const float pq = sp_polevl_f(z, kBessel1PQ, 6);
    const float qp = sp_polevl_f(z, kBessel1QP, 7);
    const float qq = sp_polevl_f(z, kBessel1QQ, 6);
    const float th = x - 2.35619449019234492885f;
    res = ((pp / pq) * ::metal::precise::cos(th) -
           inv5 * (qp / qq) * ::metal::precise::sin(th)) *
          0.79788456080286535588f / ::metal::precise::sqrt(x);
  }
  return x_in < 0.0f ? -res : res;
}

inline float sp_bessel_y1_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (x == 0.0f) {
    return -INFINITY;
  }
  if (x < 0.0f) {
    return NAN;
  }
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (x <= 5.0f) {
    const float x2 = x * x;
    const float yp = sp_polevl_f(x2, kBesselY1YP, 5);
    const float yq = sp_polevl_f(x2, kBesselY1YQ, 7);
    return x * (yp / yq) +
           0.63661977236758134308f *
               (sp_bessel_j1_f(x) * ::metal::precise::log(x) - 1.0f / x);
  }
  const float inv5 = 5.0f / x;
  const float z = inv5 * inv5;
  const float pp = sp_polevl_f(z, kBessel1PP, 6);
  const float pq = sp_polevl_f(z, kBessel1PQ, 6);
  const float qp = sp_polevl_f(z, kBessel1QP, 7);
  const float qq = sp_polevl_f(z, kBessel1QQ, 6);
  const float th = x - 2.35619449019234492885f;
  return ((pp / pq) * ::metal::precise::sin(th) +
          inv5 * (qp / qq) * ::metal::precise::cos(th)) *
         0.79788456080286535588f / ::metal::precise::sqrt(x);
}

inline float sp_spherical_bessel_j0_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (sp_isinf_f(x)) {
    return 0.0f;
  }
  if (::metal::abs(x) < 0.5f) {
    const float x2 = x * x;
    return 1.0f +
           x2 * (-1.0f / 6.0f +
                 x2 * (1.0f / 120.0f +
                       x2 * (-1.0f / 5040.0f +
                             x2 * (1.0f / 362880.0f +
                                   x2 * (-1.0f / 39916800.0f +
                                         x2 / 6227020800.0f)))));
  }
  return ::metal::precise::sin(x) / x;
}

inline float sp_i0e_f(float x_in) {
  if (sp_isnan_f(x_in)) {
    return x_in;
  }
  const float x = ::metal::abs(x_in);
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (x <= 8.0f) {
    return unary_chbevl_f(x * 0.5f - 2.0f, kI0ChebA, 30);
  }
  return unary_chbevl_f(32.0f / x - 2.0f, kI0ChebB, 25) /
         ::metal::precise::sqrt(x);
}

inline float sp_i1_f(float x_in) {
  if (sp_isnan_f(x_in)) {
    return x_in;
  }
  const float x = ::metal::abs(x_in);
  if (sp_isposinf_f(x)) {
    return ::metal::copysign(INFINITY, x_in);
  }
  if (x <= 8.0f) {
    return ::metal::precise::exp(x) * x_in *
           unary_chbevl_f(x * 0.5f - 2.0f, kI1ChebA, 29);
  }
  const float mag =
      (::metal::precise::exp(x) *
       unary_chbevl_f(32.0f / x - 2.0f, kI1ChebB, 25)) /
      ::metal::precise::sqrt(x);
  return x_in < 0.0f ? -mag : mag;
}

inline float sp_i1e_f(float x_in) {
  if (sp_isnan_f(x_in)) {
    return x_in;
  }
  const float x = ::metal::abs(x_in);
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (x <= 8.0f) {
    return x_in * unary_chbevl_f(x * 0.5f - 2.0f, kI1ChebA, 29);
  }
  const float mag = unary_chbevl_f(32.0f / x - 2.0f, kI1ChebB, 25) /
                    ::metal::precise::sqrt(x);
  return x_in < 0.0f ? -mag : mag;
}

inline float sp_k0_f(float x, bool scaled) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (x == 0.0f) {
    return INFINITY;
  }
  if (x < 0.0f) {
    return NAN;
  }
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (x <= 2.0f) {
    const float v = unary_chbevl_f(x * x - 2.0f, kK0ChebA, 10) -
                    ::metal::precise::log(0.5f * x) * unary_i0_f(x);
    return scaled ? (v * ::metal::precise::exp(x)) : v;
  }
  const float c = unary_chbevl_f(8.0f / x - 2.0f, kK0ChebB, 25) /
                  ::metal::precise::sqrt(x);
  return scaled ? c : (::metal::precise::exp(-x) * c);
}

inline float sp_k1_f(float x, bool scaled) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (x == 0.0f) {
    return INFINITY;
  }
  if (x < 0.0f) {
    return NAN;
  }
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (x <= 2.0f) {
    const float v = ::metal::precise::log(0.5f * x) * sp_i1_f(x) +
                    unary_chbevl_f(x * x - 2.0f, kK1ChebA, 11) / x;
    return scaled ? (v * ::metal::precise::exp(x)) : v;
  }
  const float c = unary_chbevl_f(8.0f / x - 2.0f, kK1ChebB, 25) /
                  ::metal::precise::sqrt(x);
  return scaled ? c : (::metal::precise::exp(-x) * c);
}

inline float sp_erfcx_y100_f(float y100) {
  const int idx = static_cast<int>(y100);
  if (idx >= 100) {
    return 1.0f;
  }
  const int k = idx < 0 ? 0 : idx;
  const float t = 2.0f * y100 - static_cast<float>(2 * k + 1);
  return ::metal::fma(
      t,
      ::metal::fma(
          t,
          ::metal::fma(
              t, ::metal::fma(t, kErfcxTab[k][4], kErfcxTab[k][3]),
              kErfcxTab[k][2]),
          kErfcxTab[k][1]),
      kErfcxTab[k][0]);
}

inline float sp_erfcx_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (x >= 0.0f) {
    if (sp_isposinf_f(x)) {
      return 0.0f;
    }
    if (x > 50.0f) {
      const float ispi = 0.56418958354775628695f;
      if (x > 5.0e7f) {
        return ispi / x;
      }
      const float x2 = x * x;
      return ispi * (x2 * (x2 + 4.5f) + 2.0f) /
             (x * (x2 * (x2 + 5.0f) + 3.75f));
    }
    return sp_erfcx_y100_f(400.0f / (4.0f + x));
  }
  if (x < -26.7f) {
    return INFINITY;
  }
  const float e2 = 2.0f * ::metal::precise::exp(x * x);
  if (x < -6.1f) {
    return e2;
  }
  return e2 - sp_erfcx_y100_f(400.0f / (4.0f - x));
}

inline float sp_ndtr_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  const float t = x * 0.70710678118654752440f;
  return 0.5f * erfc_op::apply_f(-t);
}

inline float sp_ndtri_f(float y0) {
  if (sp_isnan_f(y0)) {
    return y0;
  }
  if (y0 == 0.0f) {
    return -INFINITY;
  }
  if (y0 == 1.0f) {
    return INFINITY;
  }
  if (y0 < 0.0f || y0 > 1.0f) {
    return NAN;
  }
  bool code = true;
  float y = y0;
  if (y > 1.0f - 0.13533528323661269189f) {
    y = 1.0f - y;
    code = false;
  }
  if (y > 0.13533528323661269189f) {
    y -= 0.5f;
    const float y2 = y * y;
    const float x =
        y + y * (y2 * sp_polevl_f(y2, kNdtriP0, 4) /
                 sp_polevl_f(y2, kNdtriQ0, 8));
    return x * 2.50662827463100050242f;
  }
  float x = ::metal::precise::sqrt(-2.0f * ::metal::precise::log(y));
  const float x0 = x - ::metal::precise::log(x) / x;
  const float z = 1.0f / x;
  const float x1 =
      (x < 8.0f)
          ? (z * sp_polevl_f(z, kNdtriP1, 8) / sp_polevl_f(z, kNdtriQ1, 8))
          : (z * sp_polevl_f(z, kNdtriP2, 8) / sp_polevl_f(z, kNdtriQ2, 8));
  x = x0 - x1;
  return code ? -x : x;
}

inline float sp_log_ndtr_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (sp_isneginf_f(x)) {
    return -INFINITY;
  }
  const float t = x * 0.70710678118654752440f;
  if (x < -1.0f) {
    return ::metal::precise::log(sp_erfcx_f(-t) * 0.5f) - t * t;
  }
  return unary_log1p_f(-erfc_op::apply_f(t) * 0.5f);
}

inline float sp_entr_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (x > 0.0f) {
    if (sp_isposinf_f(x)) {
      return -INFINITY;
    }
    return -x * ::metal::precise::log(x);
  }
  if (x == 0.0f) {
    return 0.0f;
  }
  return -INFINITY;
}

inline float sp_pow_signed_u(float base, float exponent) {
  if (base < 0.0f) {
    const long ie = static_cast<long>(::metal::rint(exponent));
    const float mag = ::metal::precise::pow(-base, exponent);
    return ((ie & 1L) != 0L) ? -mag : mag;
  }
  return ::metal::precise::pow(base, exponent);
}

inline float sp_zeta_u(float x, float q) {
  if (sp_isnan_f(x) || sp_isnan_f(q)) {
    return NAN;
  }
  if (x == 1.0f) {
    return INFINITY;
  }
  if (x < 1.0f) {
    return NAN;
  }
  if (q <= 0.0f) {
    if (q == ::metal::floor(q)) {
      return INFINITY;
    }
    if (x != ::metal::floor(x)) {
      return NAN;
    }
  }
  if (sp_isposinf_f(q)) {
    return 0.0f;
  }
  if (sp_isposinf_f(x)) {
    return (q < 1.0f) ? INFINITY : ((q == 1.0f) ? 1.0f : 0.0f);
  }
  float s = sp_pow_signed_u(q, -x);
  float a = q;
  int i = 0;
  float b = 0.0f;
  while ((i < 9) || (a <= 9.0f)) {
    i += 1;
    a += 1.0f;
    b = sp_pow_signed_u(a, -x);
    s += b;
    if (a > 0.0f && ::metal::abs(b) < 1.0e-7f * ::metal::abs(s)) {
      return s;
    }
    if (i > 10000) {
      break;
    }
  }
  const float w = a;
  s += b * w / (x - 1.0f);
  s -= 0.5f * b;
  a = 1.0f;
  float k = 0.0f;
  for (int j = 0; j < 12; ++j) {
    a *= x + k;
    b /= w;
    const float t = a * b / kZetaBernoulliU[j];
    s += t;
    if (::metal::abs(t / s) < 1.0e-7f) {
      return s;
    }
    k += 1.0f;
    a *= x + k;
    b /= w;
    k += 1.0f;
  }
  return s;
}

inline float sp_trigamma_f(float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (sp_isposinf_f(x)) {
    return 0.0f;
  }
  if (sp_isneginf_f(x)) {
    return NAN;
  }
  if (x <= 0.0f && x == ::metal::trunc(x)) {
    return INFINITY;
  }
  float sign = 1.0f;
  float result = 0.0f;
  if (x < 0.5f) {
    sign = -1.0f;
    const float sin_pi_x = ::metal::sinpi(x);
    result -= (kUnaryPi * kUnaryPi) / (sin_pi_x * sin_pi_x);
    x = 1.0f - x;
  }
  for (int i = 0; i < 6; ++i) {
    result += 1.0f / (x * x);
    x += 1.0f;
  }
  const float ixx = 1.0f / (x * x);
  result += (1.0f + 0.5f / x +
             ixx * ((1.0f / 6.0f) - ixx * ((1.0f / 30.0f) - ixx * (1.0f / 42.0f)))) /
            x;
  return sign * result;
}

inline float sp_polygamma_f(int order, float x) {
  if (sp_isnan_f(x)) {
    return x;
  }
  if (order == 0) {
    return unary_digamma_f(x);
  }
  if (order == 1) {
    return sp_trigamma_f(x);
  }
  const float sgn = ((order & 1) != 0) ? 1.0f : -1.0f;
  const float np1 = static_cast<float>(order) + 1.0f;
  return sgn * ::metal::precise::exp(unary_lgamma_f(np1)) * sp_zeta_u(np1, x);
}

struct SpecialUnaryParams {
  uint numel;
  uint op_id;
  int order;
  uint pad;
};

// op_id: 0=airy_ai, 1=bessel_j0, 2=bessel_j1, 3=bessel_y0, 4=bessel_y1,
// 5=spherical_bessel_j0, 6=modified_bessel_i0, 7=i0e, 8=i1, 9=modified_bessel_i1,
// 10=i1e, 11=modified_bessel_k0, 12=modified_bessel_k1,
// 13=scaled_modified_bessel_k0, 14=scaled_modified_bessel_k1, 15=erfcx,
// 16=ndtr, 17=ndtri, 18=log_ndtr, 19=entr, 20=polygamma
inline float eval_special_unary_f(float x, uint op_id, int order) {
  switch (op_id) {
    case 0u:
      return sp_airy_ai_f(x);
    case 1u:
      return sp_bessel_j0_f(x);
    case 2u:
      return sp_bessel_j1_f(x);
    case 3u:
      return sp_bessel_y0_f(x);
    case 4u:
      return sp_bessel_y1_f(x);
    case 5u:
      return sp_spherical_bessel_j0_f(x);
    case 6u:
      return unary_i0_f(x);
    case 7u:
      return sp_i0e_f(x);
    case 8u:
    case 9u:
      return sp_i1_f(x);
    case 10u:
      return sp_i1e_f(x);
    case 11u:
      return sp_k0_f(x, false);
    case 12u:
      return sp_k1_f(x, false);
    case 13u:
      return sp_k0_f(x, true);
    case 14u:
      return sp_k1_f(x, true);
    case 15u:
      return sp_erfcx_f(x);
    case 16u:
      return sp_ndtr_f(x);
    case 17u:
      return sp_ndtri_f(x);
    case 18u:
      return sp_log_ndtr_f(x);
    case 19u:
      return sp_entr_f(x);
    case 20u:
      return sp_polygamma_f(order, x);
    default:
      return x;
  }
}

template <typename T>
kernel void special_unary_dense(device T* out [[buffer(0)]],
                                device const T* src [[buffer(1)]],
                                constant SpecialUnaryParams& p [[buffer(2)]],
                                uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint op = p.op_id;
  const int ord = p.order;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(
          eval_special_unary_f(static_cast<float>(src[first + j]), op, ord));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(
          eval_special_unary_f(static_cast<float>(src[i]), op, ord));
    }
  }
}

// Native IEEE-754 frexp decomposition: mantissa in [0.5, 1) (or 0/inf/nan),
// exponent as int32.
template <typename T>
kernel void frexp_dense(device T* mantissa [[buffer(0)]],
                        device int* exponent [[buffer(1)]],
                        device const T* src [[buffer(2)]],
                        constant uint& numel [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint end = (first + ILP_PER_THREAD <= numel) ? (first + ILP_PER_THREAD)
                                                     : numel;
  for (uint i = first; i < end; ++i) {
    float x = static_cast<float>(src[i]);
    uint bits = as_type<uint>(x);
    int e_field = static_cast<int>((bits >> 23u) & 0xFFu);
    int ex = 0;
    if (e_field == 0xFF) {
      mantissa[i] = static_cast<T>(x);
      exponent[i] = 0;
      continue;
    }
    if (e_field == 0) {
      if ((bits & 0x7FFFFFFFu) == 0u) {
        mantissa[i] = static_cast<T>(x);
        exponent[i] = 0;
        continue;
      }
      x *= 0x1p64f;
      x *= 0x1p64f;
      bits = as_type<uint>(x);
      e_field = static_cast<int>((bits >> 23u) & 0xFFu);
      ex = e_field - 126 - 128;
    } else {
      ex = e_field - 126;
    }
    const uint m_bits = (bits & ~0x7F800000u) | 0x3F000000u;
    mantissa[i] = static_cast<T>(as_type<float>(m_bits));
    exponent[i] = ex;
  }
}

// Forward-mode dual-number unary AD (op_id: 0=neg, 1=exp, 2=log, 3=sin, 4=cos,
// 5=sqrt, 6=tanh, 7=sigmoid, 8=relu).
struct ForwardUnaryParams {
  uint numel;
  uint op_id;
};

template <typename T>
kernel void forward_unary_dense(device T* out_r [[buffer(0)]],
                                device T* out_dr [[buffer(1)]],
                                device const T* a [[buffer(2)]],
                                device const T* da [[buffer(3)]],
                                constant ForwardUnaryParams& p [[buffer(4)]],
                                uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint end = (first + ILP_PER_THREAD <= p.numel)
                       ? (first + ILP_PER_THREAD)
                       : p.numel;
  const uint op = p.op_id;
  for (uint i = first; i < end; ++i) {
    const float x = static_cast<float>(a[i]);
    const float g = static_cast<float>(da[i]);
    float v = x;
    float d = g;
    switch (op) {
      case 0u:  // neg
        v = -x;
        d = -g;
        break;
      case 1u:  // exp
        v = ::metal::precise::exp(x);
        d = v * g;
        break;
      case 2u:  // log
        v = ::metal::precise::log(x);
        d = g / x;
        break;
      case 3u:  // sin
        v = ::metal::precise::sin(x);
        d = ::metal::precise::cos(x) * g;
        break;
      case 4u:  // cos
        v = ::metal::precise::cos(x);
        d = -::metal::precise::sin(x) * g;
        break;
      case 5u:  // sqrt
        v = ::metal::precise::sqrt(x);
        d = g / (2.0f * v);
        break;
      case 6u:  // tanh
        v = safe_tanh_f(x);
        d = (1.0f - v * v) * g;
        break;
      case 7u:  // sigmoid
        v = 1.0f / (1.0f + ::metal::precise::exp(-x));
        d = v * (1.0f - v) * g;
        break;
      case 8u:  // relu
        v = (x > 0.0f) ? x : 0.0f;
        d = (x > 0.0f) ? g : 0.0f;
        break;
      default:
        break;
    }
    out_r[i] = static_cast<T>(v);
    out_dr[i] = static_cast<T>(d);
  }
}

// Spiking neural network (SNN) surrogate gradients & LIF step/sequence kernels.
inline float snn_surrogate_eval_f(float x, int surrogate, float alpha,
                                  float beta, float w, float c, int n_terms,
                                  float T_period) {
  switch (surrogate) {
    case 0:  // straight-through
      return 1.0f;
    case 1: {  // sigmoid
      const float s = 1.0f / (1.0f + ::metal::precise::exp(-alpha * x));
      return alpha * s * (1.0f - s);
    }
    case 2: {  // fast sigmoid
      const float denom = 1.0f + ::metal::abs(alpha * x);
      return alpha / (denom * denom);
    }
    case 3:  // piecewise-linear
      return (x > -alpha && x < alpha) ? 1.0f : 0.0f;
    case 4: {  // arctangent
      const float ax = alpha * x;
      return alpha / (1.0f + kUnaryPi * kUnaryPi * ax * ax);
    }
    case 5: {  // erf
      const float ax = alpha * x;
      return alpha * ::metal::precise::exp(-(ax * ax)) /
             1.77245385090551602729f;
    }
    case 6: {  // piecewise-quadratic
      const float ax = alpha * ::metal::abs(x);
      return (ax <= 1.0f) ? (alpha - alpha * ax) : 0.0f;
    }
    case 7:  // piecewise-exponential
      return (0.5f * alpha) * ::metal::precise::exp(-alpha * ::metal::abs(x));
    case 8: {  // super-spike
      const float d = ::metal::abs(x) + 1.0f;
      return alpha / (d * d);
    }
    case 9:  // nonzero-sign-log-abs
      return alpha / (1.0f + alpha * ::metal::abs(x));
    case 10:  // piecewise-leaky-relu
      return (::metal::abs(x) < w) ? (1.0f / (2.0f * w)) : c;
    case 11:  // leaky-k-relu
      return (x >= 0.0f) ? w : beta;
    case 12: {  // S2NN
      if (x < 0.0f) {
        const float s = 1.0f / (1.0f + ::metal::precise::exp(-alpha * x));
        return alpha * s * (1.0f - s);
      }
      return beta / (x + 1.0f);
    }
    case 13: {  // q-pseudo-spike
      const float base = 1.0f + (2.0f / (alpha - 1.0f)) * ::metal::abs(x);
      return ::metal::precise::pow(base, -alpha);
    }
    case 14: {  // square-wave-fourier-series
      const float w_ = (2.0f * kUnaryPi) / T_period;
      float acc = 0.0f;
      for (int i = 1; i < n_terms; ++i) {
        acc += ::metal::precise::cos(static_cast<float>(2 * i - 1) * w_ * x);
      }
      return (4.0f / T_period) * acc;
    }
    default:
      return 0.0f;
  }
}

struct SnnSurrogateParams {
  uint numel;
  int surrogate;
  int n_terms;
  uint pad0;
  float alpha;
  float beta;
  float w;
  float c;
  float T_period;
  float pad1;
};

template <typename T>
kernel void snn_surrogate_grad_dense(
    device T* out [[buffer(0)]],
    device const T* x [[buffer(1)]],
    constant SnnSurrogateParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint end = (first + ILP_PER_THREAD <= p.numel)
                       ? (first + ILP_PER_THREAD)
                       : p.numel;
  for (uint i = first; i < end; ++i) {
    out[i] = static_cast<T>(snn_surrogate_eval_f(
        static_cast<float>(x[i]), p.surrogate, p.alpha, p.beta, p.w, p.c,
        p.n_terms, p.T_period));
  }
}

struct SnnStepFwdParams {
  uint numel;
  uint decay_n;
  uint threshold_n;
  uint v_reset_n;
  uint has_reset;
  uint pad0;
};

template <typename T>
kernel void snn_lif_step_fwd(device T* spike [[buffer(0)]],
                             device T* v_new [[buffer(1)]],
                             device const T* input [[buffer(2)]],
                             device const T* v [[buffer(3)]],
                             device const T* decay [[buffer(4)]],
                             device const T* threshold [[buffer(5)]],
                             device const T* v_reset [[buffer(6)]],
                             constant SnnStepFwdParams& p [[buffer(7)]],
                             uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint end = (first + ILP_PER_THREAD <= p.numel)
                       ? (first + ILP_PER_THREAD)
                       : p.numel;
  const bool has_reset = (p.has_reset != 0u);
  for (uint i = first; i < end; ++i) {
    const float x = static_cast<float>(input[i]);
    const float vv = static_cast<float>(v[i]);
    const float dc = static_cast<float>(decay[p.decay_n == 1u ? 0u : i]);
    const float th = static_cast<float>(threshold[p.threshold_n == 1u ? 0u : i]);
    const float h = dc * vv + x;
    const float s = (h - th >= 0.0f) ? 1.0f : 0.0f;
    const float rv =
        has_reset ? static_cast<float>(v_reset[p.v_reset_n == 1u ? 0u : i])
                  : 0.0f;
    const float vn = has_reset ? (h * (1.0f - s) + rv * s) : (h - th * s);
    spike[i] = static_cast<T>(s);
    v_new[i] = static_cast<T>(vn);
  }
}

struct SnnStepBwdParams {
  uint numel;
  uint decay_n;
  uint threshold_n;
  uint v_reset_n;
  uint has_reset;
  uint detach_reset;
  int surrogate;
  float alpha;
};

template <typename T>
kernel void snn_lif_step_bwd(device T* grad_input [[buffer(0)]],
                             device T* grad_v_init [[buffer(1)]],
                             device T* grad_decay [[buffer(2)]],
                             device T* grad_threshold [[buffer(3)]],
                             device T* grad_v_reset [[buffer(4)]],
                             device const T* grad_spike [[buffer(5)]],
                             device const T* grad_v [[buffer(6)]],
                             device const T* input [[buffer(7)]],
                             device const T* v [[buffer(8)]],
                             device const T* decay [[buffer(9)]],
                             device const T* threshold [[buffer(10)]],
                             device const T* spike [[buffer(11)]],
                             device const T* v_reset [[buffer(12)]],
                             constant SnnStepBwdParams& p [[buffer(13)]],
                             uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint end = (first + ILP_PER_THREAD <= p.numel)
                       ? (first + ILP_PER_THREAD)
                       : p.numel;
  const bool has_reset = (p.has_reset != 0u);
  const bool detach_reset = (p.detach_reset != 0u);
  for (uint i = first; i < end; ++i) {
    const float x = static_cast<float>(input[i]);
    const float vv = static_cast<float>(v[i]);
    const float dc = static_cast<float>(decay[p.decay_n == 1u ? 0u : i]);
    const float th = static_cast<float>(threshold[p.threshold_n == 1u ? 0u : i]);
    const float s = static_cast<float>(spike[i]);
    const float h = dc * vv + x;
    const float sg =
        snn_surrogate_eval_f(h - th, p.surrogate, p.alpha, 1.0f, 1.0f, 0.0f, 1,
                             1.0f);
    const float gs = static_cast<float>(grad_spike[i]);
    const float gv = static_cast<float>(grad_v[i]);
    const float rv =
        has_reset ? static_cast<float>(v_reset[p.v_reset_n == 1u ? 0u : i])
                  : 0.0f;
    float grad_h;
    float grad_th;
    if (detach_reset) {
      grad_h = (has_reset ? (1.0f - s) : 1.0f) * gv + sg * gs;
      grad_th = has_reset ? (-sg * gs) : (-sg * gs - s * gv);
    } else if (has_reset) {
      grad_h = ((1.0f - s) + (rv - h) * sg) * gv + sg * gs;
      grad_th = -sg * (gs + (rv - h) * gv);
    } else {
      grad_h = (1.0f - th * sg) * gv + sg * gs;
      grad_th = -sg * gs + (-s + th * sg) * gv;
    }
    grad_input[i] = static_cast<T>(grad_h);
    grad_v_init[i] = static_cast<T>(grad_h * dc);
    grad_decay[i] = static_cast<T>(grad_h * vv);
    grad_threshold[i] = static_cast<T>(grad_th);
    grad_v_reset[i] = has_reset ? static_cast<T>(gv * s) : static_cast<T>(0.0f);
  }
}

struct SnnSeqFwdParams {
  uint T_steps;
  uint M;
  uint decay_n;
  uint threshold_n;
  uint v_reset_n;
  uint has_reset;
};

template <typename T>
kernel void snn_lif_seq_fwd(device T* spikes [[buffer(0)]],
                            device T* v_final [[buffer(1)]],
                            device T* v_seq [[buffer(2)]],
                            device const T* input [[buffer(3)]],
                            device const T* v_init [[buffer(4)]],
                            device const T* decay [[buffer(5)]],
                            device const T* threshold [[buffer(6)]],
                            device const T* v_reset [[buffer(7)]],
                            constant SnnSeqFwdParams& p [[buffer(8)]],
                            uint m [[thread_position_in_grid]]) {
  if (m >= p.M) {
    return;
  }
  const bool has_reset = (p.has_reset != 0u);
  const float dc = static_cast<float>(decay[p.decay_n == 1u ? 0u : m]);
  const float th = static_cast<float>(threshold[p.threshold_n == 1u ? 0u : m]);
  const float rv =
      has_reset ? static_cast<float>(v_reset[p.v_reset_n == 1u ? 0u : m])
                : 0.0f;
  float vv = static_cast<float>(v_init[m]);
  for (uint t = 0u; t < p.T_steps; ++t) {
    const uint idx = t * p.M + m;
    const float x = static_cast<float>(input[idx]);
    const float h = dc * vv + x;
    const float s = (h - th >= 0.0f) ? 1.0f : 0.0f;
    vv = has_reset ? (h * (1.0f - s) + rv * s) : (h - th * s);
    spikes[idx] = static_cast<T>(s);
    v_seq[idx] = static_cast<T>(vv);
  }
  v_final[m] = static_cast<T>(vv);
}

struct SnnSeqBwdParams {
  uint T_steps;
  uint M;
  uint decay_n;
  uint threshold_n;
  uint v_reset_n;
  uint has_reset;
  uint has_grad_v_seq;
  uint detach_reset;
  int surrogate;
  float alpha;
};

template <typename T>
kernel void snn_lif_seq_bwd(device T* grad_input [[buffer(0)]],
                            device T* grad_v_init [[buffer(1)]],
                            device T* grad_decay [[buffer(2)]],
                            device T* grad_threshold [[buffer(3)]],
                            device T* grad_v_reset [[buffer(4)]],
                            device float* v_buf [[buffer(5)]],
                            device const T* grad_spikes [[buffer(6)]],
                            device const T* grad_v_final [[buffer(7)]],
                            device const T* grad_v_seq [[buffer(8)]],
                            device const T* input [[buffer(9)]],
                            device const T* v_init [[buffer(10)]],
                            device const T* decay [[buffer(11)]],
                            device const T* threshold [[buffer(12)]],
                            device const T* spikes [[buffer(13)]],
                            device const T* v_reset [[buffer(14)]],
                            constant SnnSeqBwdParams& p [[buffer(15)]],
                            uint m [[thread_position_in_grid]]) {
  if (m >= p.M) {
    return;
  }
  const bool has_reset = (p.has_reset != 0u);
  const bool has_gvs = (p.has_grad_v_seq != 0u);
  const bool detach_reset = (p.detach_reset != 0u);
  const float dc = static_cast<float>(decay[p.decay_n == 1u ? 0u : m]);
  const float th = static_cast<float>(threshold[p.threshold_n == 1u ? 0u : m]);
  const float rv =
      has_reset ? static_cast<float>(v_reset[p.v_reset_n == 1u ? 0u : m])
                : 0.0f;

  // Replay forward trajectory to capture pre-update membrane voltages.
  float vv = static_cast<float>(v_init[m]);
  for (uint t = 0u; t < p.T_steps; ++t) {
    const uint idx = t * p.M + m;
    const float s = static_cast<float>(spikes[idx]);
    const float h = dc * vv + static_cast<float>(input[idx]);
    v_buf[idx] = vv;
    vv = has_reset ? (h * (1.0f - s) + rv * s) : (h - th * s);
  }

  float gv = static_cast<float>(grad_v_final[m]);
  float g_decay = 0.0f;
  float g_th = 0.0f;
  float g_vr = 0.0f;
  for (int t = static_cast<int>(p.T_steps) - 1; t >= 0; --t) {
    const uint idx = static_cast<uint>(t) * p.M + m;
    const float s = static_cast<float>(spikes[idx]);
    const float v_prev = v_buf[idx];
    const float h = dc * v_prev + static_cast<float>(input[idx]);
    const float sg =
        snn_surrogate_eval_f(h - th, p.surrogate, p.alpha, 1.0f, 1.0f, 0.0f, 1,
                             1.0f);
    const float gs = static_cast<float>(grad_spikes[idx]);
    if (has_gvs) {
      gv += static_cast<float>(grad_v_seq[idx]);
    }
    if (has_reset) {
      g_vr += gv * s;
    }
    float grad_h;
    float grad_th;
    if (detach_reset) {
      grad_h = (has_reset ? (1.0f - s) : 1.0f) * gv + sg * gs;
      grad_th = has_reset ? (-sg * gs) : (-sg * gs - s * gv);
    } else if (has_reset) {
      grad_h = ((1.0f - s) + (rv - h) * sg) * gv + sg * gs;
      grad_th = -sg * (gs + (rv - h) * gv);
    } else {
      grad_h = (1.0f - th * sg) * gv + sg * gs;
      grad_th = -sg * gs + (-s + th * sg) * gv;
    }
    grad_input[idx] = static_cast<T>(grad_h);
    g_decay += grad_h * v_prev;
    g_th += grad_th;
    gv = grad_h * dc;
  }
  grad_v_init[m] = static_cast<T>(gv);
  grad_decay[m] = static_cast<T>(g_decay);
  grad_threshold[m] = static_cast<T>(g_th);
  grad_v_reset[m] = has_reset ? static_cast<T>(g_vr) : static_cast<T>(0.0f);
}

#define REGISTER_SPECIAL_FWD_SNN(DTYPE)                                         \
  template [[host_name("special_unary_dense_" #DTYPE)]] kernel void             \
  special_unary_dense<DTYPE>(device DTYPE * out [[buffer(0)]],                  \
                             device const DTYPE * src [[buffer(1)]],            \
                             constant SpecialUnaryParams & p [[buffer(2)]],     \
                             uint tid [[thread_position_in_grid]]);             \
  template [[host_name("frexp_dense_" #DTYPE)]] kernel void                     \
  frexp_dense<DTYPE>(device DTYPE * mantissa [[buffer(0)]],                     \
                     device int * exponent [[buffer(1)]],                       \
                     device const DTYPE * src [[buffer(2)]],                    \
                     constant uint & numel [[buffer(3)]],                       \
                     uint tid [[thread_position_in_grid]]);                     \
  template [[host_name("forward_unary_dense_" #DTYPE)]] kernel void             \
  forward_unary_dense<DTYPE>(device DTYPE * out_r [[buffer(0)]],                \
                             device DTYPE * out_dr [[buffer(1)]],               \
                             device const DTYPE * a [[buffer(2)]],              \
                             device const DTYPE * da [[buffer(3)]],             \
                             constant ForwardUnaryParams & p [[buffer(4)]],     \
                             uint tid [[thread_position_in_grid]]);             \
  template [[host_name("snn_surrogate_grad_" #DTYPE)]] kernel void              \
  snn_surrogate_grad_dense<DTYPE>(device DTYPE * out [[buffer(0)]],             \
                                  device const DTYPE * x [[buffer(1)]],         \
                                  constant SnnSurrogateParams & p [[buffer(2)]],\
                                  uint tid [[thread_position_in_grid]]);        \
  template [[host_name("snn_lif_step_fwd_" #DTYPE)]] kernel void                \
  snn_lif_step_fwd<DTYPE>(device DTYPE * spike [[buffer(0)]],                   \
                          device DTYPE * v_new [[buffer(1)]],                   \
                          device const DTYPE * input [[buffer(2)]],             \
                          device const DTYPE * v [[buffer(3)]],                 \
                          device const DTYPE * decay [[buffer(4)]],             \
                          device const DTYPE * threshold [[buffer(5)]],         \
                          device const DTYPE * v_reset [[buffer(6)]],           \
                          constant SnnStepFwdParams & p [[buffer(7)]],          \
                          uint tid [[thread_position_in_grid]]);                \
  template [[host_name("snn_lif_step_bwd_" #DTYPE)]] kernel void                \
  snn_lif_step_bwd<DTYPE>(device DTYPE * grad_input [[buffer(0)]],              \
                          device DTYPE * grad_v_init [[buffer(1)]],             \
                          device DTYPE * grad_decay [[buffer(2)]],              \
                          device DTYPE * grad_threshold [[buffer(3)]],          \
                          device DTYPE * grad_v_reset [[buffer(4)]],            \
                          device const DTYPE * grad_spike [[buffer(5)]],        \
                          device const DTYPE * grad_v [[buffer(6)]],            \
                          device const DTYPE * input [[buffer(7)]],             \
                          device const DTYPE * v [[buffer(8)]],                 \
                          device const DTYPE * decay [[buffer(9)]],             \
                          device const DTYPE * threshold [[buffer(10)]],        \
                          device const DTYPE * spike [[buffer(11)]],            \
                          device const DTYPE * v_reset [[buffer(12)]],          \
                          constant SnnStepBwdParams & p [[buffer(13)]],         \
                          uint tid [[thread_position_in_grid]]);                \
  template [[host_name("snn_lif_seq_fwd_" #DTYPE)]] kernel void                 \
  snn_lif_seq_fwd<DTYPE>(device DTYPE * spikes [[buffer(0)]],                   \
                         device DTYPE * v_final [[buffer(1)]],                  \
                         device DTYPE * v_seq [[buffer(2)]],                    \
                         device const DTYPE * input [[buffer(3)]],              \
                         device const DTYPE * v_init [[buffer(4)]],             \
                         device const DTYPE * decay [[buffer(5)]],              \
                         device const DTYPE * threshold [[buffer(6)]],          \
                         device const DTYPE * v_reset [[buffer(7)]],            \
                         constant SnnSeqFwdParams & p [[buffer(8)]],            \
                         uint m [[thread_position_in_grid]]);                   \
  template [[host_name("snn_lif_seq_bwd_" #DTYPE)]] kernel void                 \
  snn_lif_seq_bwd<DTYPE>(device DTYPE * grad_input [[buffer(0)]],               \
                         device DTYPE * grad_v_init [[buffer(1)]],              \
                         device DTYPE * grad_decay [[buffer(2)]],               \
                         device DTYPE * grad_threshold [[buffer(3)]],           \
                         device DTYPE * grad_v_reset [[buffer(4)]],             \
                         device float * v_buf [[buffer(5)]],                    \
                         device const DTYPE * grad_spikes [[buffer(6)]],        \
                         device const DTYPE * grad_v_final [[buffer(7)]],       \
                         device const DTYPE * grad_v_seq [[buffer(8)]],         \
                         device const DTYPE * input [[buffer(9)]],              \
                         device const DTYPE * v_init [[buffer(10)]],            \
                         device const DTYPE * decay [[buffer(11)]],             \
                         device const DTYPE * threshold [[buffer(12)]],         \
                         device const DTYPE * spikes [[buffer(13)]],            \
                         device const DTYPE * v_reset [[buffer(14)]],           \
                         constant SnnSeqBwdParams & p [[buffer(15)]],           \
                         uint m [[thread_position_in_grid]]);

REGISTER_SPECIAL_FWD_SNN(float)
REGISTER_SPECIAL_FWD_SNN(half)
REGISTER_SPECIAL_FWD_SNN(bfloat)
