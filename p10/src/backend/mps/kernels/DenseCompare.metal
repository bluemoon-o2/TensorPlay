// Unit-stride comparison kernels supporting float, half, bfloat (compared in
// FP32 for IEEE-754 NaN ordering), int, and long storage types.

#include <metal_stdlib>

#include "common.h"
#include "utils.h"

using namespace metal;
using p10::metal::ILP_PER_THREAD;
using p10::metal::opmath_t;

struct eq_op {
  template <typename T>
  static inline bool apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<acc_t>(lhs) == static_cast<acc_t>(rhs);
  }
};

struct ne_op {
  template <typename T>
  static inline bool apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return !(static_cast<acc_t>(lhs) == static_cast<acc_t>(rhs));
  }
};

struct lt_op {
  template <typename T>
  static inline bool apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<acc_t>(lhs) < static_cast<acc_t>(rhs);
  }
};

struct le_op {
  template <typename T>
  static inline bool apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<acc_t>(lhs) <= static_cast<acc_t>(rhs);
  }
};

struct gt_op {
  template <typename T>
  static inline bool apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<acc_t>(lhs) > static_cast<acc_t>(rhs);
  }
};

struct ge_op {
  template <typename T>
  static inline bool apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<acc_t>(lhs) >= static_cast<acc_t>(rhs);
  }
};

template <typename T, typename Op>
kernel void compare_dense(device bool* out [[buffer(0)]],
                          device const T* lhs [[buffer(1)]],
                          device const T* rhs [[buffer(2)]],
                          uint tid [[thread_position_in_grid]]) {
  out[tid] = Op::apply(lhs[tid], rhs[tid]);
}

template <typename T, typename Op>
kernel void compare_scalar_dense(device bool* out [[buffer(0)]],
                                 device const T* lhs [[buffer(1)]],
                                 device const T* rhs [[buffer(2)]],
                                 uint tid [[thread_position_in_grid]]) {
  out[tid] = Op::apply(lhs[tid], rhs[0]);
}

template <typename Op>
inline uchar4 apply_compare4(float4 lhs, float4 rhs) {
  return uchar4(static_cast<uchar>(Op::apply(lhs.x, rhs.x)),
                static_cast<uchar>(Op::apply(lhs.y, rhs.y)),
                static_cast<uchar>(Op::apply(lhs.z, rhs.z)),
                static_cast<uchar>(Op::apply(lhs.w, rhs.w)));
}

template <typename Op>
kernel void compare_vec(device uchar4* out [[buffer(0)]],
                        device const float4* lhs [[buffer(1)]],
                        device const float4* rhs [[buffer(2)]],
                        constant uint& nvec [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
  if (tid < nvec) {
    out[tid] = apply_compare4<Op>(lhs[tid], rhs[tid]);
  }
}

template <typename Op>
kernel void compare_scalar_vec(device uchar4* out [[buffer(0)]],
                               device const float4* lhs [[buffer(1)]],
                               device const float* rhs [[buffer(2)]],
                               constant uint& nvec [[buffer(3)]],
                               uint tid [[thread_position_in_grid]]) {
  const float4 scalar = float4(rhs[0]);
  if (tid < nvec) {
    out[tid] = apply_compare4<Op>(lhs[tid], scalar);
  }
}

#define REGISTER_COMPARE_DENSE(OP, DTYPE)                  \
  template [[host_name("compare_" #OP "_" #DTYPE)]]        \
  kernel void compare_dense<DTYPE, OP##_op>(               \
      device bool* out [[buffer(0)]],                      \
      device const DTYPE* lhs [[buffer(1)]],               \
      device const DTYPE* rhs [[buffer(2)]],               \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_COMPARE_DTYPES(OP)       \
  REGISTER_COMPARE_DENSE(OP, float)       \
  REGISTER_COMPARE_DENSE(OP, half)        \
  REGISTER_COMPARE_DENSE(OP, bfloat)      \
  REGISTER_COMPARE_DENSE(OP, long)        \
  REGISTER_COMPARE_DENSE(OP, int)

#define REGISTER_COMPARE_SCALAR(OP, DTYPE)                 \
  template [[host_name("compare_" #OP "_scalar_" #DTYPE)]] \
  kernel void compare_scalar_dense<DTYPE, OP##_op>(        \
      device bool* out [[buffer(0)]],                      \
      device const DTYPE* lhs [[buffer(1)]],               \
      device const DTYPE* rhs [[buffer(2)]],               \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_COMPARE_SCALAR_DTYPES(OP) \
  REGISTER_COMPARE_SCALAR(OP, float)       \
  REGISTER_COMPARE_SCALAR(OP, half)        \
  REGISTER_COMPARE_SCALAR(OP, bfloat)      \
  REGISTER_COMPARE_SCALAR(OP, long)        \
  REGISTER_COMPARE_SCALAR(OP, int)

#define REGISTER_COMPARE_VEC(OP)                      \
  template [[host_name("compare_vec_" #OP "_float")]] \
  kernel void compare_vec<OP##_op>(                   \
      device uchar4* out [[buffer(0)]],               \
      device const float4* lhs [[buffer(1)]],         \
      device const float4* rhs [[buffer(2)]],         \
      constant uint& nvec [[buffer(3)]],              \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_COMPARE_VEC_SCALAR(OP)                      \
  template [[host_name("compare_vec_" #OP "_scalar_float")]] \
  kernel void compare_scalar_vec<OP##_op>(                   \
      device uchar4* out [[buffer(0)]],                      \
      device const float4* lhs [[buffer(1)]],                \
      device const float* rhs [[buffer(2)]],                 \
      constant uint& nvec [[buffer(3)]],                     \
      uint tid [[thread_position_in_grid]]);

REGISTER_COMPARE_DTYPES(eq)
REGISTER_COMPARE_DTYPES(ne)
REGISTER_COMPARE_DTYPES(lt)
REGISTER_COMPARE_DTYPES(le)
REGISTER_COMPARE_DTYPES(gt)
REGISTER_COMPARE_DTYPES(ge)

REGISTER_COMPARE_SCALAR_DTYPES(eq)
REGISTER_COMPARE_SCALAR_DTYPES(ne)
REGISTER_COMPARE_SCALAR_DTYPES(lt)
REGISTER_COMPARE_SCALAR_DTYPES(le)
REGISTER_COMPARE_SCALAR_DTYPES(gt)
REGISTER_COMPARE_SCALAR_DTYPES(ge)

REGISTER_COMPARE_VEC(eq)
REGISTER_COMPARE_VEC(ne)
REGISTER_COMPARE_VEC(lt)
REGISTER_COMPARE_VEC(le)
REGISTER_COMPARE_VEC(gt)
REGISTER_COMPARE_VEC(ge)

REGISTER_COMPARE_VEC_SCALAR(eq)
REGISTER_COMPARE_VEC_SCALAR(ne)
REGISTER_COMPARE_VEC_SCALAR(lt)
REGISTER_COMPARE_VEC_SCALAR(le)
REGISTER_COMPARE_VEC_SCALAR(gt)
REGISTER_COMPARE_VEC_SCALAR(ge)

// Native Metal isclose over all scalar dtypes (float, half, bfloat, integers, bool).
struct IsCloseParams {
  uint numel;
  float rtol;
  float atol;
  uint equal_nan;
};

template <typename T, ::metal::enable_if_t<::metal::is_floating_point_v<T>, bool> = true>
inline bool isclose_elem(T a, T b, float rtol, float atol, bool equal_nan) {
  const float x = static_cast<float>(a);
  const float y = static_cast<float>(b);
  if (x == y) {
    return true;
  }
  if (equal_nan && ::metal::isnan(x) && ::metal::isnan(y)) {
    return true;
  }
  const float diff = ::metal::abs(x - y);
  return ::metal::isfinite(diff) && (diff <= atol + rtol * ::metal::abs(y));
}

template <typename T, ::metal::enable_if_t<!::metal::is_floating_point_v<T>, bool> = true>
inline bool isclose_elem(T a, T b, float rtol, float atol, bool /*equal_nan*/) {
  if (a == b) {
    return true;
  }
  const float x = static_cast<float>(a);
  const float y = static_cast<float>(b);
  const float diff = ::metal::abs(x - y);
  return ::metal::isfinite(diff) && (diff <= atol + rtol * ::metal::abs(y));
}

template <typename T>
kernel void dense_isclose(device bool* out [[buffer(0)]],
                          device const T* lhs [[buffer(1)]],
                          device const T* rhs [[buffer(2)]],
                          constant IsCloseParams& p [[buffer(3)]],
                          uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const bool eq_nan = (p.equal_nan != 0u);
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] =
          isclose_elem(lhs[first + j], rhs[first + j], p.rtol, p.atol, eq_nan);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = isclose_elem(lhs[i], rhs[i], p.rtol, p.atol, eq_nan);
    }
  }
}

#define REGISTER_DENSE_ISCLOSE(DTYPE)                                    \
  template [[host_name("dense_isclose_" #DTYPE)]] kernel void            \
  dense_isclose<DTYPE>(device bool * out [[buffer(0)]],                  \
                       device const DTYPE * lhs [[buffer(1)]],           \
                       device const DTYPE * rhs [[buffer(2)]],           \
                       constant IsCloseParams & p [[buffer(3)]],         \
                       uint tid [[thread_position_in_grid]]);

REGISTER_DENSE_ISCLOSE(float)
REGISTER_DENSE_ISCLOSE(half)
REGISTER_DENSE_ISCLOSE(bfloat)
REGISTER_DENSE_ISCLOSE(long)
REGISTER_DENSE_ISCLOSE(int)
REGISTER_DENSE_ISCLOSE(short)
REGISTER_DENSE_ISCLOSE(char)
REGISTER_DENSE_ISCLOSE(uchar)
REGISTER_DENSE_ISCLOSE(bool)
