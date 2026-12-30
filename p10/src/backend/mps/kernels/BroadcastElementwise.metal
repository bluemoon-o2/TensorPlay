// Stride-addressed and dense elementwise binary, ternary, where, and repeat
// kernels supporting float, half, bfloat (with FP32 internal math), int, long,
// and bool storage types.

#include <metal_stdlib>

#include "common.h"
#include "utils.h"

using namespace metal;
using p10::metal::ILP_PER_THREAD;
using p10::metal::opmath_t;

// `sizes` and stride arrays are ordered fastest-varying dimension first.
template <typename IndexType>
inline IndexType element_offset(uint linear, constant uint* sizes,
                                constant IndexType* strides, uint ndim) {
  IndexType offset = 0;
  uint remaining = linear;
  for (uint d = 0; d < ndim; ++d) {
    uint coord = remaining % sizes[d];
    remaining /= sizes[d];
    offset += static_cast<IndexType>(coord) * strides[d];
  }
  return offset;
}

struct add_op {
  template <typename T>
  static inline T apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) + static_cast<acc_t>(rhs));
  }
  template <typename T>
  static inline T apply_scalar(T lhs, opmath_t<T> rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) + rhs);
  }
};

struct sub_op {
  template <typename T>
  static inline T apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) - static_cast<acc_t>(rhs));
  }
  template <typename T>
  static inline T apply_scalar(T lhs, opmath_t<T> rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) - rhs);
  }
};

struct mul_op {
  template <typename T>
  static inline T apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) * static_cast<acc_t>(rhs));
  }
  template <typename T>
  static inline T apply_scalar(T lhs, opmath_t<T> rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) * rhs);
  }
};

struct div_op {
  template <typename T>
  static inline T apply(T lhs, T rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) / static_cast<acc_t>(rhs));
  }
  template <typename T>
  static inline T apply_scalar(T lhs, opmath_t<T> rhs) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(lhs) / rhs);
  }
};

// Exact small-integer-exponent fast path + precise pow fallback.
inline float pow_float_exact(float x, float y) {
  if (y == 0.0f) {
    return 1.0f;
  }
  if (y == 1.0f) {
    return x;
  }
  if (y == 2.0f) {
    return x * x;
  }
  if (y == 3.0f) {
    return x * x * x;
  }
  if (y == -1.0f) {
    return 1.0f / x;
  }
  if (y == 0.5f) {
    return ::metal::precise::sqrt(x);
  }
  if (::metal::isfinite(y) && ::metal::trunc(y) == y &&
      ::metal::abs(y) <= 32.0f) {
    const int n = static_cast<int>(y);
    const bool neg_exp = n < 0;
    uint un = static_cast<uint>(neg_exp ? -n : n);
    float base = x;
    float acc = 1.0f;
    while (un > 0u) {
      if ((un & 1u) != 0u) {
        acc *= base;
      }
      un >>= 1u;
      if (un > 0u) {
        base *= base;
      }
    }
    return neg_exp ? (1.0f / acc) : acc;
  }
  return ::metal::precise::pow(x, y);
}

struct pow_op {
  template <typename T>
  static inline T apply(T lhs, T rhs) {
    return static_cast<T>(
        pow_float_exact(static_cast<float>(lhs), static_cast<float>(rhs)));
  }
  template <typename T>
  static inline T apply_scalar(T lhs, opmath_t<T> rhs) {
    return static_cast<T>(
        pow_float_exact(static_cast<float>(lhs), static_cast<float>(rhs)));
  }
};

// maximum / minimum: NaN propagates; tie yields rhs.
struct maximum_op {
  template <typename T>
  static inline T apply(T lhs, T rhs) {
    const float a = static_cast<float>(lhs);
    const float b = static_cast<float>(rhs);
    return (::metal::isnan(a) || a > b) ? lhs : rhs;
  }
  template <typename T>
  static inline T apply_scalar(T lhs, opmath_t<T> rhs) {
    const float a = static_cast<float>(lhs);
    const float b = static_cast<float>(rhs);
    return (::metal::isnan(a) || a > b) ? lhs : static_cast<T>(b);
  }
};

struct minimum_op {
  template <typename T>
  static inline T apply(T lhs, T rhs) {
    const float a = static_cast<float>(lhs);
    const float b = static_cast<float>(rhs);
    return (::metal::isnan(a) || a < b) ? lhs : rhs;
  }
  template <typename T>
  static inline T apply_scalar(T lhs, opmath_t<T> rhs) {
    const float a = static_cast<float>(lhs);
    const float b = static_cast<float>(rhs);
    return (::metal::isnan(a) || a < b) ? lhs : static_cast<T>(b);
  }
};

template <typename T, typename Op>
kernel void broadcast_binary(device T* out [[buffer(0)]],
                             device const T* lhs [[buffer(1)]],
                             device const T* rhs [[buffer(2)]],
                             constant uint& ndim [[buffer(3)]],
                             constant uint* sizes [[buffer(4)]],
                             constant int* lhs_strides [[buffer(5)]],
                             constant int* rhs_strides [[buffer(6)]],
                             uint tid [[thread_position_in_grid]]) {
  out[tid] = Op::apply(lhs[element_offset<int>(tid, sizes, lhs_strides, ndim)],
                       rhs[element_offset<int>(tid, sizes, rhs_strides, ndim)]);
}

template <typename T, typename Op>
kernel void broadcast_binary_ilp(device T* out [[buffer(0)]],
                                 device const T* lhs [[buffer(1)]],
                                 device const T* rhs [[buffer(2)]],
                                 constant uint& ndim [[buffer(3)]],
                                 constant uint* sizes [[buffer(4)]],
                                 constant int* lhs_strides [[buffer(5)]],
                                 constant int* rhs_strides [[buffer(6)]],
                                 constant uint& total [[buffer(7)]],
                                 uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint inner = sizes[0];
  if (total >= ILP_PER_THREAD && first <= total - ILP_PER_THREAD) {
    uint remaining = first / inner;
    int lhs_outer = 0;
    int rhs_outer = 0;
    for (uint d = 1; d < ndim; ++d) {
      const uint coord = remaining % sizes[d];
      remaining /= sizes[d];
      lhs_outer += static_cast<int>(coord) * lhs_strides[d];
      rhs_outer += static_cast<int>(coord) * rhs_strides[d];
    }
    const uint start = first % inner;
    const int lhs_first = lhs_outer + static_cast<int>(start) * lhs_strides[0];
    const int rhs_first = rhs_outer + static_cast<int>(start) * rhs_strides[0];
    array<T, ILP_PER_THREAD> left;
    array<T, ILP_PER_THREAD> right;
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      left[j] = lhs[lhs_first + static_cast<int>(j) * lhs_strides[0]];
      right[j] = rhs[rhs_first + static_cast<int>(j) * rhs_strides[0]];
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      left[j] = Op::apply(left[j], right[j]);
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = left[j];
    }
  } else {
    for (uint i = first; i < total; ++i) {
      out[i] = Op::apply(
          lhs[element_offset<int>(i, sizes, lhs_strides, ndim)],
          rhs[element_offset<int>(i, sizes, rhs_strides, ndim)]);
    }
  }
}

#define REGISTER_BROADCAST_BINARY(OP, DTYPE)                   \
  template [[host_name("broadcast_" #OP "_" #DTYPE)]]          \
  kernel void broadcast_binary<DTYPE, OP##_op>(                \
      device DTYPE* out [[buffer(0)]],                         \
      device const DTYPE* lhs [[buffer(1)]],                   \
      device const DTYPE* rhs [[buffer(2)]],                   \
      constant uint& ndim [[buffer(3)]],                       \
      constant uint* sizes [[buffer(4)]],                      \
      constant int* lhs_strides [[buffer(5)]],                 \
      constant int* rhs_strides [[buffer(6)]],                 \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_BROADCAST_FLOAT_DTYPES(OP) \
  REGISTER_BROADCAST_BINARY(OP, float)      \
  REGISTER_BROADCAST_BINARY(OP, half)       \
  REGISTER_BROADCAST_BINARY(OP, bfloat)

#define REGISTER_BROADCAST_DTYPES(OP)   \
  REGISTER_BROADCAST_FLOAT_DTYPES(OP)   \
  REGISTER_BROADCAST_BINARY(OP, long)   \
  REGISTER_BROADCAST_BINARY(OP, int)

REGISTER_BROADCAST_DTYPES(add)
REGISTER_BROADCAST_DTYPES(sub)
REGISTER_BROADCAST_DTYPES(mul)
REGISTER_BROADCAST_FLOAT_DTYPES(div)
REGISTER_BROADCAST_FLOAT_DTYPES(pow)
REGISTER_BROADCAST_FLOAT_DTYPES(maximum)
REGISTER_BROADCAST_FLOAT_DTYPES(minimum)

#define REGISTER_BROADCAST_BINARY_ILP(OP, DTYPE)                   \
  template [[host_name("broadcast_" #OP "_" #DTYPE "_ilp")]]       \
  kernel void broadcast_binary_ilp<DTYPE, OP##_op>(                \
      device DTYPE * out [[buffer(0)]],                            \
      device const DTYPE * lhs [[buffer(1)]],                      \
      device const DTYPE * rhs [[buffer(2)]],                      \
      constant uint & ndim [[buffer(3)]],                          \
      constant uint * sizes [[buffer(4)]],                         \
      constant int * lhs_strides [[buffer(5)]],                    \
      constant int * rhs_strides [[buffer(6)]],                    \
      constant uint & total [[buffer(7)]],                         \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_BROADCAST_ILP_FLOAT_DTYPES(OP) \
  REGISTER_BROADCAST_BINARY_ILP(OP, float)      \
  REGISTER_BROADCAST_BINARY_ILP(OP, half)       \
  REGISTER_BROADCAST_BINARY_ILP(OP, bfloat)

#define REGISTER_BROADCAST_ILP_DTYPES(OP)   \
  REGISTER_BROADCAST_ILP_FLOAT_DTYPES(OP)   \
  REGISTER_BROADCAST_BINARY_ILP(OP, long)   \
  REGISTER_BROADCAST_BINARY_ILP(OP, int)

REGISTER_BROADCAST_ILP_DTYPES(add)
REGISTER_BROADCAST_ILP_DTYPES(sub)
REGISTER_BROADCAST_ILP_DTYPES(mul)
REGISTER_BROADCAST_ILP_FLOAT_DTYPES(div)
REGISTER_BROADCAST_ILP_FLOAT_DTYPES(pow)
REGISTER_BROADCAST_ILP_FLOAT_DTYPES(maximum)
REGISTER_BROADCAST_ILP_FLOAT_DTYPES(minimum)

// Dense binary kernels: unit-stride same-shape operands with ILP unrolling.
template <typename T, typename Op>
kernel void dense_binary(device T* out [[buffer(0)]],
                         device const T* lhs [[buffer(1)]],
                         device const T* rhs [[buffer(2)]],
                         constant uint& numel [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
    array<T, ILP_PER_THREAD> left;
    array<T, ILP_PER_THREAD> right;
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      left[j] = lhs[first + j];
      right[j] = rhs[first + j];
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      left[j] = Op::apply(left[j], right[j]);
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = left[j];
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = Op::apply(lhs[i], rhs[i]);
    }
  }
}

// Scalar operand travels in opmath_t<T> (float for float/half/bfloat, long for
// long, int for int) for full precision and simple host binding.
template <typename T, typename Op>
kernel void dense_scalar_binary(device T* out [[buffer(0)]],
                                device const T* lhs [[buffer(1)]],
                                constant opmath_t<T>& rhs [[buffer(2)]],
                                constant uint& numel [[buffer(3)]],
                                uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
    array<T, ILP_PER_THREAD> values;
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      values[j] = lhs[first + j];
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      values[j] = Op::apply_scalar(values[j], rhs);
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = values[j];
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = Op::apply_scalar(lhs[i], rhs);
    }
  }
}

template <typename Op>
inline float4 apply_binary4(float4 a, float4 b) {
  return float4(Op::apply(a.x, b.x), Op::apply(a.y, b.y),
                Op::apply(a.z, b.z), Op::apply(a.w, b.w));
}

template <typename Op>
inline float4 apply_binary4(float4 a, float b) {
  return float4(Op::apply_scalar(a.x, b), Op::apply_scalar(a.y, b),
                Op::apply_scalar(a.z, b), Op::apply_scalar(a.w, b));
}

template <typename Op>
kernel void dense_binary_vec(device float4* out [[buffer(0)]],
                             device const float4* lhs [[buffer(1)]],
                             device const float4* rhs [[buffer(2)]],
                             constant uint& nvec [[buffer(3)]],
                             uint tid [[thread_position_in_grid]]) {
  if (tid < nvec) {
    out[tid] = apply_binary4<Op>(lhs[tid], rhs[tid]);
  }
}

template <typename Op>
kernel void dense_scalar_binary_vec(device float4* out [[buffer(0)]],
                                    device const float4* lhs [[buffer(1)]],
                                    constant float& rhs [[buffer(2)]],
                                    constant uint& nvec [[buffer(3)]],
                                    uint tid [[thread_position_in_grid]]) {
  if (tid < nvec) {
    out[tid] = apply_binary4<Op>(lhs[tid], rhs);
  }
}

#define REGISTER_DENSE_BINARY(OP, DTYPE)                       \
  template [[host_name("dense_" #OP "_" #DTYPE)]]              \
  kernel void dense_binary<DTYPE, OP##_op>(                    \
      device DTYPE * out [[buffer(0)]],                        \
      device const DTYPE * lhs [[buffer(1)]],                  \
      device const DTYPE * rhs [[buffer(2)]],                  \
      constant uint & numel [[buffer(3)]],                     \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_DENSE_SCALAR_BINARY(OP, DTYPE)                \
  template [[host_name("dense_" #OP "_scalar_" #DTYPE)]]       \
  kernel void dense_scalar_binary<DTYPE, OP##_op>(             \
      device DTYPE * out [[buffer(0)]],                        \
      device const DTYPE * lhs [[buffer(1)]],                  \
      constant opmath_t<DTYPE> & rhs [[buffer(2)]],            \
      constant uint & numel [[buffer(3)]],                     \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_DENSE_BINARY_VEC(OP)                 \
  template [[host_name("dense_vec_" #OP "_float")]]   \
  kernel void dense_binary_vec<OP##_op>(              \
      device float4 * out [[buffer(0)]],              \
      device const float4 * lhs [[buffer(1)]],        \
      device const float4 * rhs [[buffer(2)]],        \
      constant uint & nvec [[buffer(3)]],             \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_DENSE_SCALAR_BINARY_VEC(OP)             \
  template [[host_name("dense_vec_" #OP "_scalar_float")]] \
  kernel void dense_scalar_binary_vec<OP##_op>(          \
      device float4 * out [[buffer(0)]],                 \
      device const float4 * lhs [[buffer(1)]],           \
      constant float & rhs [[buffer(2)]],                \
      constant uint & nvec [[buffer(3)]],                \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_DENSE_FLOAT_DTYPES(OP) \
  REGISTER_DENSE_BINARY(OP, float)      \
  REGISTER_DENSE_BINARY(OP, half)       \
  REGISTER_DENSE_BINARY(OP, bfloat)

#define REGISTER_DENSE_DTYPES(OP)       \
  REGISTER_DENSE_FLOAT_DTYPES(OP)       \
  REGISTER_DENSE_BINARY(OP, long)       \
  REGISTER_DENSE_BINARY(OP, int)

#define REGISTER_DENSE_SCALAR_FLOAT_DTYPES(OP) \
  REGISTER_DENSE_SCALAR_BINARY(OP, float)      \
  REGISTER_DENSE_SCALAR_BINARY(OP, half)       \
  REGISTER_DENSE_SCALAR_BINARY(OP, bfloat)

#define REGISTER_DENSE_SCALAR_DTYPES(OP)       \
  REGISTER_DENSE_SCALAR_FLOAT_DTYPES(OP)       \
  REGISTER_DENSE_SCALAR_BINARY(OP, long)       \
  REGISTER_DENSE_SCALAR_BINARY(OP, int)

REGISTER_DENSE_DTYPES(add)
REGISTER_DENSE_DTYPES(sub)
REGISTER_DENSE_DTYPES(mul)
REGISTER_DENSE_SCALAR_DTYPES(add)
REGISTER_DENSE_SCALAR_DTYPES(sub)
REGISTER_DENSE_SCALAR_DTYPES(mul)

REGISTER_DENSE_BINARY_VEC(add)
REGISTER_DENSE_BINARY_VEC(sub)
REGISTER_DENSE_BINARY_VEC(mul)
REGISTER_DENSE_SCALAR_BINARY_VEC(add)
REGISTER_DENSE_SCALAR_BINARY_VEC(sub)
REGISTER_DENSE_SCALAR_BINARY_VEC(mul)

REGISTER_DENSE_FLOAT_DTYPES(div)
REGISTER_DENSE_SCALAR_FLOAT_DTYPES(div)
REGISTER_DENSE_BINARY_VEC(div)
REGISTER_DENSE_SCALAR_BINARY_VEC(div)

REGISTER_DENSE_FLOAT_DTYPES(pow)
REGISTER_DENSE_SCALAR_FLOAT_DTYPES(pow)
REGISTER_DENSE_BINARY_VEC(pow)
REGISTER_DENSE_SCALAR_BINARY_VEC(pow)

REGISTER_DENSE_FLOAT_DTYPES(maximum)
REGISTER_DENSE_FLOAT_DTYPES(minimum)
REGISTER_DENSE_BINARY_VEC(maximum)
REGISTER_DENSE_BINARY_VEC(minimum)

// Ternary forms: out = self + value * lhs * rhs (addcmul) or
// self + value * lhs / rhs (addcdiv), computed in opmath_t<T>.
struct addcmul_op {
  template <typename T>
  static inline T apply(T self, T lhs, T rhs, opmath_t<T> value) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(self) +
                          value * static_cast<acc_t>(lhs) *
                              static_cast<acc_t>(rhs));
  }
};

struct addcdiv_op {
  template <typename T>
  static inline T apply(T self, T lhs, T rhs, opmath_t<T> value) {
    using acc_t = opmath_t<T>;
    return static_cast<T>(static_cast<acc_t>(self) +
                          value * static_cast<acc_t>(lhs) /
                              static_cast<acc_t>(rhs));
  }
};

template <typename T, typename Op>
kernel void broadcast_ternary(
    device T* out [[buffer(0)]],
    device const T* self [[buffer(1)]],
    device const T* lhs [[buffer(2)]],
    device const T* rhs [[buffer(3)]],
    constant opmath_t<T>& value [[buffer(4)]],
    constant uint& ndim [[buffer(5)]],
    constant uint* sizes [[buffer(6)]],
    constant int* self_strides [[buffer(7)]],
    constant int* lhs_strides [[buffer(8)]],
    constant int* rhs_strides [[buffer(9)]],
    uint tid [[thread_position_in_grid]]) {
  out[tid] = Op::apply(
      self[element_offset<int>(tid, sizes, self_strides, ndim)],
      lhs[element_offset<int>(tid, sizes, lhs_strides, ndim)],
      rhs[element_offset<int>(tid, sizes, rhs_strides, ndim)],
      value);
}

#define REGISTER_BROADCAST_TERNARY(OP, DTYPE)                        \
  template [[host_name("broadcast_" #OP "_" #DTYPE)]] kernel void    \
  broadcast_ternary<DTYPE, OP##_op>(                                 \
      device DTYPE * out [[buffer(0)]],                              \
      device const DTYPE * self [[buffer(1)]],                       \
      device const DTYPE * lhs [[buffer(2)]],                        \
      device const DTYPE * rhs [[buffer(3)]],                        \
      constant opmath_t<DTYPE> & value [[buffer(4)]],                \
      constant uint & ndim [[buffer(5)]],                            \
      constant uint * sizes [[buffer(6)]],                           \
      constant int * self_strides [[buffer(7)]],                     \
      constant int * lhs_strides [[buffer(8)]],                      \
      constant int * rhs_strides [[buffer(9)]],                      \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_BROADCAST_TERNARY_DTYPES(OP) \
  REGISTER_BROADCAST_TERNARY(OP, float)       \
  REGISTER_BROADCAST_TERNARY(OP, half)        \
  REGISTER_BROADCAST_TERNARY(OP, bfloat)      \
  REGISTER_BROADCAST_TERNARY(OP, long)        \
  REGISTER_BROADCAST_TERNARY(OP, int)

REGISTER_BROADCAST_TERNARY_DTYPES(addcmul)
REGISTER_BROADCAST_TERNARY_DTYPES(addcdiv)

template <typename T, typename Op>
kernel void broadcast_ternary_ilp(
    device T* out [[buffer(0)]],
    device const T* self [[buffer(1)]],
    device const T* lhs [[buffer(2)]],
    device const T* rhs [[buffer(3)]],
    constant opmath_t<T>& value [[buffer(4)]],
    constant uint& ndim [[buffer(5)]],
    constant uint* sizes [[buffer(6)]],
    constant int* self_strides [[buffer(7)]],
    constant int* lhs_strides [[buffer(8)]],
    constant int* rhs_strides [[buffer(9)]],
    constant uint& total [[buffer(10)]],
    uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint inner = sizes[0];
  if (total >= ILP_PER_THREAD && first <= total - ILP_PER_THREAD) {
    uint remaining = first / inner;
    int self_outer = 0;
    int lhs_outer = 0;
    int rhs_outer = 0;
    for (uint d = 1; d < ndim; ++d) {
      const uint coord = remaining % sizes[d];
      remaining /= sizes[d];
      self_outer += static_cast<int>(coord) * self_strides[d];
      lhs_outer += static_cast<int>(coord) * lhs_strides[d];
      rhs_outer += static_cast<int>(coord) * rhs_strides[d];
    }
    const uint start = first % inner;
    const int self_first =
        self_outer + static_cast<int>(start) * self_strides[0];
    const int lhs_first =
        lhs_outer + static_cast<int>(start) * lhs_strides[0];
    const int rhs_first =
        rhs_outer + static_cast<int>(start) * rhs_strides[0];
    array<T, ILP_PER_THREAD> values;
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      values[j] = Op::apply(
          self[self_first + static_cast<int>(j) * self_strides[0]],
          lhs[lhs_first + static_cast<int>(j) * lhs_strides[0]],
          rhs[rhs_first + static_cast<int>(j) * rhs_strides[0]], value);
    }
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = values[j];
    }
  } else {
    for (uint i = first; i < total; ++i) {
      out[i] = Op::apply(
          self[element_offset<int>(i, sizes, self_strides, ndim)],
          lhs[element_offset<int>(i, sizes, lhs_strides, ndim)],
          rhs[element_offset<int>(i, sizes, rhs_strides, ndim)], value);
    }
  }
}

#define REGISTER_BROADCAST_TERNARY_ILP(OP, DTYPE)                    \
  template [[host_name("broadcast_" #OP "_" #DTYPE "_ilp")]]         \
  kernel void broadcast_ternary_ilp<DTYPE, OP##_op>(                 \
      device DTYPE * out [[buffer(0)]],                              \
      device const DTYPE * self [[buffer(1)]],                       \
      device const DTYPE * lhs [[buffer(2)]],                        \
      device const DTYPE * rhs [[buffer(3)]],                        \
      constant opmath_t<DTYPE> & value [[buffer(4)]],                \
      constant uint & ndim [[buffer(5)]],                            \
      constant uint * sizes [[buffer(6)]],                           \
      constant int * self_strides [[buffer(7)]],                     \
      constant int * lhs_strides [[buffer(8)]],                      \
      constant int * rhs_strides [[buffer(9)]],                      \
      constant uint & total [[buffer(10)]],                          \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_BROADCAST_TERNARY_ILP_DTYPES(OP) \
  REGISTER_BROADCAST_TERNARY_ILP(OP, float)       \
  REGISTER_BROADCAST_TERNARY_ILP(OP, half)        \
  REGISTER_BROADCAST_TERNARY_ILP(OP, bfloat)      \
  REGISTER_BROADCAST_TERNARY_ILP(OP, long)        \
  REGISTER_BROADCAST_TERNARY_ILP(OP, int)

REGISTER_BROADCAST_TERNARY_ILP_DTYPES(addcmul)
REGISTER_BROADCAST_TERNARY_ILP_DTYPES(addcdiv)

// where: out = condition ? lhs : rhs.
template <typename T>
kernel void broadcast_where(device T* out [[buffer(0)]],
                            device const bool* cond [[buffer(1)]],
                            device const T* lhs [[buffer(2)]],
                            device const T* rhs [[buffer(3)]],
                            constant uint& ndim [[buffer(4)]],
                            constant uint* sizes [[buffer(5)]],
                            constant int* cond_strides [[buffer(6)]],
                            constant int* lhs_strides [[buffer(7)]],
                            constant int* rhs_strides [[buffer(8)]],
                            uint tid [[thread_position_in_grid]]) {
  out[tid] =
      cond[element_offset<int>(tid, sizes, cond_strides, ndim)]
          ? lhs[element_offset<int>(tid, sizes, lhs_strides, ndim)]
          : rhs[element_offset<int>(tid, sizes, rhs_strides, ndim)];
}

#define REGISTER_BROADCAST_WHERE(DTYPE)                             \
  template [[host_name("broadcast_where_" #DTYPE)]] kernel void     \
  broadcast_where<DTYPE>(                                           \
      device DTYPE * out [[buffer(0)]],                             \
      device const bool * cond [[buffer(1)]],                       \
      device const DTYPE * lhs [[buffer(2)]],                       \
      device const DTYPE * rhs [[buffer(3)]],                       \
      constant uint & ndim [[buffer(4)]],                           \
      constant uint * sizes [[buffer(5)]],                          \
      constant int * cond_strides [[buffer(6)]],                    \
      constant int * lhs_strides [[buffer(7)]],                     \
      constant int * rhs_strides [[buffer(8)]],                     \
      uint tid [[thread_position_in_grid]]);

template <typename T>
kernel void where_dense(device T* out [[buffer(0)]],
                        device const bool* cond [[buffer(1)]],
                        device const T* lhs [[buffer(2)]],
                        device const T* rhs [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
  out[tid] = cond[tid] ? lhs[tid] : rhs[tid];
}

#define REGISTER_WHERE_DENSE(DTYPE)                             \
  template [[host_name("where_dense_" #DTYPE)]] kernel void     \
  where_dense<DTYPE>(                                           \
      device DTYPE * out [[buffer(0)]],                         \
      device const bool * cond [[buffer(1)]],                   \
      device const DTYPE * lhs [[buffer(2)]],                   \
      device const DTYPE * rhs [[buffer(3)]],                   \
      uint tid [[thread_position_in_grid]]);

REGISTER_WHERE_DENSE(float)
REGISTER_WHERE_DENSE(half)
REGISTER_WHERE_DENSE(bfloat)
REGISTER_WHERE_DENSE(long)
REGISTER_WHERE_DENSE(int)
REGISTER_WHERE_DENSE(bool)

REGISTER_BROADCAST_WHERE(float)
REGISTER_BROADCAST_WHERE(half)
REGISTER_BROADCAST_WHERE(bfloat)
REGISTER_BROADCAST_WHERE(long)
REGISTER_BROADCAST_WHERE(int)
REGISTER_BROADCAST_WHERE(bool)

// Generic byte-width tiling kernel for `repeat`: tiles a contiguous input
// tensor along every dimension using modulo indexing (fastest-varying dim 0).
template <typename Elem>
kernel void repeat_tile(device Elem* out [[buffer(0)]],
                        device const Elem* src [[buffer(1)]],
                        constant uint& ndim [[buffer(2)]],
                        constant uint* out_sizes [[buffer(3)]],
                        constant uint* in_sizes [[buffer(4)]],
                        constant uint* in_strides [[buffer(5)]],
                        constant uint& total [[buffer(6)]],
                        uint tid [[thread_position_in_grid]]) {
  if (tid >= total) {
    return;
  }
  uint remaining = tid;
  uint src_offset = 0;
  for (uint d = 0; d < ndim; ++d) {
    const uint coord = remaining % out_sizes[d];
    remaining /= out_sizes[d];
    src_offset += (coord % in_sizes[d]) * in_strides[d];
  }
  out[tid] = src[src_offset];
}

#define REGISTER_REPEAT_TILE(NAME, ELEM)                         \
  template [[host_name("repeat_tile_" #NAME)]] kernel void       \
  repeat_tile<ELEM>(                                             \
      device ELEM * out [[buffer(0)]],                           \
      device const ELEM * src [[buffer(1)]],                     \
      constant uint & ndim [[buffer(2)]],                        \
      constant uint * out_sizes [[buffer(3)]],                   \
      constant uint * in_sizes [[buffer(4)]],                    \
      constant uint * in_strides [[buffer(5)]],                  \
      constant uint & total [[buffer(6)]],                       \
      uint tid [[thread_position_in_grid]]);

REGISTER_REPEAT_TILE(b1, uchar)
REGISTER_REPEAT_TILE(b2, ushort)
REGISTER_REPEAT_TILE(b4, uint)
REGISTER_REPEAT_TILE(b8, ulong)

// ---------------------------------------------------------------------------
// Zero-allocation in-place & alpha-scaled dense arithmetic kernels
// (uses device T* to allow legal in-place updates without constant-cache alias)
// ---------------------------------------------------------------------------

struct DenseAlphaParams {
  uint numel;
  float alpha;
};

template <typename T>
kernel void inplace_add_alpha(device T* self [[buffer(0)]],
                              device const T* other [[buffer(1)]],
                              constant DenseAlphaParams& p [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float a = p.alpha;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      self[first + j] = static_cast<T>(
          ::metal::fma(a, static_cast<float>(other[first + j]),
                       static_cast<float>(self[first + j])));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      self[i] = static_cast<T>(
          ::metal::fma(a, static_cast<float>(other[i]),
                       static_cast<float>(self[i])));
    }
  }
}

template <typename T>
kernel void inplace_sub_alpha(device T* self [[buffer(0)]],
                              device const T* other [[buffer(1)]],
                              constant DenseAlphaParams& p [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float neg_a = -p.alpha;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      self[first + j] = static_cast<T>(
          ::metal::fma(neg_a, static_cast<float>(other[first + j]),
                       static_cast<float>(self[first + j])));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      self[i] = static_cast<T>(
          ::metal::fma(neg_a, static_cast<float>(other[i]),
                       static_cast<float>(self[i])));
    }
  }
}

template <typename T>
kernel void dense_add_alpha(device T* out [[buffer(0)]],
                            device const T* lhs [[buffer(1)]],
                            device const T* rhs [[buffer(2)]],
                            constant DenseAlphaParams& p [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float a = p.alpha;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(
          ::metal::fma(a, static_cast<float>(rhs[first + j]),
                       static_cast<float>(lhs[first + j])));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(
          ::metal::fma(a, static_cast<float>(rhs[i]),
                       static_cast<float>(lhs[i])));
    }
  }
}

template <typename T>
kernel void dense_sub_alpha(device T* out [[buffer(0)]],
                            device const T* lhs [[buffer(1)]],
                            device const T* rhs [[buffer(2)]],
                            constant DenseAlphaParams& p [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float neg_a = -p.alpha;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(
          ::metal::fma(neg_a, static_cast<float>(rhs[first + j]),
                       static_cast<float>(lhs[first + j])));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(
          ::metal::fma(neg_a, static_cast<float>(rhs[i]),
                       static_cast<float>(lhs[i])));
    }
  }
}

template <typename T, typename Op>
kernel void inplace_binary(device T* self [[buffer(0)]],
                           device const T* other [[buffer(1)]],
                           constant uint& numel [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      self[first + j] = Op::apply(self[first + j], other[first + j]);
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      self[i] = Op::apply(self[i], other[i]);
    }
  }
}

template <typename T, typename Op>
kernel void inplace_scalar_binary(device T* self [[buffer(0)]],
                                  constant float& rhs [[buffer(1)]],
                                  constant uint& numel [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      self[first + j] = Op::apply_scalar(self[first + j], rhs);
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      self[i] = Op::apply_scalar(self[i], rhs);
    }
  }
}

#define REGISTER_INPLACE_ARITH_DTYPE(DTYPE)                                \
  template [[host_name("inplace_add_alpha_" #DTYPE)]] kernel void          \
  inplace_add_alpha<DTYPE>(device DTYPE * self [[buffer(0)]],              \
                           device const DTYPE * other [[buffer(1)]],       \
                           constant DenseAlphaParams & p [[buffer(2)]],    \
                           uint tid [[thread_position_in_grid]]);          \
  template [[host_name("inplace_sub_alpha_" #DTYPE)]] kernel void          \
  inplace_sub_alpha<DTYPE>(device DTYPE * self [[buffer(0)]],              \
                           device const DTYPE * other [[buffer(1)]],       \
                           constant DenseAlphaParams & p [[buffer(2)]],    \
                           uint tid [[thread_position_in_grid]]);          \
  template [[host_name("dense_add_alpha_" #DTYPE)]] kernel void            \
  dense_add_alpha<DTYPE>(device DTYPE * out [[buffer(0)]],                 \
                         device const DTYPE * lhs [[buffer(1)]],           \
                         device const DTYPE * rhs [[buffer(2)]],           \
                         constant DenseAlphaParams & p [[buffer(3)]],      \
                         uint tid [[thread_position_in_grid]]);            \
  template [[host_name("dense_sub_alpha_" #DTYPE)]] kernel void            \
  dense_sub_alpha<DTYPE>(device DTYPE * out [[buffer(0)]],                 \
                         device const DTYPE * lhs [[buffer(1)]],           \
                         device const DTYPE * rhs [[buffer(2)]],           \
                         constant DenseAlphaParams & p [[buffer(3)]],      \
                         uint tid [[thread_position_in_grid]]);            \
  template [[host_name("inplace_mul_" #DTYPE)]] kernel void                \
  inplace_binary<DTYPE, mul_op>(device DTYPE * self [[buffer(0)]],         \
                                device const DTYPE * other [[buffer(1)]],  \
                                constant uint & numel [[buffer(2)]],       \
                                uint tid [[thread_position_in_grid]]);     \
  template [[host_name("inplace_div_" #DTYPE)]] kernel void                \
  inplace_binary<DTYPE, div_op>(device DTYPE * self [[buffer(0)]],         \
                                device const DTYPE * other [[buffer(1)]],  \
                                constant uint & numel [[buffer(2)]],       \
                                uint tid [[thread_position_in_grid]]);     \
  template [[host_name("inplace_add_scalar_" #DTYPE)]] kernel void         \
  inplace_scalar_binary<DTYPE, add_op>(device DTYPE * self [[buffer(0)]],  \
                                       constant float & rhs [[buffer(1)]], \
                                       constant uint & numel [[buffer(2)]],\
                                       uint tid [[thread_position_in_grid]]); \
  template [[host_name("inplace_sub_scalar_" #DTYPE)]] kernel void         \
  inplace_scalar_binary<DTYPE, sub_op>(device DTYPE * self [[buffer(0)]],  \
                                       constant float & rhs [[buffer(1)]], \
                                       constant uint & numel [[buffer(2)]],\
                                       uint tid [[thread_position_in_grid]]); \
  template [[host_name("inplace_mul_scalar_" #DTYPE)]] kernel void         \
  inplace_scalar_binary<DTYPE, mul_op>(device DTYPE * self [[buffer(0)]],  \
                                       constant float & rhs [[buffer(1)]], \
                                       constant uint & numel [[buffer(2)]],\
                                       uint tid [[thread_position_in_grid]]); \
  template [[host_name("inplace_div_scalar_" #DTYPE)]] kernel void         \
  inplace_scalar_binary<DTYPE, div_op>(device DTYPE * self [[buffer(0)]],  \
                                       constant float & rhs [[buffer(1)]], \
                                       constant uint & numel [[buffer(2)]],\
                                       uint tid [[thread_position_in_grid]]);

REGISTER_INPLACE_ARITH_DTYPE(float)
REGISTER_INPLACE_ARITH_DTYPE(half)
REGISTER_INPLACE_ARITH_DTYPE(bfloat)

// Native Metal dense bitwise binary ops (bool + all integral storage types).
struct bitwise_and_op {
  template <typename T>
  static inline T apply(T a, T b) {
    return static_cast<T>(a & b);
  }
  static inline bool apply(bool a, bool b) {
    return a && b;
  }
};

struct bitwise_or_op {
  template <typename T>
  static inline T apply(T a, T b) {
    return static_cast<T>(a | b);
  }
  static inline bool apply(bool a, bool b) {
    return a || b;
  }
};

struct bitwise_xor_op {
  template <typename T>
  static inline T apply(T a, T b) {
    return static_cast<T>(a ^ b);
  }
  static inline bool apply(bool a, bool b) {
    return a != b;
  }
};

template <typename T, typename Op>
kernel void dense_bitwise_binary(device T* out [[buffer(0)]],
                                 device const T* lhs [[buffer(1)]],
                                 device const T* rhs [[buffer(2)]],
                                 constant uint& numel [[buffer(3)]],
                                 uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = Op::apply(lhs[first + j], rhs[first + j]);
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = Op::apply(lhs[i], rhs[i]);
    }
  }
}

#define REGISTER_DENSE_BITWISE_DTYPE(DTYPE)                                    \
  template [[host_name("dense_bitwise_and_" #DTYPE)]] kernel void              \
  dense_bitwise_binary<DTYPE, bitwise_and_op>(                                 \
      device DTYPE * out [[buffer(0)]],                                        \
      device const DTYPE * lhs [[buffer(1)]],                                  \
      device const DTYPE * rhs [[buffer(2)]],                                  \
      constant uint & numel [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("dense_bitwise_or_" #DTYPE)]] kernel void               \
  dense_bitwise_binary<DTYPE, bitwise_or_op>(                                  \
      device DTYPE * out [[buffer(0)]],                                        \
      device const DTYPE * lhs [[buffer(1)]],                                  \
      device const DTYPE * rhs [[buffer(2)]],                                  \
      constant uint & numel [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("dense_bitwise_xor_" #DTYPE)]] kernel void              \
  dense_bitwise_binary<DTYPE, bitwise_xor_op>(                                 \
      device DTYPE * out [[buffer(0)]],                                        \
      device const DTYPE * lhs [[buffer(1)]],                                  \
      device const DTYPE * rhs [[buffer(2)]],                                  \
      constant uint & numel [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);

REGISTER_DENSE_BITWISE_DTYPE(bool)
REGISTER_DENSE_BITWISE_DTYPE(uchar)
REGISTER_DENSE_BITWISE_DTYPE(char)
REGISTER_DENSE_BITWISE_DTYPE(short)
REGISTER_DENSE_BITWISE_DTYPE(int)
REGISTER_DENSE_BITWISE_DTYPE(long)

// ---------------------------------------------------------------------------
// Extended float & integer binary ops, nextafter, lerp, and fused_mul_add
// ---------------------------------------------------------------------------

struct BinaryExtParams {
  uint numel;
  uint op_id;
  float p0;
  float p1;
};

constant constexpr float kBinLog2E = 1.44269504088896340736f;

// Bit-level IEEE-754 predicates immune to fast-math (-ffinite-math-only).
inline bool bin_isnan_f(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool bin_isinf_f(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

inline bool bin_isposinf_f(float x) {
  return as_type<uint>(x) == 0x7F800000u;
}

// op_id:
// 0=copysign, 1=logaddexp, 2=logaddexp2, 3=heaviside, 4=div_floor, 5=div_trunc,
// 6=add_relu, 7=squared_difference, 8=clamp_min_tensor, 9=clamp_max_tensor,
// 10=fmax, 11=fmin
inline float eval_float_binary_ext(float a, float b, uint op_id) {
  switch (op_id) {
    case 0u:
      return ::metal::copysign(a, b);
    case 1u: {  // logaddexp
      if (bin_isnan_f(a) || bin_isnan_f(b)) {
        return NAN;
      }
      const float m = (a > b) ? a : b;
      if (bin_isinf_f(m)) {
        return m;
      }
      return m + p10::metal::log1p(::metal::precise::exp(-::metal::abs(a - b)));
    }
    case 2u: {  // logaddexp2
      if (bin_isnan_f(a) || bin_isnan_f(b)) {
        return NAN;
      }
      const float m = (a > b) ? a : b;
      if (bin_isinf_f(m)) {
        return m;
      }
      return m +
             p10::metal::log1p(::metal::precise::exp2(-::metal::abs(a - b))) *
                 kBinLog2E;
    }
    case 3u:  // heaviside
      return (a > 0.0f) ? 1.0f : ((a == 0.0f) ? b : 0.0f);
    case 4u:  // div_floor
      return p10::metal::div_floor(a, b);
    case 5u:  // div_trunc
      return ::metal::trunc(a / b);
    case 6u: {  // add_relu
      const float s = a + b;
      return s < 0.0f ? 0.0f : s;
    }
    case 7u: {  // squared_difference
      const float d = a - b;
      return d * d;
    }
    case 8u:  // clamp_min_tensor
      return (b > a) ? b : a;
    case 9u:  // clamp_max_tensor
      return (b < a) ? b : a;
    case 10u: {  // fmax (NaN-ignoring across fp32/fp16/bf16 under fast-math)
      const bool an = bin_isnan_f(a);
      const bool bn = bin_isnan_f(b);
      if (an && bn) {
        return NAN;
      }
      if (an) {
        return b;
      }
      if (bn) {
        return a;
      }
      return (a > b) ? a : b;
    }
    case 11u: {  // fmin (NaN-ignoring across fp32/fp16/bf16 under fast-math)
      const bool an = bin_isnan_f(a);
      const bool bn = bin_isnan_f(b);
      if (an && bn) {
        return NAN;
      }
      if (an) {
        return b;
      }
      if (bn) {
        return a;
      }
      return (a < b) ? a : b;
    }
    default:
      return a;
  }
}

template <typename T>
kernel void dense_binary_ext(device T* out [[buffer(0)]],
                             device const T* lhs [[buffer(1)]],
                             device const T* rhs [[buffer(2)]],
                             constant BinaryExtParams& p [[buffer(3)]],
                             uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint op = p.op_id;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(eval_float_binary_ext(
          static_cast<float>(lhs[first + j]),
          static_cast<float>(rhs[first + j]), op));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(eval_float_binary_ext(
          static_cast<float>(lhs[i]), static_cast<float>(rhs[i]), op));
    }
  }
}

// Type-specific nextafter helpers (avoids any Metal 3.2 if-constexpr usage).
inline float nextafter_elem(float a, float b) {
  return ::metal::nextafter(a, b);
}

inline half nextafter_elem(half a, half b) {
  return ::metal::nextafter(a, b);
}

inline bfloat nextafter_elem(bfloat from, bfloat to) {
  const float af = static_cast<float>(from);
  const float bf = static_cast<float>(to);
  if (bin_isnan_f(af) || bin_isnan_f(bf)) {
    return static_cast<bfloat>(NAN);
  }
  if (af == bf) {
    return to;
  }
  ushort ufrom = as_type<ushort>(from);
  if (af == 0.0f) {
    const ushort r = (as_type<ushort>(to) & static_cast<ushort>(0x8000u)) |
                     static_cast<ushort>(1u);
    return as_type<bfloat>(r);
  }
  if ((af < bf) == (af > 0.0f)) {
    ufrom += 1u;
  } else {
    ufrom -= 1u;
  }
  return as_type<bfloat>(ufrom);
}

template <typename T>
kernel void dense_nextafter(device T* out [[buffer(0)]],
                            device const T* lhs [[buffer(1)]],
                            device const T* rhs [[buffer(2)]],
                            constant uint& numel [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = nextafter_elem(lhs[first + j], rhs[first + j]);
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = nextafter_elem(lhs[i], rhs[i]);
    }
  }
}

// Signed vs unsigned integer helpers for shift, floor division, abs, relu.
template <typename T, ::metal::enable_if_t<::metal::is_signed_v<T>, bool> = true>
inline bool int_is_neg(T v) {
  return v < static_cast<T>(0);
}

template <typename T, ::metal::enable_if_t<!::metal::is_signed_v<T>, bool> = true>
inline bool int_is_neg(T /*v*/) {
  return false;
}

template <typename T, ::metal::enable_if_t<::metal::is_signed_v<T>, bool> = true>
inline T int_rshift_overflow_val(T v) {
  return v < static_cast<T>(0) ? static_cast<T>(-1) : static_cast<T>(0);
}

template <typename T, ::metal::enable_if_t<!::metal::is_signed_v<T>, bool> = true>
inline T int_rshift_overflow_val(T /*v*/) {
  return static_cast<T>(0);
}

template <typename T, ::metal::enable_if_t<::metal::is_signed_v<T>, bool> = true>
inline ulong int_abs_u64(T v) {
  const long lv = static_cast<long>(v);
  return (lv < 0L) ? static_cast<ulong>(0UL - static_cast<ulong>(lv))
                   : static_cast<ulong>(lv);
}

template <typename T, ::metal::enable_if_t<!::metal::is_signed_v<T>, bool> = true>
inline ulong int_abs_u64(T v) {
  return static_cast<ulong>(v);
}

template <typename T>
inline T eval_int_binary_ext(T a, T b, uint op_id) {
  const uint bits = static_cast<uint>(sizeof(T) * 8u);
  switch (op_id) {
    case 0u: {  // bitwise_left_shift
      if (int_is_neg(b) || static_cast<ulong>(b) >= static_cast<ulong>(bits)) {
        return static_cast<T>(0);
      }
      const ulong ua = static_cast<ulong>(a);
      return static_cast<T>(ua << static_cast<uint>(b));
    }
    case 1u: {  // bitwise_right_shift
      if (int_is_neg(b) || static_cast<ulong>(b) >= static_cast<ulong>(bits)) {
        return int_rshift_overflow_val(a);
      }
      return static_cast<T>(a >> static_cast<uint>(b));
    }
    case 2u: {  // div_floor
      if (b == static_cast<T>(0)) {
        return static_cast<T>(0);
      }
      T q = static_cast<T>(a / b);
      T r = static_cast<T>(a - static_cast<T>(q * b));
      if (r != static_cast<T>(0) && (int_is_neg(r) != int_is_neg(b))) {
        q = static_cast<T>(q - static_cast<T>(1));
      }
      return q;
    }
    case 3u:  // div_trunc
      return (b == static_cast<T>(0)) ? static_cast<T>(0)
                                      : static_cast<T>(a / b);
    case 4u: {  // gcd
      ulong x = int_abs_u64(a);
      ulong y = int_abs_u64(b);
      while (y != 0UL) {
        const ulong t = x % y;
        x = y;
        y = t;
      }
      return static_cast<T>(x);
    }
    case 5u: {  // lcm
      ulong x = int_abs_u64(a);
      ulong y = int_abs_u64(b);
      ulong g = x;
      ulong r = y;
      while (r != 0UL) {
        const ulong t = g % r;
        g = r;
        r = t;
      }
      if (g == 0UL) {
        return static_cast<T>(0);
      }
      return static_cast<T>((x / g) * y);
    }
    case 6u:  // heaviside
      return (a > static_cast<T>(0))
                 ? static_cast<T>(1)
                 : ((a == static_cast<T>(0)) ? b : static_cast<T>(0));
    case 7u:  // clamp_min_tensor
      return (b > a) ? b : a;
    case 8u:  // clamp_max_tensor
      return (b < a) ? b : a;
    case 9u: {  // add_relu
      const T s = static_cast<T>(a + b);
      return int_is_neg(s) ? static_cast<T>(0) : s;
    }
    case 10u: {  // squared_difference
      const T d = static_cast<T>(a - b);
      return static_cast<T>(d * d);
    }
    case 11u: {  // remainder
      if (b == static_cast<T>(0)) {
        return static_cast<T>(0);
      }
      T r = static_cast<T>(a % b);
      if (r != static_cast<T>(0) && (int_is_neg(r) != int_is_neg(b))) {
        r = static_cast<T>(r + b);
      }
      return r;
    }
    case 12u:  // fmod
      return (b == static_cast<T>(0)) ? static_cast<T>(0)
                                      : static_cast<T>(a % b);
    default:
      return a;
  }
}

template <typename T>
kernel void dense_int_binary_ext(device T* out [[buffer(0)]],
                                 device const T* lhs [[buffer(1)]],
                                 device const T* rhs [[buffer(2)]],
                                 constant BinaryExtParams& p [[buffer(3)]],
                                 uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint op = p.op_id;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = eval_int_binary_ext(lhs[first + j], rhs[first + j], op);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = eval_int_binary_ext(lhs[i], rhs[i], op);
    }
  }
}

template <typename T>
kernel void dense_lerp_scalar(device T* out [[buffer(0)]],
                              device const T* self [[buffer(1)]],
                              device const T* end [[buffer(2)]],
                              constant BinaryExtParams& p [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const float w = p.p0;
  const bool small_w = (::metal::abs(w) < 0.5f);
  const float omw = 1.0f - w;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float s = static_cast<float>(self[first + j]);
      const float e = static_cast<float>(end[first + j]);
      const float v = small_w ? ::metal::fma(w, e - s, s)
                              : (e - (e - s) * omw);
      out[first + j] = static_cast<T>(v);
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      const float s = static_cast<float>(self[i]);
      const float e = static_cast<float>(end[i]);
      const float v = small_w ? ::metal::fma(w, e - s, s)
                              : (e - (e - s) * omw);
      out[i] = static_cast<T>(v);
    }
  }
}

template <typename T>
kernel void dense_lerp_tensor(device T* out [[buffer(0)]],
                              device const T* self [[buffer(1)]],
                              device const T* end [[buffer(2)]],
                              device const T* weight [[buffer(3)]],
                              constant uint& numel [[buffer(4)]],
                              uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      const float s = static_cast<float>(self[first + j]);
      const float e = static_cast<float>(end[first + j]);
      const float w = static_cast<float>(weight[first + j]);
      const float v = (::metal::abs(w) < 0.5f) ? ::metal::fma(w, e - s, s)
                                               : (e - (e - s) * (1.0f - w));
      out[first + j] = static_cast<T>(v);
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      const float s = static_cast<float>(self[i]);
      const float e = static_cast<float>(end[i]);
      const float w = static_cast<float>(weight[i]);
      const float v = (::metal::abs(w) < 0.5f) ? ::metal::fma(w, e - s, s)
                                               : (e - (e - s) * (1.0f - w));
      out[i] = static_cast<T>(v);
    }
  }
}

template <typename T>
kernel void dense_fma_tensor(device T* out [[buffer(0)]],
                             device const T* a [[buffer(1)]],
                             device const T* b [[buffer(2)]],
                             device const T* c [[buffer(3)]],
                             constant uint& numel [[buffer(4)]],
                             uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  if (first + ILP_PER_THREAD <= numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(::metal::fma(
          static_cast<float>(a[first + j]), static_cast<float>(b[first + j]),
          static_cast<float>(c[first + j])));
    }
  } else {
    for (uint i = first; i < numel; ++i) {
      out[i] = static_cast<T>(::metal::fma(static_cast<float>(a[i]),
                                           static_cast<float>(b[i]),
                                           static_cast<float>(c[i])));
    }
  }
}

#define REGISTER_FLOAT_BINARY_EXT(DTYPE)                                    \
  template [[host_name("dense_binary_ext_" #DTYPE)]] kernel void            \
  dense_binary_ext<DTYPE>(device DTYPE * out [[buffer(0)]],                 \
                          device const DTYPE * lhs [[buffer(1)]],           \
                          device const DTYPE * rhs [[buffer(2)]],           \
                          constant BinaryExtParams & p [[buffer(3)]],       \
                          uint tid [[thread_position_in_grid]]);            \
  template [[host_name("dense_nextafter_" #DTYPE)]] kernel void             \
  dense_nextafter<DTYPE>(device DTYPE * out [[buffer(0)]],                  \
                         device const DTYPE * lhs [[buffer(1)]],            \
                         device const DTYPE * rhs [[buffer(2)]],            \
                         constant uint & numel [[buffer(3)]],               \
                         uint tid [[thread_position_in_grid]]);             \
  template [[host_name("dense_lerp_scalar_" #DTYPE)]] kernel void           \
  dense_lerp_scalar<DTYPE>(device DTYPE * out [[buffer(0)]],                \
                           device const DTYPE * self [[buffer(1)]],         \
                           device const DTYPE * end [[buffer(2)]],          \
                           constant BinaryExtParams & p [[buffer(3)]],      \
                           uint tid [[thread_position_in_grid]]);           \
  template [[host_name("dense_lerp_tensor_" #DTYPE)]] kernel void           \
  dense_lerp_tensor<DTYPE>(device DTYPE * out [[buffer(0)]],                \
                           device const DTYPE * self [[buffer(1)]],         \
                           device const DTYPE * end [[buffer(2)]],          \
                           device const DTYPE * weight [[buffer(3)]],       \
                           constant uint & numel [[buffer(4)]],             \
                           uint tid [[thread_position_in_grid]]);           \
  template [[host_name("dense_fma_tensor_" #DTYPE)]] kernel void            \
  dense_fma_tensor<DTYPE>(device DTYPE * out [[buffer(0)]],                 \
                          device const DTYPE * a [[buffer(1)]],             \
                          device const DTYPE * b [[buffer(2)]],             \
                          device const DTYPE * c [[buffer(3)]],             \
                          constant uint & numel [[buffer(4)]],              \
                          uint tid [[thread_position_in_grid]]);

#define REGISTER_INT_BINARY_EXT(DTYPE)                                      \
  template [[host_name("dense_int_binary_ext_" #DTYPE)]] kernel void        \
  dense_int_binary_ext<DTYPE>(device DTYPE * out [[buffer(0)]],             \
                              device const DTYPE * lhs [[buffer(1)]],       \
                              device const DTYPE * rhs [[buffer(2)]],       \
                              constant BinaryExtParams & p [[buffer(3)]],   \
                              uint tid [[thread_position_in_grid]]);

REGISTER_FLOAT_BINARY_EXT(float)
REGISTER_FLOAT_BINARY_EXT(half)
REGISTER_FLOAT_BINARY_EXT(bfloat)

REGISTER_INT_BINARY_EXT(uchar)
REGISTER_INT_BINARY_EXT(char)
REGISTER_INT_BINARY_EXT(short)
REGISTER_INT_BINARY_EXT(int)
REGISTER_INT_BINARY_EXT(long)

// ---------------------------------------------------------------------------
// Binary special math (gammainc/cc, zeta, xlog1py, orthogonal polynomials)
// and forward-mode dual-number binary AD kernels
// ---------------------------------------------------------------------------

constant constexpr float kBinPi = 3.14159265358979323846f;
constant constexpr float kBinLogPi = 1.14472988584940017414f;
constant constexpr float kBinHalfLogTwoPi = 0.91893853320467274178f;

constant constexpr float kBinGammaNumC[8] = {
    -1.71618513886549492534e+0f, 2.47656508055759199108e+1f,
    -3.79804256470945635098e+2f, 6.29331155312818442661e+2f,
    8.66966202790413211295e+2f,  -3.14512729688483675254e+4f,
    -3.61444134186911729807e+4f, 6.64561438202405440628e+4f};
constant constexpr float kBinGammaDenC[8] = {
    -3.08402300119738975254e+1f, 3.15350626979604161529e+2f,
    -1.01515636749021914166e+3f, -3.10777167157231109440e+3f,
    2.25381184209801510330e+4f,  4.75584627752788110768e+3f,
    -1.34659959864969306392e+5f, -1.15132259675553483497e+5f};
constant constexpr float kBinLgammaC[8] = {
    1.0f / 12.0f,        -1.0f / 360.0f,      1.0f / 1260.0f,
    -1.0f / 1680.0f,     1.0f / 1188.0f,      -691.0f / 360360.0f,
    1.0f / 156.0f,       -3617.0f / 122400.0f};

constant constexpr float kLanczosNum[13] = {
    0.00606184234624890653f, 0.50984166556566761881f,
    19.5199278824761748285f, 449.944556906316811945f,
    6955.99960251537614036f, 75999.2930401454264988f,
    601859.617168109878667f, 3481712.15498064590882f,
    14605578.0876850680841f, 43338889.3246761383477f,
    86363131.2881385914555f, 103794043.116344545191f,
    56906521.9134715638809f};
constant constexpr float kLanczosDen[13] = {
    1.0f,        66.0f,        1925.0f,      32670.0f,     357423.0f,
    2637558.0f,  13339535.0f,  45995730.0f,  105258076.0f, 150917976.0f,
    120543840.0f, 39916800.0f, 0.0f};

constant constexpr float kZetaBernoulliB[12] = {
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

constant constexpr float kIgammaD[25][25] = {
    {-3.3333333333333333e-1f, 8.3333333333333333e-2f, -1.4814814814814815e-2f, 1.1574074074074074e-3f, 3.527336860670194e-4f, -1.7875514403292181e-4f, 3.9192631785224378e-5f, -2.1854485106799922e-6f, -1.85406221071516e-6f, 8.296711340953086e-7f, -1.7665952736826079e-7f, 6.7078535434014986e-9f, 1.0261809784240308e-8f, -4.3820360184533532e-9f, 9.1476995822367902e-10f, -2.551419399494625e-11f, -5.8307721325504251e-11f, 2.4361948020667416e-11f, -5.0276692801141756e-12f, 1.1004392031956135e-13f, 3.3717632624009854e-13f, -1.3923887224181621e-13f, 2.8534893807047443e-14f, -5.1391118342425726e-16f, -1.9752288294349443e-15f},
    {-1.8518518518518519e-3f, -3.4722222222222222e-3f, 2.6455026455026455e-3f, -9.9022633744855967e-4f, 2.0576131687242798e-4f, -4.0187757201646091e-7f, -1.8098550334489978e-5f, 7.6491609160811101e-6f, -1.6120900894563446e-6f, 4.6471278028074343e-9f, 1.378633446915721e-7f, -5.752545603517705e-8f, 1.1951628599778147e-8f, -1.7543241719747648e-11f, -1.0091543710600413e-9f, 4.1627929918425826e-10f, -8.5639070264929806e-11f, 6.0672151016047586e-14f, 7.1624989648114854e-12f, -2.9331866437714371e-12f, 5.9966963656836887e-13f, -2.1671786527323314e-16f, -4.9783399723692616e-14f, 2.0291628823713425e-14f, -4.13125571381061e-15f},
    {4.1335978835978836e-3f, -2.6813271604938272e-3f, 7.7160493827160494e-4f, 2.0093878600823045e-6f, -1.0736653226365161e-4f, 5.2923448829120125e-5f, -1.2760635188618728e-5f, 3.4235787340961381e-8f, 1.3721957309062933e-6f, -6.298992138380055e-7f, 1.4280614206064242e-7f, -2.0477098421990866e-10f, -1.4092529910867521e-8f, 6.228974084922022e-9f, -1.3670488396617113e-9f, 9.4283561590146782e-13f, 1.2872252400089318e-10f, -5.5645956134363321e-11f, 1.1975935546366981e-11f, -4.1689782251838635e-15f, -1.0940640427884594e-12f, 4.6622399463901357e-13f, -9.905105763906906e-14f, 1.8931876768373515e-17f, 8.8592218725911273e-15f},
    {6.4943415637860082e-4f, 2.2947209362139918e-4f, -4.6918949439525571e-4f, 2.6772063206283885e-4f, -7.5618016718839764e-5f, -2.3965051138672967e-7f, 1.1082654115347302e-5f, -5.6749528269915966e-6f, 1.4230900732435884e-6f, -2.7861080291528142e-11f, -1.6958404091930277e-7f, 8.0994649053880824e-8f, -1.9111168485973654e-8f, 2.3928620439808118e-12f, 2.0620131815488798e-9f, -9.4604966618551322e-10f, 2.1541049775774908e-10f, -1.388823336813903e-14f, -2.1894761681963939e-11f, 9.7909989511716851e-12f, -2.1782191880180962e-12f, 6.2088195734079014e-17f, 2.126978363279737e-13f, -9.3446887915174333e-14f, 2.0453671226782849e-14f},
    {-8.618882909167117e-4f, 7.8403922172006663e-4f, -2.9907248030319018e-4f, -1.4638452578843418e-6f, 6.6414982154651222e-5f, -3.9683650471794347e-5f, 1.1375726970678419e-5f, 2.5074972262375328e-10f, -1.6954149536558306e-6f, 8.9075075322053097e-7f, -2.2929348340008049e-7f, 2.956794137544049e-11f, 2.8865829742708784e-8f, -1.4189739437803219e-8f, 3.4463580499464897e-9f, -2.3024517174528067e-13f, -3.9409233028046405e-10f, 1.8602338968504502e-10f, -4.356323005056618e-11f, 1.2786001016296231e-15f, 4.6792750266579195e-12f, -2.1492464706134829e-12f, 4.9088156148096522e-13f, -6.3385914848915603e-18f, -5.0453320690800944e-14f},
    {-3.3679855336635815e-4f, -6.9728137583658578e-5f, 2.7727532449593921e-4f, -1.9932570516188848e-4f, 6.7977804779372078e-5f, 1.419062920643967e-7f, -1.3594048189768693e-5f, 8.0184702563342015e-6f, -2.2914811765080952e-6f, -3.252473551298454e-10f, 3.4652846491085265e-7f, -1.8447187191171343e-7f, 4.8240967037894181e-8f, -1.7989466721743515e-14f, -6.3061945000135234e-9f, 3.1624176287745679e-9f, -7.8409242536974293e-10f, 5.1926791652540407e-15f, 9.3589442423067836e-11f, -4.5134262161632782e-11f, 1.0799129993116827e-11f, -3.661886712685252e-17f, -1.210902069055155e-12f, 5.6807435849905643e-13f, -1.3249659916340829e-13f},
    {5.3130793646399222e-4f, -5.9216643735369388e-4f, 2.7087820967180448e-4f, 7.9023532326603279e-7f, -8.1539693675619688e-5f, 5.6116827531062497e-5f, -1.8329116582843376e-5f, -3.0796134506033048e-9f, 3.4651553688036091e-6f, -2.0291327396058604e-6f, 5.7887928631490037e-7f, 2.338630673826657e-13f, -8.8286007463304835e-8f, 4.7435958880408128e-8f, -1.2545415020710382e-8f, 8.6496488580102925e-14f, 1.6846058979264063e-9f, -8.5754928235775947e-10f, 2.1598224929232125e-10f, -7.6132305204761539e-16f, -2.6639822008536144e-11f, 1.3065700536611057e-11f, -3.1799163902367977e-12f, 4.7109761213674315e-18f, 3.6902800842763467e-13f},
    {3.4436760689237767e-4f, 5.1717909082605922e-5f, -3.3493161081142236e-4f, 2.812695154763237e-4f, -1.0976582244684731e-4f, -1.2741009095484485e-7f, 2.7744451511563644e-5f, -1.8263488805711333e-5f, 5.7876949497350524e-6f, 4.9387589339362704e-10f, -1.0595367014026043e-6f, 6.1667143761104075e-7f, -1.7562973359060462e-7f, -1.2974473287015439e-12f, 2.695423606288966e-8f, -1.4578352908731271e-8f, 3.887645959386175e-9f, -3.8810022510194121e-17f, -5.3279941738772867e-10f, 2.7437977643314845e-10f, -6.9957960920705679e-11f, 2.5899863874868481e-17f, 8.8566890996696381e-12f, -4.403168815871311e-12f, 1.0865561947091654e-12f},
    {-6.5262391859530942e-4f, 8.3949872067208728e-4f, -4.3829709854172101e-4f, -6.969091458420552e-7f, 1.6644846642067548e-4f, -1.2783517679769219e-4f, 4.6299532636913043e-5f, 4.5579098679227077e-9f, -1.0595271125805195e-5f, 6.7833429048651666e-6f, -2.1075476666258804e-6f, -1.7213731432817145e-11f, 3.7735877416110979e-7f, -2.1867506700122867e-7f, 6.2202288040189269e-8f, 6.5977038267330006e-16f, -9.5903864974256858e-9f, 5.2132144922808078e-9f, -1.3991589583935709e-9f, 5.382058999060575e-16f, 1.9484714275467745e-10f, -1.0127287556389682e-10f, 2.6077347197254926e-11f, -5.0904186999932993e-18f, -3.3721464474854592e-12f},
    {-5.9676129019274625e-4f, -7.2048954160200106e-5f, 6.7823088376673284e-4f, -6.4014752602627585e-4f, 2.7750107634328704e-4f, 1.8197008380465151e-7f, -8.4795071170685032e-5f, 6.105192082501531e-5f, -2.1073920183404862e-5f, -8.8585890141255994e-10f, 4.5284535953805377e-6f, -2.8427815022504408e-6f, 8.7082341778646412e-7f, 3.6886101871706965e-12f, -1.5344695190702061e-7f, 8.862466778790695e-8f, -2.5184812301826817e-8f, -1.0225912098215092e-14f, 3.8969470758154777e-9f, -2.1267304792235635e-9f, 5.7370135528051385e-10f, -1.887749850169741e-19f, -8.0931538694657866e-11f, 4.2382723283449199e-11f, -1.1002224534207726e-11f},
    {1.3324454494800656e-3f, -1.9144384985654775e-3f, 1.1089369134596637e-3f, 9.932404122642299e-7f, -5.0874501293093199e-4f, 4.2735056665392884e-4f, -1.6858853767910799e-4f, -8.1301893922784998e-9f, 4.5284402370562147e-5f, -3.127053674781734e-5f, 1.044986828530338e-5f, 4.8435226265680926e-11f, -2.1482565873456258e-6f, 1.329369701097492e-6f, -4.0295693092101029e-7f, -1.7567877666323291e-13f, 7.0145043163668257e-8f, -4.040787734999483e-8f, 1.1474026743371963e-8f, 3.9642746853563325e-18f, -1.7804938269892714e-9f, 9.7480262548731646e-10f, -2.6405338676507616e-10f, 5.794875163403742e-18f, 3.7647749553543836e-11f},
    {1.579727660730835e-3f, 1.6251626278391582e-4f, -2.0633421035543276e-3f, 2.1389686185689098e-3f, -1.0108559391263003e-3f, -3.9912705529919201e-7f, 3.6235025084764691e-4f, -2.8143901463712154e-4f, 1.0449513336495887e-4f, 2.1211418491830297e-9f, -2.5779417251947842e-5f, 1.7281818956040463e-5f, -5.6413773872904282e-6f, -1.1024320105776174e-11f, 1.1223224418895175e-6f, -6.8693396379526735e-7f, 2.0653236975414887e-7f, 4.6714772409838506e-14f, -3.5609886164949055e-8f, 2.0470855345905963e-8f, -5.8091738633283358e-9f, -1.332821287582869e-16f, 9.0354604391335133e-10f, -4.9598782517330834e-10f, 1.3481607129399749e-10f},
    {-4.0725121195140166e-3f, 6.4033628338080698e-3f, -4.0410161081676618e-3f, -2.183732802866233e-6f, 2.1740441801254639e-3f, -1.9700440518418892e-3f, 8.3595469747962458e-4f, 1.9445447567109655e-8f, -2.5779387120421696e-4f, 1.9009987368139304e-4f, -6.7696499937438965e-5f, -1.4440629666426572e-10f, 1.5712512518742269e-5f, -1.0304008744776893e-5f, 3.304517767401387e-6f, 7.9829760242325709e-13f, -6.4097794149313004e-7f, 3.8894624761300056e-7f, -1.1618347644948869e-7f, -2.816808630596451e-15f, 1.9878012911297093e-8f, -1.1407719956357511e-8f, 3.2355857064185555e-9f, 4.1759468293455945e-20f, -5.0423112718105824e-10f},
    {-5.9475779383993003e-3f, -5.4016476789260452e-4f, 8.7910413550767898e-3f, -9.8576315587856125e-3f, 5.0134695031021538e-3f, 1.2807521786221875e-6f, -2.0626019342754683e-3f, 1.7109128573523058e-3f, -6.7695312714133799e-4f, -6.9011545676562133e-9f, 1.8855128143995902e-4f, -1.3395215663491969e-4f, 4.6263183033528039e-5f, 4.0034230613321351e-11f, -1.0255652921494033e-5f, 6.612086372797651e-6f, -2.0913022027253008e-6f, -2.0951775649603837e-13f, 3.9756029041993247e-7f, -2.3956211978815887e-7f, 7.1182883382145864e-8f, 8.925574873053455e-16f, -1.2101547235064676e-8f, 6.9350618248334386e-9f, -1.9661464453856102e-9f},
    {1.7402027787522711e-2f, -2.9527880945699121e-2f, 2.0045875571402799e-2f, 7.0289515966903407e-6f, -1.2375421071343148e-2f, 1.1976293444235254e-2f, -5.4156038466518525e-3f, -6.3290893396418616e-8f, 1.8855118129005065e-3f, -1.473473274825001e-3f, 5.5515810097708387e-4f, 5.2406834412550662e-10f, -1.4357913535784836e-4f, 9.9181293224943297e-5f, -3.3460834749478311e-5f, -3.5755837291098993e-12f, 7.1560851960630076e-6f, -4.5516802628155526e-6f, 1.4236576649271475e-6f, 1.8803149082089664e-14f, -2.6623403898929211e-7f, 1.5950642189595716e-7f, -4.7187514673841102e-8f, -6.5107872958755177e-17f, 7.9795091026746235e-9f},
    {3.0249124160905891e-2f, 2.4817436002649977e-3f, -4.9939134373457022e-2f, 5.9915643009307869e-2f, -3.2483207601623391e-2f, -5.7212968652103441e-6f, 1.5085251778569354e-2f, -1.3261324005088445e-2f, 5.5515262632426148e-3f, 3.0263182257030016e-8f, -1.7229548406756723e-3f, 1.2893570099929637e-3f, -4.6845138348319876e-4f, -1.830259937893045e-10f, 1.1449739014822654e-4f, -7.7378565221244477e-5f, 2.5625836246985201e-5f, 1.0766165333192814e-12f, -5.3246809282422621e-6f, 3.349634863064464e-6f, -1.0381253128684018e-6f, -5.608909920621128e-15f, 1.9150821930676591e-7f, -1.1418365800203486e-7f, 3.3654425209171788e-8f},
    {-9.9051020880159045e-2f, 1.7954011706123486e-1f, -1.2989606383463778e-1f, -3.1478872752284357e-5f, 9.0510635276848131e-2f, -9.2828824411184397e-2f, 4.4412112839877808e-2f, 2.7779236316835888e-7f, -1.7229543805449697e-2f, 1.4182925050891573e-2f, -5.6214161633747336e-3f, -2.39598509186381e-9f, 1.6029634366079908e-3f, -1.1606784674435773e-3f, 4.1001337768153873e-4f, 1.8365800754090661e-11f, -9.5844256563655903e-5f, 6.3643062337764708e-5f, -2.076250624489065e-5f, -1.1806020912804483e-13f, 4.2131808239120649e-6f, -2.6262241337012467e-6f, 8.0770620494930662e-7f, 6.0125912123632725e-16f, -1.4729737374018841e-7f},
    {-1.9994542198219728e-1f, -1.5056113040026424e-2f, 3.6470239469348489e-1f, -4.6435192311733545e-1f, 2.6640934719197893e-1f, 3.4038266027147191e-5f, -1.3784338709329624e-1f, 1.276467178337056e-1f, -5.6213828755200985e-2f, -1.753150885483011e-7f, 1.9235592956768113e-2f, -1.5088821281095315e-2f, 5.7401854451350123e-3f, 1.0622382710310225e-9f, -1.5335082692563998e-3f, 1.0819320643228214e-3f, -3.7372510193945659e-4f, -6.6170909729031985e-12f, 8.4263617380909628e-5f, -5.5150706827483479e-5f, 1.7769536448348069e-5f, 3.8827923210205533e-14f, -3.53513697488768e-6f, 2.1865832130045269e-6f, -6.6812849447625594e-7f},
    {7.2438608504029431e-1f, -1.3918010932653375f, 1.0654143352413968f, 1.876173868950258e-4f, -8.2705501176152696e-1f, 8.9352433347828414e-1f, -4.4971003995291339e-1f, -1.6107401567546652e-6f, 1.9235590165271091e-1f, -1.6597702160042609e-1f, 6.8882222681814333e-2f, 1.3910091724608687e-8f, -2.146911561508663e-2f, 1.6228980898865892e-2f, -5.9796016172584256e-3f, -1.1287469112826745e-10f, 1.5167451119784857e-3f, -1.0478634293553899e-3f, 3.5539072889126421e-4f, 8.1704322111801517e-13f, -7.7773013442452395e-5f, 5.0291413897007722e-5f, -1.6035083867000518e-5f, 1.2469354315487605e-14f, 3.1369106244517615e-6f},
    {1.6668949727276811f, 1.165462765994632e-1f, -3.3288393225018906f, 4.4692325482864037f, -2.6977693045875807f, -2.600667859891061e-4f, 1.5389017615694539f, -1.4937962361134612f, 6.8881964633233148e-1f, 1.3077482004552385e-6f, -2.5762963325596288e-1f, 2.1097676102125449e-1f, -8.3714408359219882e-2f, -7.7920428881354753e-9f, 2.4267923064833599e-2f, -1.7813678334552311e-2f, 6.3970330388900056e-3f, 4.9430807090480523e-11f, -1.5554602758465635e-3f, 1.0561196919903214e-3f, -3.5277184460472902e-4f, 9.3002334645022459e-14f, 7.5285855026557172e-5f, -4.8186515569156351e-5f, 1.5227271505597605e-5f},
    {-6.6188298861372935f, 1.3397985455142589e+1f, -1.0789350606845146e+1f, -1.4352254537875018e-3f, 9.2333694596189809f, -1.0456552819547769e+1f, 5.5105526029033471f, 1.2024439690716742e-5f, -2.5762961164755816f, 2.3207442745387179f, -1.0045728797216284f, -1.0207833290021914e-7f, 3.3975092171169466e-1f, -2.6720517450757468e-1f, 1.0235252851562706e-1f, 8.4329730484871625e-10f, -2.7998284958442595e-2f, 2.0066274144976813e-2f, -7.0554368915086242e-3f, 1.9402238183698188e-12f, 1.6562888105449611e-3f, -1.1082898580743683e-3f, 3.654545161310169e-4f, -5.1290032026971794e-11f, -7.6340103696869031e-5f},
    {-1.7112706061976095e+1f, -1.1208044642899116f, 3.7131966511885444e+1f, -5.2298271025348962e+1f, 3.3058589696624618e+1f, 2.4791298976200222e-3f, -2.061089403411526e+1f, 2.088672775145582e+1f, -1.0045703956517752e+1f, -1.2238783449063012e-5f, 4.0770134274221141f, -3.473667358470195f, 1.4329352617312006f, 7.1359914411879712e-8f, -4.4797257159115612e-1f, 3.4112666080644461e-1f, -1.2699786326594923e-1f, -2.8953677269081528e-10f, 3.3125776278259863e-2f, -2.3274087021036101e-2f, 8.0399993503648882e-3f, -1.177805216235265e-9f, -1.8321624891071668e-3f, 1.2108282933588665e-3f, -3.9479941246822517e-4f},
    {7.389033153567425e+1f, -1.5680141270402273e+2f, 1.322177542759164e+2f, 1.3692876877324546e-2f, -1.2366496885920151e+2f, 1.4620689391062729e+2f, -8.0365587724865346e+1f, -1.1259851148881298e-4f, 4.0770132196179938e+1f, -3.8210340013273034e+1f, 1.719522294277362e+1f, 9.3519707955168356e-7f, -6.2716159907747034f, 5.1168999071852637f, -2.0319658112299095f, -4.9507215582761543e-9f, 5.9626397294332597e-1f, -4.4220765337238094e-1f, 1.6079998700166273e-1f, -2.4733786203223402e-8f, -4.0307574759979762e-2f, 2.7849050747097869e-2f, -9.4751858992054221e-3f, 6.419922235909132e-6f, 2.1250180774699461e-3f},
    {2.1216837098382522e+2f, 1.3107863022633868e+1f, -4.9698285932871748e+2f, 7.3121595266969204e+2f, -4.8213821720890847e+2f, -2.8817248692894889e-2f, 3.2616720302947102e+2f, -3.4389340280087117e+2f, 1.7195193870816232e+2f, 1.4038077378096158e-4f, -7.52594195897599e+1f, 6.651969984520934e+1f, -2.8447519748152462e+1f, -7.613702615875391e-7f, 9.5402237105304373f, -7.5175301113311376f, 2.8943997568871961f, -4.6612194999538201e-7f, -8.0615149598794088e-1f, 5.8483006570631029e-1f, -2.0845408972964956e-1f, 1.4765818959305817e-4f, 5.1000433863753019e-2f, -3.3066252141883665e-2f, 1.5109265210467774e-2f},
    {-9.8959643098322368e+2f, 2.1925555360905233e+3f, -1.9283586782723356e+3f, -1.5925738122215253e-1f, 1.9569985945919857e+3f, -2.4072514765081556e+3f, 1.3756149959336496e+3f, 1.2920735237496668e-3f, -7.525941715948055e+2f, 7.3171668742208716e+2f, -3.4137023466220065e+2f, -9.9857390260608043e-6f, 1.3356313181291573e+2f, -1.1276295161252794e+2f, 4.6310396098204458e+1f, -7.9237387133614756e-6f, -1.4510726927018646e+1f, 1.1111771248100563e+1f, -4.1690817945270892f, 3.1008219800117808e-3f, 1.1220095449981468f, -7.6052379926149916e-1f, 3.6262236505085254e-1f, 2.216867741940747e-1f, 4.8683443692930507e-1f},
};

inline float bin_expm1_f(float a) {
  if (::metal::abs(a) < 1.0e-4f) {
    return ::metal::fma(0.5f * a, a, a);
  }
  return ::metal::precise::exp(a) - 1.0f;
}

inline float bin_erf_f(float a) {
  if (bin_isinf_f(a)) {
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
    r = 1.0f - ::metal::precise::exp(r);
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

inline float bin_erfc_f(float xf) {
  if (bin_isnan_f(xf)) {
    return xf;
  }
  const float a = ::metal::abs(xf);
  if (a <= 0.927734375f) {
    return 1.0f - bin_erf_f(xf);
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

inline float bin_lgamma_f(float x);

inline float bin_gamma_pos_f(float x) {
  if (x < 0.001f) {
    return 1.0f / (x * (1.0f + 0.5772156649f * x));
  }
  if (x >= 12.0f) {
    return ::metal::precise::exp(bin_lgamma_f(x));
  }
  float y = 1.0f + ::metal::fract(x);
  const float z = y - 1.0f;
  float num = 0.0f;
  float den = 1.0f;
  for (int i = 0; i < 8; ++i) {
    num = (num + kBinGammaNumC[i]) * z;
    den = den * z + kBinGammaDenC[i];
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

inline float bin_lgamma_f(float x) {
  if (bin_isnan_f(x)) {
    return x;
  }
  if (bin_isinf_f(x)) {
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
    rc = ::metal::precise::log(::metal::abs(bin_gamma_pos_f(abs_x)));
  } else {
    const float z = 1.0f / (abs_x * abs_x);
    float sum = kBinLgammaC[7];
    for (int i = 6; i >= 0; --i) {
      sum = ::metal::fma(sum, z, kBinLgammaC[i]);
    }
    rc = (abs_x - 0.5f) * ::metal::precise::log(abs_x) - abs_x +
         kBinHalfLogTwoPi + (sum / abs_x);
  }
  if (x >= 0.0f) {
    return rc;
  }
  const float log_arg = abs_x * ::metal::abs(::metal::sinpi(abs_x));
  return kBinLogPi - rc - ::metal::precise::log(log_arg);
}

inline float bin_lanczos_sum_expg_scaled_f(float x) {
  const float absx = ::metal::abs(x);
  int dir;
  int p_idx;
  float y;
  if (absx > 1.0f) {
    dir = -1;
    p_idx = 12;
    y = 1.0f / x;
  } else {
    dir = 1;
    p_idx = 0;
    y = x;
  }
  float num_ans = kLanczosNum[p_idx];
  for (int i = 1; i <= 12; ++i) {
    p_idx += dir;
    num_ans = ::metal::fma(num_ans, y, kLanczosNum[p_idx]);
  }
  p_idx = (absx > 1.0f) ? 12 : 0;
  float den_ans = kLanczosDen[p_idx];
  for (int i = 1; i <= 12; ++i) {
    p_idx += dir;
    den_ans = ::metal::fma(den_ans, y, kLanczosDen[p_idx]);
  }
  return num_ans / den_ans;
}

inline float bin_igam_fac_f(float a, float x) {
  const float kMaxLog = 88.72283905206835f;
  const float kExp1 = 2.718281828459045f;
  const float kLanczosG = 6.02468004077672958374f;
  if (::metal::abs(a - x) > 0.4f * ::metal::abs(a)) {
    const float ax = a * ::metal::precise::log(x) - x - bin_lgamma_f(a);
    if (ax < -kMaxLog) {
      return 0.0f;
    }
    return ::metal::precise::exp(ax);
  }
  const float fac = a + kLanczosG - 0.5f;
  float res =
      ::metal::precise::sqrt(fac / kExp1) / bin_lanczos_sum_expg_scaled_f(a);
  if (a < 200.0f && x < 200.0f) {
    res *= ::metal::precise::exp(a - x) * ::metal::precise::pow(x / fac, a);
  } else {
    const float num = x - a - kLanczosG + 0.5f;
    const float numfac = num / fac;
    res *= ::metal::precise::exp(
        a * (p10::metal::log1p(numfac) - numfac) +
        x * (0.5f - kLanczosG) / fac);
  }
  return res;
}

inline float bin_igam_series_f(float a, float x) {
  const float kMachEp = 5.9604644775390625e-8f;
  const float ax = bin_igam_fac_f(a, x);
  if (ax == 0.0f) {
    return 0.0f;
  }
  float r = a;
  float c = 1.0f;
  float ans = 1.0f;
  for (int i = 0; i < 2000; ++i) {
    r += 1.0f;
    c *= x / r;
    ans += c;
    if (c <= kMachEp * ans) {
      break;
    }
  }
  return (ans * ax) / a;
}

inline float bin_igamc_series_f(float a, float x) {
  const float kMachEp = 5.9604644775390625e-8f;
  float fac = 1.0f;
  float sum = 0.0f;
  for (int n = 1; n < 2000; ++n) {
    fac *= -x / static_cast<float>(n);
    const float term = fac / (a + static_cast<float>(n));
    sum += term;
    if (::metal::abs(term) <= kMachEp * ::metal::abs(sum)) {
      break;
    }
  }
  const float logx = ::metal::precise::log(x);
  const float term = -bin_expm1_f(a * logx - bin_lgamma_f(1.0f + a));
  return term - ::metal::precise::exp(a * logx - bin_lgamma_f(a)) * sum;
}

inline float bin_igam_asymp_f(float a, float x, bool lower) {
  const float kMachEp = 5.9604644775390625e-8f;
  const float lambda = x / a;
  const float sigma = (x - a) / a;
  const float sgn = lower ? -1.0f : 1.0f;
  float eta = 0.0f;
  if (lambda > 1.0f) {
    eta = ::metal::precise::sqrt(-2.0f * (p10::metal::log1p(sigma) - sigma));
  } else if (lambda < 1.0f) {
    eta = -::metal::precise::sqrt(-2.0f * (p10::metal::log1p(sigma) - sigma));
  }
  float res = 0.5f * bin_erfc_f(sgn * eta * ::metal::precise::sqrt(0.5f * a));
  float etapow[25];
  etapow[0] = 1.0f;
  int maxpow = 0;
  float sum = 0.0f;
  float afac = 1.0f;
  float absoldterm = INFINITY;
  for (int k = 0; k < 25; ++k) {
    float ck = kIgammaD[k][0];
    for (int n = 1; n < 25; ++n) {
      if (n > maxpow) {
        etapow[n] = eta * etapow[n - 1];
        maxpow = n;
      }
      const float ckterm = kIgammaD[k][n] * etapow[n];
      ck += ckterm;
      if (::metal::abs(ckterm) < kMachEp * ::metal::abs(ck)) {
        break;
      }
    }
    const float term = ck * afac;
    const float absterm = ::metal::abs(term);
    if (absterm > absoldterm) {
      break;
    }
    sum += term;
    if (absterm < kMachEp * ::metal::abs(sum)) {
      break;
    }
    absoldterm = absterm;
    afac /= a;
  }
  res += sgn * ::metal::precise::exp(-0.5f * a * eta * eta) * sum /
         ::metal::precise::sqrt(2.0f * kBinPi * a);
  return res;
}

inline float bin_igamc_cf_f(float a, float x) {
  const float kMachEp = 5.9604644775390625e-8f;
  const float kBig = 16777216.0f;
  const float kBigInv = 5.9604644775390625e-8f;
  const float ax = bin_igam_fac_f(a, x);
  if (ax == 0.0f) {
    return 0.0f;
  }
  float y = 1.0f - a;
  float z = x + y + 1.0f;
  float c = 0.0f;
  float pkm2 = 1.0f;
  float qkm2 = x;
  float pkm1 = x + 1.0f;
  float qkm1 = z * x;
  float ans = pkm1 / qkm1;
  for (int i = 0; i < 2000; ++i) {
    c += 1.0f;
    y += 1.0f;
    z += 2.0f;
    const float yc = y * c;
    const float pk = pkm1 * z - pkm2 * yc;
    const float qk = qkm1 * z - qkm2 * yc;
    float t = 1.0f;
    if (qk != 0.0f) {
      const float r = pk / qk;
      t = ::metal::abs((ans - r) / r);
      ans = r;
    }
    pkm2 = pkm1;
    pkm1 = pk;
    qkm2 = qkm1;
    qkm1 = qk;
    if (::metal::abs(pk) > kBig) {
      pkm2 *= kBigInv;
      pkm1 *= kBigInv;
      qkm2 *= kBigInv;
      qkm1 *= kBigInv;
    }
    if (t <= kMachEp) {
      break;
    }
  }
  return ans * ax;
}

inline float bin_igammac_f(float a, float x) {
  if (bin_isnan_f(a) || bin_isnan_f(x) || x < 0.0f || a < 0.0f) {
    return NAN;
  }
  if (a == 0.0f) {
    return (x > 0.0f) ? 0.0f : NAN;
  }
  if (x == 0.0f) {
    return 1.0f;
  }
  if (bin_isinf_f(a)) {
    return bin_isinf_f(x) ? NAN : 1.0f;
  }
  if (bin_isinf_f(x)) {
    return 0.0f;
  }
  const float absxma_a = ::metal::abs(x - a) / a;
  if ((a > 20.0f && a < 200.0f && absxma_a < 0.3f) ||
      (a > 200.0f && absxma_a < 4.5f / ::metal::precise::sqrt(a))) {
    return bin_igam_asymp_f(a, x, false);
  }
  if (x > 1.1f) {
    return (x < a) ? (1.0f - bin_igam_series_f(a, x)) : bin_igamc_cf_f(a, x);
  }
  if (x <= 0.5f) {
    return (-0.4f / ::metal::precise::log(x) < a)
               ? (1.0f - bin_igam_series_f(a, x))
               : bin_igamc_series_f(a, x);
  }
  return (x * 1.1f < a) ? (1.0f - bin_igam_series_f(a, x))
                        : bin_igamc_series_f(a, x);
}

inline float bin_igamma_f(float a, float x) {
  if (bin_isnan_f(a) || bin_isnan_f(x) || x < 0.0f || a < 0.0f) {
    return NAN;
  }
  if (a == 0.0f) {
    return (x > 0.0f) ? 1.0f : NAN;
  }
  if (x == 0.0f) {
    return 0.0f;
  }
  if (bin_isinf_f(a)) {
    return bin_isinf_f(x) ? NAN : 0.0f;
  }
  if (bin_isinf_f(x)) {
    return 1.0f;
  }
  const float absxma_a = ::metal::abs(x - a) / a;
  if ((a > 20.0f && a < 200.0f && absxma_a < 0.3f) ||
      (a > 200.0f && absxma_a < 4.5f / ::metal::precise::sqrt(a))) {
    return bin_igam_asymp_f(a, x, true);
  }
  if (x > 1.0f && x > a) {
    return 1.0f - bin_igammac_f(a, x);
  }
  return bin_igam_series_f(a, x);
}

inline float bin_pow_signed_f(float base, float exponent) {
  if (base < 0.0f) {
    const long ie = static_cast<long>(::metal::rint(exponent));
    const float mag = ::metal::precise::pow(-base, exponent);
    return ((ie & 1L) != 0L) ? -mag : mag;
  }
  return ::metal::precise::pow(base, exponent);
}

inline float bin_zeta_f(float x, float q) {
  if (bin_isnan_f(x) || bin_isnan_f(q)) {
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
  if (bin_isposinf_f(q)) {
    return 0.0f;
  }
  if (bin_isposinf_f(x)) {
    return (q < 1.0f) ? INFINITY : ((q == 1.0f) ? 1.0f : 0.0f);
  }
  float s = bin_pow_signed_f(q, -x);
  float a = q;
  int i = 0;
  float b = 0.0f;
  while ((i < 9) || (a <= 9.0f)) {
    i += 1;
    a += 1.0f;
    b = bin_pow_signed_f(a, -x);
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
    const float t = a * b / kZetaBernoulliB[j];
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

inline float bin_xlog1py_f(float x, float y) {
  if (bin_isnan_f(y)) {
    return y;
  }
  if (x == 0.0f) {
    return 0.0f;
  }
  return x * p10::metal::log1p(y);
}

inline float bin_chebyshev_t_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (::metal::abs(x) == 1.0f) {
    return (x > 0.0f || (n & 1L) == 0L) ? 1.0f : -1.0f;
  }
  if (n > 6L && ::metal::abs(x) < 1.0f) {
    return ::metal::precise::cos(static_cast<float>(n) *
                                 ::metal::precise::acos(x));
  }
  if (n == 0L) {
    return 1.0f;
  }
  if (n == 1L) {
    return x;
  }
  float p = 1.0f;
  float q = x;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = (x + x) * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_chebyshev_u_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (::metal::abs(x) == 1.0f) {
    const float v = static_cast<float>(n + 1L);
    return (x > 0.0f || (n & 1L) == 0L) ? v : -v;
  }
  if (n > 8L && ::metal::abs(x) < 1.0f) {
    const float ac = ::metal::precise::acos(x);
    const float s = ::metal::precise::sin(ac);
    if (s != 0.0f) {
      return ::metal::precise::sin(static_cast<float>(n + 1L) * ac) / s;
    }
    return static_cast<float>(n + 1L) *
           ::metal::precise::cos(static_cast<float>(n + 1L) * ac) / x;
  }
  if (n == 0L) {
    return 1.0f;
  }
  float q = 2.0f * x;
  if (n == 1L) {
    return q;
  }
  float p = 1.0f;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = 2.0f * x * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_chebyshev_v_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (::metal::abs(x) == 1.0f) {
    if (x > 0.0f) {
      return 1.0f;
    }
    const float v = static_cast<float>(n + n + 1L);
    return ((n & 1L) == 0L) ? v : -v;
  }
  if (n > 8L && ::metal::abs(x) < 1.0f) {
    const float ac = ::metal::precise::acos(x);
    if (::metal::precise::sin(0.5f * ac) != 1.0f) {
      return ::metal::precise::cos((static_cast<float>(n) + 0.5f) * ac) /
             ::metal::precise::cos(0.5f * ac);
    }
    const float v = static_cast<float>(n + n + 1L);
    return ((n & 1L) == 0L) ? v : -v;
  }
  if (n == 0L) {
    return 1.0f;
  }
  float q = 2.0f * x - 1.0f;
  if (n == 1L) {
    return q;
  }
  float p = 1.0f;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = 2.0f * x * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_chebyshev_w_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (::metal::abs(x) == 1.0f) {
    if (x > 0.0f) {
      return static_cast<float>(n + n + 1L);
    }
    return ((n & 1L) == 0L) ? 1.0f : -1.0f;
  }
  if (n > 8L && ::metal::abs(x) < 1.0f) {
    const float ac = ::metal::precise::acos(x);
    if (::metal::precise::cos(0.5f * ac) != 1.0f) {
      return ::metal::precise::sin((static_cast<float>(n) + 0.5f) * ac) /
             ::metal::precise::sin(0.5f * ac);
    }
    if (x > 0.0f) {
      return static_cast<float>(n + n + 1L);
    }
    return ((n & 1L) == 0L) ? 1.0f : -1.0f;
  }
  if (n == 0L) {
    return 1.0f;
  }
  float q = 2.0f * x + 1.0f;
  if (n == 1L) {
    return q;
  }
  float p = 1.0f;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = 2.0f * x * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_shifted_chebyshev_t_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (x == 1.0f) {
    return 1.0f;
  }
  if (x == 0.0f) {
    return ((n & 1L) == 0L) ? 1.0f : -1.0f;
  }
  const float xpxm1 = x + x - 1.0f;
  if (n > 6L && ::metal::abs(xpxm1) < 1.0f) {
    return ::metal::precise::cos(static_cast<float>(n) *
                                 ::metal::precise::acos(xpxm1));
  }
  if (n == 0L) {
    return 1.0f;
  }
  if (n == 1L) {
    return xpxm1;
  }
  float p = 1.0f;
  float q = xpxm1;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = (xpxm1 + xpxm1) * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_shifted_chebyshev_u_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (x == 1.0f) {
    return static_cast<float>(n + 1L);
  }
  if (x == 0.0f) {
    const float v = static_cast<float>(n + 1L);
    return ((n & 1L) == 0L) ? v : -v;
  }
  const float xpxm1 = x + x - 1.0f;
  if (n > 6L && ::metal::abs(xpxm1) < 1.0f) {
    const float ac = ::metal::precise::acos(xpxm1);
    const float s = ::metal::precise::sin(ac);
    if (s != 0.0f) {
      return ::metal::precise::sin(static_cast<float>(n + 1L) * ac) / s;
    }
    return static_cast<float>(n + 1L) *
           ::metal::precise::cos(static_cast<float>(n + 1L) * ac) / xpxm1;
  }
  if (n == 0L) {
    return 1.0f;
  }
  float q = xpxm1 + xpxm1;
  if (n == 1L) {
    return q;
  }
  float p = 1.0f;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = (xpxm1 + xpxm1) * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_shifted_chebyshev_v_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (x == 1.0f) {
    return 1.0f;
  }
  if (x == 0.0f) {
    const float v = static_cast<float>(n + n + 1L);
    return ((n & 1L) == 0L) ? v : -v;
  }
  const float xpxm1 = x + x - 1.0f;
  if (n > 6L && ::metal::abs(xpxm1) < 1.0f) {
    const float ac = ::metal::precise::acos(xpxm1);
    if (::metal::precise::sin(0.5f * ac) != 1.0f) {
      return ::metal::precise::cos((static_cast<float>(n) + 0.5f) * ac) /
             ::metal::precise::cos(0.5f * ac);
    }
    const float v = static_cast<float>(n + n + 1L);
    return ((n & 1L) == 0L) ? v : -v;
  }
  if (n == 0L) {
    return 1.0f;
  }
  float q = xpxm1 + xpxm1 - 1.0f;
  if (n == 1L) {
    return q;
  }
  float p = 1.0f;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = (xpxm1 + xpxm1) * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_shifted_chebyshev_w_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (x == 1.0f) {
    return static_cast<float>(n + n + 1L);
  }
  if (x == 0.0f) {
    return ((n & 1L) == 0L) ? 1.0f : -1.0f;
  }
  const float xpxm1 = x + x - 1.0f;
  if (n > 4L && ::metal::abs(xpxm1) < 1.0f) {
    const float ac = ::metal::precise::acos(xpxm1);
    if (::metal::precise::cos(0.5f * ac) != 1.0f) {
      return ::metal::precise::sin((static_cast<float>(n) + 0.5f) * ac) /
             ::metal::precise::sin(0.5f * ac);
    }
    return ((n & 1L) == 0L) ? 1.0f : -1.0f;
  }
  if (n == 0L) {
    return 1.0f;
  }
  float q = xpxm1 + xpxm1 + 1.0f;
  if (n == 1L) {
    return q;
  }
  float p = 1.0f;
  float r = q;
  for (long k = 2L; k <= n && !bin_isnan_f(q); ++k) {
    r = (xpxm1 + xpxm1) * q - p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_hermite_h_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (n == 0L) {
    return 1.0f;
  }
  if (n == 1L) {
    return x + x;
  }
  if (n > 128L) {
    return NAN;
  }
  float p = 1.0f;
  float q = x + x;
  float r = q;
  for (long k = 2L; k < n + n; k += 2L) {
    r = (x + x) * q - static_cast<float>(k) * p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_hermite_he_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (n == 0L) {
    return 1.0f;
  }
  if (n == 1L) {
    return x;
  }
  if (n > 128L) {
    return NAN;
  }
  float p = 1.0f;
  float q = x;
  float r = q;
  for (long k = 1L; k < n; ++k) {
    r = x * q - static_cast<float>(k) * p;
    p = q;
    q = r;
  }
  return r;
}

inline float bin_laguerre_l_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (::metal::abs(x) == 0.0f || n == 0L) {
    return 1.0f;
  }
  if (n == 1L) {
    return 1.0f - x;
  }
  float p = 1.0f;
  float q = 1.0f - x;
  float r = q;
  for (long k = 1L; k < n && !bin_isnan_f(q); ++k) {
    const float kf = static_cast<float>(k);
    r = ((kf + kf + (1.0f - x)) * q - kf * p) / (kf + 1.0f);
    p = q;
    q = r;
  }
  return r;
}

inline float bin_legendre_p_f(float x, float nf) {
  if (bin_isnan_f(x) || bin_isnan_f(nf)) {
    return NAN;
  }
  if (bin_isinf_f(nf)) {
    return (nf < 0.0f) ? 0.0f : NAN;
  }
  const long n = static_cast<long>(nf);
  if (n < 0L) {
    return 0.0f;
  }
  if (::metal::abs(x) == 1.0f) {
    return (x > 0.0f || (n & 1L) == 0L) ? 1.0f : -1.0f;
  }
  if (n == 0L) {
    return 1.0f;
  }
  if (n == 1L) {
    return x;
  }
  float p = 1.0f;
  float q = x;
  float r = q;
  for (long k = 1L; k < n && !bin_isnan_f(q); ++k) {
    const float kf = static_cast<float>(k);
    r = ((kf + kf + 1.0f) * x * q - kf * p) / (kf + 1.0f);
    p = q;
    q = r;
  }
  return r;
}

struct SpecialBinaryParams {
  uint numel;
  uint op_id;
};

// op_id: 0=gammainc/igamma, 1=gammaincc/igammac, 2=zeta, 3=xlog1py,
// 4=chebyshev_t, 5=chebyshev_u, 6=chebyshev_v, 7=chebyshev_w,
// 8=shifted_chebyshev_t, 9=shifted_chebyshev_u, 10=shifted_chebyshev_v,
// 11=shifted_chebyshev_w, 12=hermite_h, 13=hermite_he, 14=laguerre_l,
// 15=legendre_p
inline float eval_special_binary_f(float a, float b, uint op_id) {
  switch (op_id) {
    case 0u:
      return bin_igamma_f(a, b);
    case 1u:
      return bin_igammac_f(a, b);
    case 2u:
      return bin_zeta_f(a, b);
    case 3u:
      return bin_xlog1py_f(a, b);
    case 4u:
      return bin_chebyshev_t_f(a, b);
    case 5u:
      return bin_chebyshev_u_f(a, b);
    case 6u:
      return bin_chebyshev_v_f(a, b);
    case 7u:
      return bin_chebyshev_w_f(a, b);
    case 8u:
      return bin_shifted_chebyshev_t_f(a, b);
    case 9u:
      return bin_shifted_chebyshev_u_f(a, b);
    case 10u:
      return bin_shifted_chebyshev_v_f(a, b);
    case 11u:
      return bin_shifted_chebyshev_w_f(a, b);
    case 12u:
      return bin_hermite_h_f(a, b);
    case 13u:
      return bin_hermite_he_f(a, b);
    case 14u:
      return bin_laguerre_l_f(a, b);
    case 15u:
      return bin_legendre_p_f(a, b);
    default:
      return a;
  }
}

template <typename T>
kernel void special_binary_dense(device T* out [[buffer(0)]],
                                 device const T* lhs [[buffer(1)]],
                                 device const T* rhs [[buffer(2)]],
                                 constant SpecialBinaryParams& p [[buffer(3)]],
                                 uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint op = p.op_id;
  if (first + ILP_PER_THREAD <= p.numel) {
#pragma unroll
    for (uint j = 0; j < ILP_PER_THREAD; ++j) {
      out[first + j] = static_cast<T>(eval_special_binary_f(
          static_cast<float>(lhs[first + j]),
          static_cast<float>(rhs[first + j]), op));
    }
  } else {
    for (uint i = first; i < p.numel; ++i) {
      out[i] = static_cast<T>(eval_special_binary_f(
          static_cast<float>(lhs[i]), static_cast<float>(rhs[i]), op));
    }
  }
}

// Forward-mode dual-number binary AD (op_id: 0=add, 1=sub, 2=mul, 3=div, 4=pow).
struct ForwardBinaryParams {
  uint numel;
  uint op_id;
};

template <typename T>
kernel void forward_binary_dense(device T* out_r [[buffer(0)]],
                                 device T* out_dr [[buffer(1)]],
                                 device const T* a [[buffer(2)]],
                                 device const T* da [[buffer(3)]],
                                 device const T* b [[buffer(4)]],
                                 device const T* db [[buffer(5)]],
                                 constant ForwardBinaryParams& p [[buffer(6)]],
                                 uint tid [[thread_position_in_grid]]) {
  const uint first = tid * ILP_PER_THREAD;
  const uint end = (first + ILP_PER_THREAD <= p.numel)
                       ? (first + ILP_PER_THREAD)
                       : p.numel;
  const uint op = p.op_id;
  for (uint i = first; i < end; ++i) {
    const float x = static_cast<float>(a[i]);
    const float y = static_cast<float>(b[i]);
    const float gx = static_cast<float>(da[i]);
    const float gy = static_cast<float>(db[i]);
    float v = x;
    float d = gx;
    switch (op) {
      case 0u:  // add
        v = x + y;
        d = gx + gy;
        break;
      case 1u:  // sub
        v = x - y;
        d = gx - gy;
        break;
      case 2u:  // mul
        v = x * y;
        d = gx * y + x * gy;
        break;
      case 3u:  // div
        v = x / y;
        d = (gx - v * gy) / y;
        break;
      case 4u:  // pow
        v = ::metal::precise::pow(x, y);
        d = v * (gy * ::metal::precise::log(x) + y * gx / x);
        break;
      default:
        break;
    }
    out_r[i] = static_cast<T>(v);
    out_dr[i] = static_cast<T>(d);
  }
}

#define REGISTER_SPECIAL_FWD_BINARY(DTYPE)                                    \
  template [[host_name("special_binary_dense_" #DTYPE)]] kernel void          \
  special_binary_dense<DTYPE>(device DTYPE * out [[buffer(0)]],               \
                              device const DTYPE * lhs [[buffer(1)]],         \
                              device const DTYPE * rhs [[buffer(2)]],         \
                              constant SpecialBinaryParams & p [[buffer(3)]], \
                              uint tid [[thread_position_in_grid]]);          \
  template [[host_name("forward_binary_dense_" #DTYPE)]] kernel void          \
  forward_binary_dense<DTYPE>(device DTYPE * out_r [[buffer(0)]],             \
                              device DTYPE * out_dr [[buffer(1)]],            \
                              device const DTYPE * a [[buffer(2)]],           \
                              device const DTYPE * da [[buffer(3)]],          \
                              device const DTYPE * b [[buffer(4)]],           \
                              device const DTYPE * db [[buffer(5)]],          \
                              constant ForwardBinaryParams & p [[buffer(6)]], \
                              uint tid [[thread_position_in_grid]]);

REGISTER_SPECIAL_FWD_BINARY(float)
REGISTER_SPECIAL_FWD_BINARY(half)
REGISTER_SPECIAL_FWD_BINARY(bfloat)
