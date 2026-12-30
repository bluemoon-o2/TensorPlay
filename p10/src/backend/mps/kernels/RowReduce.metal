// Row reductions, softmax, log_softmax, softmax/log_softmax backward, and
// var/std kernels over the innermost axis for float, half, and bfloat (with
// FP32 internal accumulation).

#include <metal_array>
#include <metal_simdgroup>
#include <metal_stdlib>

#include "common.h"

using namespace metal;
using namespace p10::metal;

P10_METAL_CONSTEXPR unsigned kSumChains = 8;

using RowSizes = metal::array<uint32_t, 2>;

// Accumulates in FP32 and writes out in OutT.
template <typename InT, typename OutT>
kernel void row_sum_inner(device OutT* out [[buffer(0)]],
                          device const InT* src [[buffer(1)]],
                          constant RowSizes& sizes [[buffer(2)]],
                          constant float& divisor [[buffer(3)]],
                          uint tptg [[threads_per_threadgroup]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const InT* values = src + (uint64_t)row * (uint64_t)n;

  metal::array<float, kSumChains> acc;
#pragma unroll
  for (uint j = 0; j < kSumChains; ++j) {
    acc[j] = 0.0f;
  }
  const uint stride = simdgroup_size * kSumChains;
  const uint whole = (n / stride) * stride;
  for (uint base = 0; base < whole; base += stride) {
#pragma unroll
    for (uint j = 0; j < kSumChains; ++j) {
      acc[j] += static_cast<float>(values[base + j * simdgroup_size + lane]);
    }
  }
  for (uint i = whole + lane; i < n; i += simdgroup_size) {
    acc[0] += static_cast<float>(values[i]);
  }
  float total = acc[0];
#pragma unroll
  for (uint j = 1; j < kSumChains; ++j) {
    total += acc[j];
  }
  total = simd_sum(total);
  if (lane == 0) {
    if (divisor > 0.0f) {
      total /= divisor;
    }
    out[row] = static_cast<OutT>(total);
  }
}

struct arg_max_f {
  static inline constexpr float identity() { return -INFINITY; }
  static inline bool replace(float candidate, float held) {
    if (::metal::isnan(held)) {
      return false;
    }
    return ::metal::isnan(candidate) || candidate > held;
  }
};

struct arg_min_f {
  static inline constexpr float identity() { return INFINITY; }
  static inline bool replace(float candidate, float held) {
    if (::metal::isnan(held)) {
      return false;
    }
    return ::metal::isnan(candidate) || candidate < held;
  }
};

struct ExtremumF {
  float value;
  uint32_t index;
};

template <typename Op, typename T>
inline void scan_row(device const T* values, uint n, uint lane, thread float& held,
                     thread uint32_t& held_index) {
  held = Op::identity();
  held_index = 0;
  for (uint i = lane; i < n; i += simdgroup_size) {
    const float candidate = static_cast<float>(values[i]);
    if (Op::replace(candidate, held)) {
      held = candidate;
      held_index = i;
    }
  }
}

template <typename Op>
inline void fold_pair(thread float& held, thread uint32_t& held_index,
                      uint rival_mask) {
  const float rival = simd_shuffle_xor(held, rival_mask);
  const uint32_t rival_index = simd_shuffle_xor(held_index, rival_mask);
  const bool tied =
      rival == held || (::metal::isnan(rival) && ::metal::isnan(held));
  if (Op::replace(rival, held) || (tied && rival_index < held_index)) {
    held = rival;
    held_index = rival_index;
  }
}

template <typename Op>
inline ExtremumF fold_row(float held, uint32_t held_index) {
  fold_pair<Op>(held, held_index, 1);
  fold_pair<Op>(held, held_index, 2);
  fold_pair<Op>(held, held_index, 4);
  fold_pair<Op>(held, held_index, 8);
  fold_pair<Op>(held, held_index, 16);
  return {held, held_index};
}

template <typename Op, typename T>
kernel void row_arg_inner(device long* out [[buffer(0)]],
                          device const T* src [[buffer(1)]],
                          constant RowSizes& sizes [[buffer(2)]],
                          uint tptg [[threads_per_threadgroup]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const T* values = src + (uint64_t)row * (uint64_t)n;

  float held;
  uint32_t held_index;
  scan_row<Op>(values, n, lane, held, held_index);
  const ExtremumF answer = fold_row<Op>(held, held_index);
  if (lane == 0) {
    out[row] = static_cast<long>(answer.index);
  }
}

template <typename Op, typename InT, typename OutT>
kernel void row_value_inner(device OutT* out [[buffer(0)]],
                            device const InT* src [[buffer(1)]],
                            constant RowSizes& sizes [[buffer(2)]],
                            uint tptg [[threads_per_threadgroup]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const InT* values = src + (uint64_t)row * (uint64_t)n;

  float held;
  uint32_t held_index;
  scan_row<Op>(values, n, lane, held, held_index);
  const ExtremumF answer = fold_row<Op>(held, held_index);
  if (lane == 0) {
    out[row] = static_cast<OutT>(answer.value);
  }
}

template <typename Op, typename T>
kernel void row_value_arg_inner(device T* out_value [[buffer(0)]],
                                device long* out_index [[buffer(1)]],
                                device const T* src [[buffer(2)]],
                                constant RowSizes& sizes [[buffer(3)]],
                                uint tptg [[threads_per_threadgroup]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const T* values = src + (uint64_t)row * (uint64_t)n;

  float held;
  uint32_t held_index;
  scan_row<Op>(values, n, lane, held, held_index);
  const ExtremumF answer = fold_row<Op>(held, held_index);
  if (lane == 0) {
    out_value[row] = static_cast<T>(answer.value);
    out_index[row] = static_cast<long>(answer.index);
  }
}

template <typename T>
inline uint element_is_set(T value) {
  return static_cast<float>(value) != 0.0f ? 1u : 0u;
}

inline uint element_is_set(bool value) { return value ? 1u : 0u; }

template <typename T>
struct all_nonzero {
  static inline constexpr uint identity() { return 1u; }
  static inline uint test(T value) { return element_is_set(value); }
  static inline uint combine(uint held, uint seen) {
    return seen < held ? seen : held;
  }
  static inline uint reduce(uint held) { return simd_min(held); }
  static inline bool settled(uint folded) { return folded == 0u; }
};

template <typename T>
struct any_nonzero {
  static inline constexpr uint identity() { return 0u; }
  static inline uint test(T value) { return element_is_set(value); }
  static inline uint combine(uint held, uint seen) {
    return seen > held ? seen : held;
  }
  static inline uint reduce(uint held) { return simd_max(held); }
  static inline bool settled(uint folded) { return folded != 0u; }
};

template <typename Op, typename T>
kernel void row_pred_inner(device bool* out [[buffer(0)]],
                           device const T* src [[buffer(1)]],
                           constant RowSizes& sizes [[buffer(2)]],
                           uint tptg [[threads_per_threadgroup]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const T* values = src + (uint64_t)row * (uint64_t)n;

  metal::array<uint, kSumChains> held;
#pragma unroll
  for (uint j = 0; j < kSumChains; ++j) {
    held[j] = Op::identity();
  }
  const uint stride = simdgroup_size * kSumChains;
  const uint whole = (n / stride) * stride;
  for (uint base = 0; base < whole; base += stride) {
#pragma unroll
    for (uint j = 0; j < kSumChains; ++j) {
      held[j] = Op::combine(held[j],
                            Op::test(values[base + j * simdgroup_size + lane]));
    }
    uint current = held[0];
#pragma unroll
    for (uint j = 1; j < kSumChains; ++j) {
      current = Op::combine(current, held[j]);
    }
    const uint seen = Op::reduce(current);
    if (Op::settled(seen)) {
      if (lane == 0) {
        out[row] = seen != 0u;
      }
      return;
    }
  }
  for (uint i = whole + lane; i < n; i += simdgroup_size) {
    held[0] = Op::combine(held[0], Op::test(values[i]));
  }
  uint acc = held[0];
#pragma unroll
  for (uint j = 1; j < kSumChains; ++j) {
    acc = Op::combine(acc, held[j]);
  }
  const uint folded = Op::reduce(acc);
  if (lane == 0) {
    out[row] = folded != 0u;
  }
}

template <typename T>
kernel void logsumexp_row(device T* out [[buffer(0)]],
                          device const T* src [[buffer(1)]],
                          constant RowSizes& sizes [[buffer(2)]],
                          uint tptg [[threads_per_threadgroup]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const T* values = src + (uint64_t)row * (uint64_t)n;

  float maximum = -INFINITY;
  for (uint i = lane; i < n; i += simdgroup_size) {
    maximum = max(maximum, static_cast<float>(values[i]));
  }
  maximum = simd_max(maximum);

  float total = 0.0f;
  for (uint i = lane; i < n; i += simdgroup_size) {
    total += ::metal::exp(static_cast<float>(values[i]) - maximum);
  }
  total = simd_sum(total);

  if (lane == 0) {
    out[row] = (maximum == -INFINITY || maximum == INFINITY)
        ? static_cast<T>(maximum)
        : static_cast<T>(::metal::log(total) + maximum);
  }
}

// Chunk reduction always writes FP32 partials so long FP16/BF16 tensors keep
// full accumulation precision before the final fold pass.
template <typename T, bool Square>
kernel void sum_chunk(device float* out [[buffer(0)]],
                      device const T* src [[buffer(1)]],
                      constant uint& numel [[buffer(2)]],
                      constant uint& chunk [[buffer(3)]],
                      uint tptg [[threads_per_threadgroup]],
                      uint tgid [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint group [[simdgroup_index_in_threadgroup]]) {
  const uint gid = tgid * (tptg / simdgroup_size) + group;
  const uint first = gid * chunk;
  if (first >= numel) {
    return;
  }
  const uint last = min(first + chunk, numel);
  const uint count = last - first;

  metal::array<float, kSumChains> acc;
#pragma unroll
  for (uint j = 0; j < kSumChains; ++j) {
    acc[j] = 0.0f;
  }
  const uint stride = simdgroup_size * kSumChains;
  const uint whole = (count / stride) * stride;
  for (uint base = first; base < first + whole; base += stride) {
#pragma unroll
    for (uint j = 0; j < kSumChains; ++j) {
      const float value =
          static_cast<float>(src[base + j * simdgroup_size + lane]);
      acc[j] += Square ? value * value : value;
    }
  }
  for (uint i = first + whole + lane; i < last; i += simdgroup_size) {
    const float value = static_cast<float>(src[i]);
    acc[0] += Square ? value * value : value;
  }
  float total = acc[0];
#pragma unroll
  for (uint j = 1; j < kSumChains; ++j) {
    total += acc[j];
  }
  total = simd_sum(total);
  if (lane == 0) {
    out[gid] = total;
  }
}

template <typename Op, typename T>
kernel void extremum_chunk(device float* out [[buffer(0)]],
                           device const T* src [[buffer(1)]],
                           constant uint& numel [[buffer(2)]],
                           constant uint& chunk [[buffer(3)]],
                           uint tptg [[threads_per_threadgroup]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint group [[simdgroup_index_in_threadgroup]]) {
  const uint gid = tgid * (tptg / simdgroup_size) + group;
  const uint first = gid * chunk;
  if (first >= numel) {
    return;
  }
  const uint last = min(first + chunk, numel);
  const uint count = last - first;

  metal::array<float, kSumChains> held;
#pragma unroll
  for (uint j = 0; j < kSumChains; ++j) {
    held[j] = Op::identity();
  }
  const uint stride = simdgroup_size * kSumChains;
  const uint whole = (count / stride) * stride;
  for (uint base = first; base < first + whole; base += stride) {
#pragma unroll
    for (uint j = 0; j < kSumChains; ++j) {
      const float candidate =
          static_cast<float>(src[base + j * simdgroup_size + lane]);
      if (Op::replace(candidate, held[j])) {
        held[j] = candidate;
      }
    }
  }
  for (uint i = first + whole + lane; i < last; i += simdgroup_size) {
    const float candidate = static_cast<float>(src[i]);
    if (Op::replace(candidate, held[0])) {
      held[0] = candidate;
    }
  }
  float best = held[0];
#pragma unroll
  for (uint j = 1; j < kSumChains; ++j) {
    if (Op::replace(held[j], best)) {
      best = held[j];
    }
  }
#pragma unroll
  for (uint mask = 1; mask < simdgroup_size; mask <<= 1) {
    const float rival = simd_shuffle_xor(best, mask);
    if (Op::replace(rival, best)) {
      best = rival;
    }
  }
  if (lane == 0) {
    out[gid] = best;
  }
}

// ---------------------------------------------------------------------------
// Softmax & log_softmax
//   1. softmax_row_simd:  n <= 256 (1 simdgroup/row, registers, ZERO barriers)
//   2. softmax_row_vec8:  256 < n <= 4096, n % 8 == 0, 16B aligned (1 TG/row,
//                         128-bit coalesced load+store, registers, 2 barriers)
//   3. softmax_row_reg:   256 < n <= 4096, general unaligned (1 TG/row,
//                         register-cached, 2 barriers, zero 32KB TG cache)
//   4. softmax_row_large: n > 4096 (1 TG of 256 threads/row, chunked online
//                         softmax with 128-bit vectorized loads when aligned)
// ---------------------------------------------------------------------------

constant constexpr float kRowLog2E = 1.44269504088896340736f;

template <typename T>
inline void row_load8_f32(device const T* ptr, thread float4& a,
                          thread float4& b) {
  a = float4(static_cast<float>(ptr[0]), static_cast<float>(ptr[1]),
             static_cast<float>(ptr[2]), static_cast<float>(ptr[3]));
  b = float4(static_cast<float>(ptr[4]), static_cast<float>(ptr[5]),
             static_cast<float>(ptr[6]), static_cast<float>(ptr[7]));
}

template <>
inline void row_load8_f32<half>(device const half* ptr, thread float4& a,
                                thread float4& b) {
  const uint4 raw = *reinterpret_cast<device const uint4*>(ptr);
  const half2 h0 = as_type<half2>(raw.x);
  const half2 h1 = as_type<half2>(raw.y);
  const half2 h2 = as_type<half2>(raw.z);
  const half2 h3 = as_type<half2>(raw.w);
  a = float4(static_cast<float>(h0.x), static_cast<float>(h0.y),
             static_cast<float>(h1.x), static_cast<float>(h1.y));
  b = float4(static_cast<float>(h2.x), static_cast<float>(h2.y),
             static_cast<float>(h3.x), static_cast<float>(h3.y));
}

template <>
inline void row_load8_f32<bfloat>(device const bfloat* ptr, thread float4& a,
                                  thread float4& b) {
  const uint4 raw = *reinterpret_cast<device const uint4*>(ptr);
  a = float4(as_type<float>(raw.x << 16u), as_type<float>(raw.x & 0xFFFF0000u),
             as_type<float>(raw.y << 16u), as_type<float>(raw.y & 0xFFFF0000u));
  b = float4(as_type<float>(raw.z << 16u), as_type<float>(raw.z & 0xFFFF0000u),
             as_type<float>(raw.w << 16u), as_type<float>(raw.w & 0xFFFF0000u));
}

template <>
inline void row_load8_f32<float>(device const float* ptr, thread float4& a,
                                 thread float4& b) {
  device const float4* vp = reinterpret_cast<device const float4*>(ptr);
  a = vp[0];
  b = vp[1];
}

template <typename T>
inline void row_store8_f32(device T* ptr, float4 a, float4 b) {
  ptr[0] = static_cast<T>(a.x);
  ptr[1] = static_cast<T>(a.y);
  ptr[2] = static_cast<T>(a.z);
  ptr[3] = static_cast<T>(a.w);
  ptr[4] = static_cast<T>(b.x);
  ptr[5] = static_cast<T>(b.y);
  ptr[6] = static_cast<T>(b.z);
  ptr[7] = static_cast<T>(b.w);
}

template <>
inline void row_store8_f32<half>(device half* ptr, float4 a, float4 b) {
  const uint u0 = as_type<uint>(half2(static_cast<half>(a.x), static_cast<half>(a.y)));
  const uint u1 = as_type<uint>(half2(static_cast<half>(a.z), static_cast<half>(a.w)));
  const uint u2 = as_type<uint>(half2(static_cast<half>(b.x), static_cast<half>(b.y)));
  const uint u3 = as_type<uint>(half2(static_cast<half>(b.z), static_cast<half>(b.w)));
  *reinterpret_cast<device uint4*>(ptr) = uint4(u0, u1, u2, u3);
}

template <>
inline void row_store8_f32<bfloat>(device bfloat* ptr, float4 a, float4 b) {
  const uint u0 = uint(as_type<ushort>(static_cast<bfloat>(a.x))) |
                  (uint(as_type<ushort>(static_cast<bfloat>(a.y))) << 16u);
  const uint u1 = uint(as_type<ushort>(static_cast<bfloat>(a.z))) |
                  (uint(as_type<ushort>(static_cast<bfloat>(a.w))) << 16u);
  const uint u2 = uint(as_type<ushort>(static_cast<bfloat>(b.x))) |
                  (uint(as_type<ushort>(static_cast<bfloat>(b.y))) << 16u);
  const uint u3 = uint(as_type<ushort>(static_cast<bfloat>(b.z))) |
                  (uint(as_type<ushort>(static_cast<bfloat>(b.w))) << 16u);
  *reinterpret_cast<device uint4*>(ptr) = uint4(u0, u1, u2, u3);
}

template <>
inline void row_store8_f32<float>(device float* ptr, float4 a, float4 b) {
  device float4* vp = reinterpret_cast<device float4*>(ptr);
  vp[0] = a;
  vp[1] = b;
}

inline void row_online_combine(thread float& m1, thread float& s1,
                               float m2, float s2) {
  if (s2 == 0.0f && m2 == -INFINITY) {
    return;
  }
  if (s1 == 0.0f && m1 == -INFINITY) {
    m1 = m2;
    s1 = s2;
    return;
  }
  if (m1 != m1 || m2 != m2) {
    m1 = NAN;
    s1 = NAN;
    return;
  }
  if (m2 > m1) {
    s1 = s1 * ::metal::exp2((m1 - m2) * kRowLog2E) + s2;
    m1 = m2;
  } else if (m1 > m2) {
    s1 = s1 + s2 * ::metal::exp2((m2 - m1) * kRowLog2E);
  } else {
    s1 = s1 + s2;
  }
}

// Small rows (n <= 256): 1 simdgroup per row, 8 rows per TG, register-cached,
// zero threadgroup memory and zero barriers.
template <typename T, bool LogSoftmax>
kernel void softmax_row_simd(device T* out [[buffer(0)]],
                             device const T* src [[buffer(1)]],
                             constant RowSizes& sizes [[buffer(2)]],
                             uint tptg [[threads_per_threadgroup]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  const uint64_t row_off = (uint64_t)row * (uint64_t)n;
  device const T* values = src + row_off;
  device T* out_row = out + row_off;

  float reg[8];
  float maximum = -INFINITY;
  uint count = 0u;
  for (uint i = lane; i < n; i += simdgroup_size) {
    const float v = static_cast<float>(values[i]);
    reg[count++] = v;
    maximum = max(maximum, v);
  }
  maximum = simd_max(maximum);

  float total = 0.0f;
  for (uint k = 0u; k < count; ++k) {
    const float e = ::metal::exp2((reg[k] - maximum) * kRowLog2E);
    if (!LogSoftmax) {
      reg[k] = e;
    }
    total += e;
  }
  total = simd_sum(total);

  if (LogSoftmax) {
    const float lse = maximum + ::metal::precise::log(total);
    uint k = 0u;
    for (uint i = lane; i < n; i += simdgroup_size) {
      out_row[i] = static_cast<T>(reg[k++] - lse);
    }
  } else {
    const float scale = 1.0f / total;
    uint k = 0u;
    for (uint i = lane; i < n; i += simdgroup_size) {
      out_row[i] = static_cast<T>(reg[k++] * scale);
    }
  }
}

// Vectorized 128-bit single-read register-cached softmax for aligned rows
// (n % 8 == 0, n <= 4096). 1 threadgroup per row, tptg = round_up_32(n / 8)
// (e.g., 128 threads = 4 simdgroups for n = 1024), 128 bytes TG scratch.
template <typename T, bool LogSoftmax>
kernel void softmax_row_vec8(device T* out [[buffer(0)]],
                             device const T* src [[buffer(1)]],
                             constant RowSizes& sizes [[buffer(2)]],
                             uint tptg [[threads_per_threadgroup]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sgroup [[simdgroup_index_in_threadgroup]]) {
  if (tgid >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  const uint num_vec8 = n >> 3u;
  const uint64_t row_off = (uint64_t)tgid * (uint64_t)n;
  const bool active = tid < num_vec8;

  float4 a = float4(-INFINITY);
  float4 b = float4(-INFINITY);
  float local_max = -INFINITY;
  if (active) {
    row_load8_f32<T>(src + row_off + (tid << 3u), a, b);
    const float4 m4 = max(a, b);
    local_max = max(max(m4.x, m4.y), max(m4.z, m4.w));
  }

  threadgroup float s_max[16];
  threadgroup float s_sum[16];
  const uint num_sg = tptg >> 5u;

  float row_max = simd_max(local_max);
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_max[sgroup] = row_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_max = s_max[0];
    for (uint s = 1u; s < num_sg; ++s) {
      row_max = max(row_max, s_max[s]);
    }
  }

  float4 ea = float4(0.0f);
  float4 eb = float4(0.0f);
  float local_sum = 0.0f;
  if (active) {
    ea = ::metal::exp2((a - row_max) * kRowLog2E);
    eb = ::metal::exp2((b - row_max) * kRowLog2E);
    const float4 st = ea + eb;
    local_sum = (st.x + st.y) + (st.z + st.w);
  }

  float row_sum = simd_sum(local_sum);
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_sum[sgroup] = row_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_sum = s_sum[0];
    for (uint s = 1u; s < num_sg; ++s) {
      row_sum += s_sum[s];
    }
  }

  if (active) {
    if (LogSoftmax) {
      const float lse = row_max + ::metal::precise::log(row_sum);
      row_store8_f32<T>(out + row_off + (tid << 3u), a - lse, b - lse);
    } else {
      const float inv_sum = 1.0f / row_sum;
      row_store8_f32<T>(out + row_off + (tid << 3u), ea * inv_sum, eb * inv_sum);
    }
  }
}

// Register-cached softmax for general unaligned medium rows (n <= 4096):
// 1 threadgroup per row, up to 8 elements per thread in registers, zero 32KB
// threadgroup cache.
template <typename T, bool LogSoftmax>
kernel void softmax_row_reg(device T* out [[buffer(0)]],
                            device const T* src [[buffer(1)]],
                            constant RowSizes& sizes [[buffer(2)]],
                            uint tptg [[threads_per_threadgroup]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sgroup [[simdgroup_index_in_threadgroup]]) {
  if (tgid >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  const uint64_t row_off = (uint64_t)tgid * (uint64_t)n;
  device const T* values = src + row_off;
  device T* out_row = out + row_off;

  float reg[8];
  float local_max = -INFINITY;
  uint count = 0u;
  for (uint i = tid; i < n; i += tptg) {
    const float v = static_cast<float>(values[i]);
    reg[count++] = v;
    local_max = max(local_max, v);
  }

  threadgroup float s_max[16];
  threadgroup float s_sum[16];
  const uint num_sg = tptg >> 5u;

  float row_max = simd_max(local_max);
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_max[sgroup] = row_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_max = s_max[0];
    for (uint s = 1u; s < num_sg; ++s) {
      row_max = max(row_max, s_max[s]);
    }
  }

  float local_sum = 0.0f;
  for (uint k = 0u; k < count; ++k) {
    const float e = ::metal::exp2((reg[k] - row_max) * kRowLog2E);
    if (!LogSoftmax) {
      reg[k] = e;
    }
    local_sum += e;
  }

  float row_sum = simd_sum(local_sum);
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_sum[sgroup] = row_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_sum = s_sum[0];
    for (uint s = 1u; s < num_sg; ++s) {
      row_sum += s_sum[s];
    }
  }

  if (LogSoftmax) {
    const float lse = row_max + ::metal::precise::log(row_sum);
    uint k = 0u;
    for (uint i = tid; i < n; i += tptg) {
      out_row[i] = static_cast<T>(reg[k++] - lse);
    }
  } else {
    const float inv_sum = 1.0f / row_sum;
    uint k = 0u;
    for (uint i = tid; i < n; i += tptg) {
      out_row[i] = static_cast<T>(reg[k++] * inv_sum);
    }
  }
}

// Legacy cached form retained for symbol compatibility.
template <typename T, bool LogSoftmax>
kernel void softmax_row_cached(device T* out [[buffer(0)]],
                               device const T* src [[buffer(1)]],
                               constant RowSizes& sizes [[buffer(2)]],
                               threadgroup float* cache [[threadgroup(0)]],
                               uint tptg [[threads_per_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const T* values = src + (uint64_t)row * (uint64_t)n;
  device T* out_row = out + (uint64_t)row * (uint64_t)n;
  threadgroup float* cache_row = cache + (uint64_t)group * (uint64_t)n;

  float maximum = -INFINITY;
  for (uint i = lane; i < n; i += simdgroup_size) {
    const float value = static_cast<float>(values[i]);
    cache_row[i] = value;
    maximum = max(maximum, value);
  }
  maximum = simd_max(maximum);

  float total = 0.0f;
  for (uint i = lane; i < n; i += simdgroup_size) {
    const float shifted = cache_row[i] - maximum;
    const float e = ::metal::exp2(shifted * kRowLog2E);
    if (!LogSoftmax) {
      cache_row[i] = e;
    }
    total += e;
  }
  total = simd_sum(total);

  if (LogSoftmax) {
    const float lse = maximum + ::metal::precise::log(total);
    for (uint i = lane; i < n; i += simdgroup_size) {
      out_row[i] = static_cast<T>(cache_row[i] - lse);
    }
  } else {
    const float scale = 1.0f / total;
    for (uint i = lane; i < n; i += simdgroup_size) {
      out_row[i] = static_cast<T>(cache_row[i] * scale);
    }
  }
}

// Streaming large-row form (n > 4096, e.g., 32K–256K LLM vocabularies):
// 1 threadgroup (256 threads) per row with 128-bit vectorized loads/stores
// when 16-byte aligned and n % 8 == 0, chunked online softmax with exp2 in
// pass 1, and vectorized write in pass 2.
template <typename T, bool LogSoftmax>
kernel void softmax_row_large(device T* out [[buffer(0)]],
                              device const T* src [[buffer(1)]],
                              constant RowSizes& sizes [[buffer(2)]],
                              uint tptg [[threads_per_threadgroup]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sgroup [[simdgroup_index_in_threadgroup]]) {
  if (tgid >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  const uint64_t row_off = (uint64_t)tgid * (uint64_t)n;
  device const T* values = src + row_off;
  device T* out_row = out + row_off;

  const bool vec8_ok = ((n & 7u) == 0u) &&
                       ((reinterpret_cast<ulong>(values) & 15ul) == 0ul) &&
                       ((reinterpret_cast<ulong>(out_row) & 15ul) == 0ul);

  float m = -INFINITY;
  float d = 0.0f;

  if (vec8_ok) {
    const uint num_vec8 = n >> 3u;
    for (uint v = tid; v < num_vec8; v += tptg) {
      float4 a, b;
      row_load8_f32<T>(values + (v << 3u), a, b);
      const float4 m4 = max(a, b);
      const float cmax = max(max(m4.x, m4.y), max(m4.z, m4.w));
      const float new_m = max(m, cmax);
      if (::metal::isfinite(new_m)) {
        if (new_m > m) {
          if (d != 0.0f) {
            d *= ::metal::exp2((m - new_m) * kRowLog2E);
          }
          m = new_m;
        }
        const float4 e0 = ::metal::exp2((a - m) * kRowLog2E);
        const float4 e1 = ::metal::exp2((b - m) * kRowLog2E);
        const float4 st = e0 + e1;
        d += (st.x + st.y) + (st.z + st.w);
      } else {
        for (uint k = 0u; k < 8u; ++k) {
          const float val = (k < 4u) ? a[k] : b[k - 4u];
          if (val != val) {
            m = NAN;
            d = NAN;
          } else if (m == m) {
            const float mn = max(m, val);
            if (mn > m) {
              d = (d != 0.0f) ? d * ::metal::exp2((m - mn) * kRowLog2E) + 1.0f : 1.0f;
              m = mn;
            } else if (val == m) {
              if (m != -INFINITY) d += 1.0f;
            } else {
              d += ::metal::exp2((val - m) * kRowLog2E);
            }
          }
        }
      }
    }
  } else {
    for (uint i = tid; i < n; i += tptg) {
      const float val = static_cast<float>(values[i]);
      if (val != val) {
        m = NAN;
        d = NAN;
      } else if (m == m) {
        const float mn = max(m, val);
        if (mn > m) {
          d = (d != 0.0f) ? d * ::metal::exp2((m - mn) * kRowLog2E) + 1.0f : 1.0f;
          m = mn;
        } else if (val == m) {
          if (m != -INFINITY) d += 1.0f;
        } else {
          d += ::metal::exp2((val - m) * kRowLog2E);
        }
      }
    }
  }

  if (d != d) {
    m = NAN;
  }

  for (uint offset = simdgroup_size / 2u; offset > 0u; offset >>= 1u) {
    const float om = simd_shuffle_down(m, offset);
    const float os = simd_shuffle_down(d, offset);
    row_online_combine(m, d, om, os);
  }

  threadgroup float s_max[32];
  threadgroup float s_sum[32];
  const uint num_sg = tptg >> 5u;
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_max[sgroup] = m;
      s_sum[sgroup] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgroup == 0u) {
      m = (lane < num_sg) ? s_max[lane] : -INFINITY;
      d = (lane < num_sg) ? s_sum[lane] : 0.0f;
      for (uint offset = simdgroup_size / 2u; offset > 0u; offset >>= 1u) {
        const float om = simd_shuffle_down(m, offset);
        const float os = simd_shuffle_down(d, offset);
        row_online_combine(m, d, om, os);
      }
      if (lane == 0u) {
        s_max[0] = m;
        s_sum[0] = d;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = s_max[0];
    d = s_sum[0];
  } else {
    m = simd_broadcast(m, 0u);
    d = simd_broadcast(d, 0u);
  }

  if (LogSoftmax) {
    const float lse = m + ::metal::precise::log(d);
    if (vec8_ok) {
      const uint num_vec8 = n >> 3u;
      for (uint v = tid; v < num_vec8; v += tptg) {
        float4 a, b;
        row_load8_f32<T>(values + (v << 3u), a, b);
        row_store8_f32<T>(out_row + (v << 3u), a - lse, b - lse);
      }
    } else {
      for (uint i = tid; i < n; i += tptg) {
        out_row[i] = static_cast<T>(static_cast<float>(values[i]) - lse);
      }
    }
  } else {
    const float inv_total = 1.0f / d;
    if (vec8_ok) {
      const uint num_vec8 = n >> 3u;
      for (uint v = tid; v < num_vec8; v += tptg) {
        float4 a, b;
        row_load8_f32<T>(values + (v << 3u), a, b);
        row_store8_f32<T>(out_row + (v << 3u),
                          ::metal::exp2((a - m) * kRowLog2E) * inv_total,
                          ::metal::exp2((b - m) * kRowLog2E) * inv_total);
      }
    } else {
      for (uint i = tid; i < n; i += tptg) {
        out_row[i] = static_cast<T>(
            ::metal::exp2((static_cast<float>(values[i]) - m) * kRowLog2E) *
            inv_total);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Softmax & log_softmax backward along the innermost axis
//   softmax bwd:     dx_i = y_i * (dy_i - sum_j(dy_j * y_j))
//   log_softmax bwd: dx_i = dy_i - exp(y_i) * sum_j(dy_j)
// ---------------------------------------------------------------------------

template <typename T, bool LogSoftmax>
kernel void softmax_backward_row(device T* grad_in [[buffer(0)]],
                                 device const T* grad_out [[buffer(1)]],
                                 device const T* out_y [[buffer(2)]],
                                 constant RowSizes& sizes [[buffer(3)]],
                                 uint tptg [[threads_per_threadgroup]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  const uint64_t off = (uint64_t)row * (uint64_t)n;
  device const T* dy = grad_out + off;
  device const T* y = out_y + off;
  device T* dx = grad_in + off;

  float acc = 0.0f;
  for (uint i = lane; i < n; i += simdgroup_size) {
    const float dyi = static_cast<float>(dy[i]);
    if (LogSoftmax) {
      acc += dyi;
    } else {
      acc += dyi * static_cast<float>(y[i]);
    }
  }
  const float sum_val = simd_sum(acc);

  for (uint i = lane; i < n; i += simdgroup_size) {
    const float dyi = static_cast<float>(dy[i]);
    const float yi = static_cast<float>(y[i]);
    if (LogSoftmax) {
      dx[i] = static_cast<T>(dyi - ::metal::exp(yi) * sum_val);
    } else {
      dx[i] = static_cast<T>(yi * (dyi - sum_val));
    }
  }
}

// ---------------------------------------------------------------------------
// Two-pass row variance / std over the innermost axis (FP32 internal math)
// ---------------------------------------------------------------------------

template <typename T, bool IsStd>
kernel void row_var_std_inner(device T* out [[buffer(0)]],
                              device const T* src [[buffer(1)]],
                              constant RowSizes& sizes [[buffer(2)]],
                              constant float& denom [[buffer(3)]],
                              uint tptg [[threads_per_threadgroup]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint group [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg / simdgroup_size) + group;
  if (row >= sizes[0]) {
    return;
  }
  const uint n = sizes[1];
  device const T* values = src + (uint64_t)row * (uint64_t)n;

  float sum = 0.0f;
  for (uint i = lane; i < n; i += simdgroup_size) {
    sum += static_cast<float>(values[i]);
  }
  const float mean = simd_sum(sum) / static_cast<float>(n);

  float sq = 0.0f;
  for (uint i = lane; i < n; i += simdgroup_size) {
    const float diff = static_cast<float>(values[i]) - mean;
    sq += diff * diff;
  }
  const float total_sq = simd_sum(sq);

  if (lane == 0) {
    const float var = total_sq / denom;
    out[row] = static_cast<T>(IsStd ? ::metal::precise::sqrt(var) : var);
  }
}

// ---------------------------------------------------------------------------
// Instantiations
// ---------------------------------------------------------------------------

#define REGISTER_ROW_SUM(DTYPE)                                           \
  template [[host_name("rowsum_" #DTYPE)]] kernel void                    \
  row_sum_inner<DTYPE, DTYPE>(device DTYPE* out, device const DTYPE* src,     \
                              constant RowSizes& sizes,                   \
                              constant float& divisor,                    \
                              uint tptg, uint tgid, uint lane, uint group);

#define REGISTER_ROW_SUM_F32_TO(DTYPE)                                    \
  template [[host_name("rowsum_f32_to_" #DTYPE)]] kernel void             \
  row_sum_inner<float, DTYPE>(device DTYPE* out, device const float* src,     \
                              constant RowSizes& sizes,                   \
                              constant float& divisor,                    \
                              uint tptg, uint tgid, uint lane, uint group);

#define REGISTER_SUM_CHUNK(DTYPE)                                         \
  template [[host_name("sumchunk_" #DTYPE)]] kernel void                  \
  sum_chunk<DTYPE, false>(device float* out, device const DTYPE* src,         \
                          constant uint& numel, constant uint& chunk,     \
                          uint tptg, uint tgid, uint lane, uint group);

#define REGISTER_SUM_SQ_CHUNK(DTYPE)                                      \
  template [[host_name("sumsqchunk_" #DTYPE)]] kernel void                \
  sum_chunk<DTYPE, true>(device float* out, device const DTYPE* src,          \
                         constant uint& numel, constant uint& chunk,      \
                         uint tptg, uint tgid, uint lane, uint group);

#define REGISTER_EXTREMUM_CHUNK(HOST_NAME, OP, DTYPE)                     \
  template [[host_name(#HOST_NAME "_" #DTYPE)]] kernel void               \
  extremum_chunk<OP, DTYPE>(device float* out, device const DTYPE* src,       \
                            constant uint& numel, constant uint& chunk,   \
                            uint tptg, uint tgid, uint lane, uint group);

#define REGISTER_ARG_REDUCTION(HOST_NAME, OP, DTYPE)                      \
  template [[host_name(#HOST_NAME "_" #DTYPE)]] kernel void               \
  row_arg_inner<OP, DTYPE>(device long* out, device const DTYPE* src,         \
                           constant RowSizes& sizes,                      \
                           uint tptg, uint tgid, uint lane, uint group);

#define REGISTER_VALUE_REDUCTION(HOST_NAME, OP, DTYPE)                    \
  template [[host_name(#HOST_NAME "_" #DTYPE)]] kernel void               \
  row_value_inner<OP, DTYPE, DTYPE>(device DTYPE* out,                    \
                                    device const DTYPE* src,                  \
                                    constant RowSizes& sizes,             \
                                    uint tptg, uint tgid, uint lane,      \
                                    uint group);

#define REGISTER_VALUE_F32_TO(HOST_NAME, OP, DTYPE)                       \
  template [[host_name(#HOST_NAME "_f32_to_" #DTYPE)]] kernel void        \
  row_value_inner<OP, float, DTYPE>(device DTYPE* out,                    \
                                    device const float* src,                  \
                                    constant RowSizes& sizes,             \
                                    uint tptg, uint tgid, uint lane,      \
                                    uint group);

#define REGISTER_VALUE_ARG_REDUCTION(HOST_NAME, OP, DTYPE)                \
  template [[host_name(#HOST_NAME "_" #DTYPE)]] kernel void               \
  row_value_arg_inner<OP, DTYPE>(device DTYPE* out_value,                 \
                                 device long* out_index,                  \
                                 device const DTYPE* src,                     \
                                 constant RowSizes& sizes,                \
                                 uint tptg, uint tgid, uint lane,         \
                                 uint group);

#define REGISTER_PREDICATE_REDUCTION(HOST_NAME, OP, DTYPE)                \
  template [[host_name(#HOST_NAME "_" #DTYPE)]] kernel void               \
  row_pred_inner<OP<DTYPE>, DTYPE>(device bool* out,                      \
                                   device const DTYPE* src,                   \
                                   constant RowSizes& sizes,              \
                                   uint tptg, uint tgid, uint lane,       \
                                   uint group);

#define REGISTER_SOFTMAX_SUITE(DTYPE)                                     \
  template [[host_name("softmax_row_simd_" #DTYPE)]] kernel void          \
  softmax_row_simd<DTYPE, false>(device DTYPE* out,                       \
                                 device const DTYPE* src,                 \
                                 constant RowSizes& sizes,                \
                                 uint tptg, uint tgid, uint lane,         \
                                 uint group);                             \
  template [[host_name("log_softmax_row_simd_" #DTYPE)]] kernel void      \
  softmax_row_simd<DTYPE, true>(device DTYPE* out,                        \
                                device const DTYPE* src,                  \
                                constant RowSizes& sizes,                 \
                                uint tptg, uint tgid, uint lane,          \
                                uint group);                              \
  template [[host_name("softmax_row_vec8_" #DTYPE)]] kernel void          \
  softmax_row_vec8<DTYPE, false>(device DTYPE* out,                       \
                                 device const DTYPE* src,                 \
                                 constant RowSizes& sizes,                \
                                 uint tptg, uint tgid, uint tid,          \
                                 uint lane, uint sgroup);                 \
  template [[host_name("log_softmax_row_vec8_" #DTYPE)]] kernel void      \
  softmax_row_vec8<DTYPE, true>(device DTYPE* out,                        \
                                device const DTYPE* src,                  \
                                constant RowSizes& sizes,                 \
                                uint tptg, uint tgid, uint tid,           \
                                uint lane, uint sgroup);                  \
  template [[host_name("softmax_row_reg_" #DTYPE)]] kernel void           \
  softmax_row_reg<DTYPE, false>(device DTYPE* out,                        \
                                device const DTYPE* src,                  \
                                constant RowSizes& sizes,                 \
                                uint tptg, uint tgid, uint tid,           \
                                uint lane, uint sgroup);                  \
  template [[host_name("log_softmax_row_reg_" #DTYPE)]] kernel void       \
  softmax_row_reg<DTYPE, true>(device DTYPE* out,                         \
                               device const DTYPE* src,                   \
                               constant RowSizes& sizes,                  \
                               uint tptg, uint tgid, uint tid,            \
                               uint lane, uint sgroup);                   \
  template [[host_name("softmax_row_" #DTYPE)]] kernel void               \
  softmax_row_cached<DTYPE, false>(device DTYPE* out,                     \
                                   device const DTYPE* src,                   \
                                   constant RowSizes& sizes,              \
                                   threadgroup float* cache,              \
                                   uint tptg, uint tgid, uint lane,       \
                                   uint group);                           \
  template [[host_name("log_softmax_row_" #DTYPE)]] kernel void           \
  softmax_row_cached<DTYPE, true>(device DTYPE* out,                      \
                                  device const DTYPE* src,                    \
                                  constant RowSizes& sizes,               \
                                  threadgroup float* cache,               \
                                  uint tptg, uint tgid, uint lane,        \
                                  uint group);                            \
  template [[host_name("softmax_row_large_" #DTYPE)]] kernel void         \
  softmax_row_large<DTYPE, false>(device DTYPE* out,                      \
                                  device const DTYPE* src,                \
                                  constant RowSizes& sizes,               \
                                  uint tptg, uint tgid, uint tid,         \
                                  uint lane, uint sgroup);                \
  template [[host_name("log_softmax_row_large_" #DTYPE)]] kernel void     \
  softmax_row_large<DTYPE, true>(device DTYPE* out,                       \
                                 device const DTYPE* src,                 \
                                 constant RowSizes& sizes,                \
                                 uint tptg, uint tgid, uint tid,          \
                                 uint lane, uint sgroup);                 \
  template [[host_name("softmax_backward_row_" #DTYPE)]] kernel void      \
  softmax_backward_row<DTYPE, false>(device DTYPE* grad_in,               \
                                     device const DTYPE* grad_out,            \
                                     device const DTYPE* out_y,               \
                                     constant RowSizes& sizes,            \
                                     uint tptg, uint tgid, uint lane,     \
                                     uint group);                         \
  template [[host_name("log_softmax_backward_row_" #DTYPE)]] kernel void  \
  softmax_backward_row<DTYPE, true>(device DTYPE* grad_in,                \
                                    device const DTYPE* grad_out,             \
                                    device const DTYPE* out_y,                \
                                    constant RowSizes& sizes,             \
                                    uint tptg, uint tgid, uint lane,      \
                                    uint group);                          \
  template [[host_name("rowvar_" #DTYPE)]] kernel void                    \
  row_var_std_inner<DTYPE, false>(device DTYPE* out, device const DTYPE* src, \
                                  constant RowSizes& sizes,               \
                                  constant float& denom,                  \
                                  uint tptg, uint tgid, uint lane,        \
                                  uint group);                            \
  template [[host_name("rowstd_" #DTYPE)]] kernel void                    \
  row_var_std_inner<DTYPE, true>(device DTYPE* out, device const DTYPE* src,  \
                                 constant RowSizes& sizes,                \
                                 constant float& denom,                   \
                                 uint tptg, uint tgid, uint lane,         \
                                 uint group);

#define REGISTER_FLOAT_REDUCTIONS(DTYPE)                                  \
  REGISTER_ROW_SUM(DTYPE)                                                 \
  REGISTER_SUM_CHUNK(DTYPE)                                               \
  REGISTER_SUM_SQ_CHUNK(DTYPE)                                            \
  REGISTER_EXTREMUM_CHUNK(maxchunk, arg_max_f, DTYPE)                     \
  REGISTER_EXTREMUM_CHUNK(minchunk, arg_min_f, DTYPE)                     \
  template [[host_name("logsumexp_row_" #DTYPE)]] kernel void             \
  logsumexp_row<DTYPE>(device DTYPE* out, device const DTYPE* src,            \
                       constant RowSizes& sizes, uint tptg, uint tgid,    \
                       uint lane, uint group);                            \
  REGISTER_ARG_REDUCTION(argmax, arg_max_f, DTYPE)                        \
  REGISTER_ARG_REDUCTION(argmin, arg_min_f, DTYPE)                        \
  REGISTER_VALUE_REDUCTION(rowmax, arg_max_f, DTYPE)                      \
  REGISTER_VALUE_REDUCTION(rowmin, arg_min_f, DTYPE)                      \
  REGISTER_VALUE_ARG_REDUCTION(rowmaxidx, arg_max_f, DTYPE)               \
  REGISTER_VALUE_ARG_REDUCTION(rowminidx, arg_min_f, DTYPE)               \
  REGISTER_PREDICATE_REDUCTION(rowall, all_nonzero, DTYPE)                \
  REGISTER_PREDICATE_REDUCTION(rowany, any_nonzero, DTYPE)                \
  REGISTER_SOFTMAX_SUITE(DTYPE)

#define REGISTER_REDUCED_FLOAT_FOLD(DTYPE)                                \
  REGISTER_ROW_SUM_F32_TO(DTYPE)                                          \
  REGISTER_VALUE_F32_TO(rowmax, arg_max_f, DTYPE)                         \
  REGISTER_VALUE_F32_TO(rowmin, arg_min_f, DTYPE)

REGISTER_FLOAT_REDUCTIONS(float)
REGISTER_FLOAT_REDUCTIONS(half)
REGISTER_FLOAT_REDUCTIONS(bfloat)
REGISTER_REDUCED_FLOAT_FOLD(half)
REGISTER_REDUCED_FLOAT_FOLD(bfloat)

REGISTER_PREDICATE_REDUCTION(rowall, all_nonzero, bool)
REGISTER_PREDICATE_REDUCTION(rowany, any_nonzero, bool)

// ---------------------------------------------------------------------------
// Coalesced Leading-Axes (Column) Sum / Mean Reduction:
// Reduces src[rows, cols] -> out[cols] (e.g. nn.Linear bias grad dY.sum((0,1)),
// MoE router_probs.mean(dim=0)) with 32-column warp-coalesced loads, FP32
// accumulation, and 8 simdgroups per threadgroup (256 threads/TG).
// ---------------------------------------------------------------------------

struct ColReduceParams {
  uint32_t rows;
  uint32_t cols;
  uint32_t splits;
  float divisor;
};

template <typename InT, typename OutT, bool IsPart = false>
kernel void col_sum_inner(device OutT* out [[buffer(0)]],
                          device const InT* src [[buffer(1)]],
                          constant ColReduceParams& p [[buffer(2)]],
                          uint2 tgid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kNumSG = 8u;
  const uint col = tgid.x * simdgroup_size + lane;
  const uint split = tgid.y;
  const uint rows_per_split = (p.rows + p.splits - 1u) / p.splits;
  const uint r_start = split * rows_per_split;
  const uint r_end = min(r_start + rows_per_split, p.rows);

  float acc = 0.0f;
  if (col < p.cols) {
    const uint64_t cols64 = static_cast<uint64_t>(p.cols);
    uint r = r_start + sg;
    const uint r_step4 = kNumSG * 4u;
    for (; r + 3u * kNumSG < r_end; r += r_step4) {
      acc += static_cast<float>(src[static_cast<uint64_t>(r) * cols64 + col]);
      acc += static_cast<float>(src[static_cast<uint64_t>(r + kNumSG) * cols64 + col]);
      acc += static_cast<float>(src[static_cast<uint64_t>(r + 2u * kNumSG) * cols64 + col]);
      acc += static_cast<float>(src[static_cast<uint64_t>(r + 3u * kNumSG) * cols64 + col]);
    }
    for (; r < r_end; r += kNumSG) {
      acc += static_cast<float>(src[static_cast<uint64_t>(r) * cols64 + col]);
    }
  }

  threadgroup float partials[kNumSG][simdgroup_size];
  partials[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && col < p.cols) {
    float total = partials[0][lane] + partials[1][lane] +
                  partials[2][lane] + partials[3][lane] +
                  partials[4][lane] + partials[5][lane] +
                  partials[6][lane] + partials[7][lane];
    if (p.divisor > 0.0f) {
      total /= p.divisor;
    }
    out[static_cast<uint64_t>(split) * static_cast<uint64_t>(p.cols) + col] =
        static_cast<OutT>(total);
  }
}

#define REGISTER_COL_SUM(DTYPE)                                           \
  template [[host_name("colsum_" #DTYPE)]] kernel void                    \
  col_sum_inner<DTYPE, DTYPE, false>(device DTYPE * out [[buffer(0)]],    \
                              device const DTYPE * src [[buffer(1)]],     \
                              constant ColReduceParams & p [[buffer(2)]], \
                              uint2 tgid [[threadgroup_position_in_grid]],\
                              uint lane [[thread_index_in_simdgroup]],    \
                              uint sg [[simdgroup_index_in_threadgroup]]);\
  template [[host_name("colsum_part_" #DTYPE)]] kernel void               \
  col_sum_inner<DTYPE, float, true>(device float * out [[buffer(0)]],     \
                              device const DTYPE * src [[buffer(1)]],     \
                              constant ColReduceParams & p [[buffer(2)]], \
                              uint2 tgid [[threadgroup_position_in_grid]],\
                              uint lane [[thread_index_in_simdgroup]],    \
                              uint sg [[simdgroup_index_in_threadgroup]]);

#define REGISTER_COL_SUM_F32_TO(DTYPE)                                    \
  template [[host_name("colsum_f32_to_" #DTYPE)]] kernel void             \
  col_sum_inner<float, DTYPE>(device DTYPE * out [[buffer(0)]],           \
                              device const float * src [[buffer(1)]],     \
                              constant ColReduceParams & p [[buffer(2)]], \
                              uint2 tgid [[threadgroup_position_in_grid]],\
                              uint lane [[thread_index_in_simdgroup]],    \
                              uint sg [[simdgroup_index_in_threadgroup]]);

REGISTER_COL_SUM(float)
REGISTER_COL_SUM(half)
REGISTER_COL_SUM(bfloat)
REGISTER_COL_SUM_F32_TO(half)
REGISTER_COL_SUM_F32_TO(bfloat)

// 4-wide vectorized column sum/mean reduction (128 columns per threadgroup,
// 64-bit/128-bit coalesced loads, FP32 accumulation). Requires cols % 4 == 0.
template <typename T>
inline float4 col_load4(const device T* p) {
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
template <>
inline float4 col_load4<float>(const device float* p) {
  return *reinterpret_cast<const device float4*>(p);
}
template <>
inline float4 col_load4<half>(const device half* p) {
  half4 v = *reinterpret_cast<const device half4*>(p);
  return float4(v);
}
template <>
inline float4 col_load4<bfloat>(const device bfloat* p) {
  bfloat4 v = *reinterpret_cast<const device bfloat4*>(p);
  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

template <typename T>
inline void col_store4(device T* p, float4 v) {
  p[0] = static_cast<T>(v.x);
  p[1] = static_cast<T>(v.y);
  p[2] = static_cast<T>(v.z);
  p[3] = static_cast<T>(v.w);
}
template <>
inline void col_store4<float>(device float* p, float4 v) {
  *reinterpret_cast<device float4*>(p) = v;
}
template <>
inline void col_store4<half>(device half* p, float4 v) {
  *reinterpret_cast<device half4*>(p) = half4(v);
}
template <>
inline void col_store4<bfloat>(device bfloat* p, float4 v) {
  *reinterpret_cast<device bfloat4*>(p) =
      bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

template <typename InT, typename OutT, bool IsPart = false>
kernel void col_sum_vec4_inner(device OutT* out [[buffer(0)]],
                               device const InT* src [[buffer(1)]],
                               constant ColReduceParams& p [[buffer(2)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kNumSG = 8u;
  const uint col4 = (tgid.x * simdgroup_size + lane) * 4u;
  const uint split = tgid.y;
  const uint rows_per_split = (p.rows + p.splits - 1u) / p.splits;
  const uint r_start = split * rows_per_split;
  const uint r_end = min(r_start + rows_per_split, p.rows);

  float4 acc = float4(0.0f);
  if (col4 < p.cols) {
    const uint64_t cols64 = static_cast<uint64_t>(p.cols);
    uint r = r_start + sg;
    const uint r_step4 = kNumSG * 4u;
    for (; r + 3u * kNumSG < r_end; r += r_step4) {
      acc += col_load4(src + static_cast<uint64_t>(r) * cols64 + col4);
      acc += col_load4(src + static_cast<uint64_t>(r + kNumSG) * cols64 + col4);
      acc += col_load4(src + static_cast<uint64_t>(r + 2u * kNumSG) * cols64 + col4);
      acc += col_load4(src + static_cast<uint64_t>(r + 3u * kNumSG) * cols64 + col4);
    }
    for (; r < r_end; r += kNumSG) {
      acc += col_load4(src + static_cast<uint64_t>(r) * cols64 + col4);
    }
  }

  threadgroup float4 partials[kNumSG][simdgroup_size];
  partials[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && col4 < p.cols) {
    float4 total = (partials[0][lane] + partials[1][lane]) +
                   (partials[2][lane] + partials[3][lane]) +
                   (partials[4][lane] + partials[5][lane]) +
                   (partials[6][lane] + partials[7][lane]);
    if (p.divisor > 0.0f) {
      total /= p.divisor;
    }
    col_store4(out + static_cast<uint64_t>(split) * static_cast<uint64_t>(p.cols) + col4,
               total);
  }
}

#define REGISTER_COL_SUM_VEC4(DTYPE)                                       \
  template [[host_name("colsum_vec4_" #DTYPE)]] kernel void                \
  col_sum_vec4_inner<DTYPE, DTYPE, false>(device DTYPE * out [[buffer(0)]], \
                                   device const DTYPE * src [[buffer(1)]], \
                                   constant ColReduceParams & p [[buffer(2)]], \
                                   uint2 tgid [[threadgroup_position_in_grid]], \
                                   uint lane [[thread_index_in_simdgroup]], \
                                   uint sg [[simdgroup_index_in_threadgroup]]); \
  template [[host_name("colsum_vec4_part_" #DTYPE)]] kernel void           \
  col_sum_vec4_inner<DTYPE, float, true>(device float * out [[buffer(0)]], \
                                   device const DTYPE * src [[buffer(1)]], \
                                   constant ColReduceParams & p [[buffer(2)]], \
                                   uint2 tgid [[threadgroup_position_in_grid]], \
                                   uint lane [[thread_index_in_simdgroup]], \
                                   uint sg [[simdgroup_index_in_threadgroup]]);

#define REGISTER_COL_SUM_VEC4_F32_TO(DTYPE)                                \
  template [[host_name("colsum_vec4_f32_to_" #DTYPE)]] kernel void         \
  col_sum_vec4_inner<float, DTYPE, false>(device DTYPE * out [[buffer(0)]], \
                                   device const float * src [[buffer(1)]], \
                                   constant ColReduceParams & p [[buffer(2)]], \
                                   uint2 tgid [[threadgroup_position_in_grid]], \
                                   uint lane [[thread_index_in_simdgroup]], \
                                   uint sg [[simdgroup_index_in_threadgroup]]);

REGISTER_COL_SUM_VEC4(float)
REGISTER_COL_SUM_VEC4(half)
REGISTER_COL_SUM_VEC4(bfloat)
REGISTER_COL_SUM_VEC4_F32_TO(half)
REGISTER_COL_SUM_VEC4_F32_TO(bfloat)

// ---------------------------------------------------------------------------
// Two-stage parallel vectorized argmax / argmin along the last axis for
// long rows (e.g. greedy LLM decode argmax(1, 151936)).
// Stage 1 splits each row across up to 128 threadgroups (256 threads/TG)
// using 4-wide loads when cols % 4 == 0; Stage 2 folds <= 128 (val, idx)
// partials in 1 threadgroup with exact smallest-index tie-breaking and NaN
// semantics matching arg_max_f / arg_min_f.
// ---------------------------------------------------------------------------

struct ArgSplitParams {
  uint32_t rows;
  uint32_t cols;
  uint32_t num_chunks;
  uint32_t chunk_span;
};

template <typename Op>
inline void update_extremum(float cand,
                            uint32_t idx,
                            thread float& held,
                            thread uint32_t& held_index) {
  if (held_index == 0xFFFFFFFFu || Op::replace(cand, held)) {
    held = cand;
    held_index = idx;
  }
}

template <typename Op, typename T>
[[kernel, max_total_threads_per_threadgroup(256)]]
void arg_split_part_inner(device float* part_val [[buffer(0)]],
                          device uint32_t* part_idx [[buffer(1)]],
                          device const T* src [[buffer(2)]],
                          constant ArgSplitParams& p [[buffer(3)]],
                          uint2 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint chunk = tgid.x;
  const uint row = tgid.y;
  if (row >= p.rows || chunk >= p.num_chunks) {
    return;
  }
  const uint c_start = chunk * p.chunk_span;
  const uint c_end = min(c_start + p.chunk_span, p.cols);
  device const T* row_ptr = src + static_cast<uint64_t>(row) * static_cast<uint64_t>(p.cols);

  float held = Op::identity();
  uint32_t held_index = 0xFFFFFFFFu;

  if ((p.cols & 3u) == 0u) {
    for (uint i = c_start + tid * 4u; i < c_end; i += 256u * 4u) {
      const float4 v = col_load4(row_ptr + i);
      update_extremum<Op>(v.x, i + 0u, held, held_index);
      update_extremum<Op>(v.y, i + 1u, held, held_index);
      update_extremum<Op>(v.z, i + 2u, held, held_index);
      update_extremum<Op>(v.w, i + 3u, held, held_index);
    }
  } else {
    for (uint i = c_start + tid; i < c_end; i += 256u) {
      update_extremum<Op>(static_cast<float>(row_ptr[i]), i, held, held_index);
    }
  }

  const ExtremumF sg_best = fold_row<Op>(held, held_index);
  threadgroup float s_val[8];
  threadgroup uint32_t s_idx[8];
  if (lane == 0u) {
    s_val[sg] = sg_best.value;
    s_idx[sg] = sg_best.index;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float v = (lane < 8u) ? s_val[lane] : Op::identity();
    uint32_t idx = (lane < 8u) ? s_idx[lane] : 0xFFFFFFFFu;
    fold_pair<Op>(v, idx, 1u);
    fold_pair<Op>(v, idx, 2u);
    fold_pair<Op>(v, idx, 4u);
    if (lane == 0u) {
      const uint64_t out_off =
          static_cast<uint64_t>(row) * static_cast<uint64_t>(p.num_chunks) +
          static_cast<uint64_t>(chunk);
      part_val[out_off] = v;
      part_idx[out_off] = idx;
    }
  }
}

template <typename Op>
[[kernel, max_total_threads_per_threadgroup(128)]]
void arg_split_final_inner(device long* out [[buffer(0)]],
                           device const float* part_val [[buffer(1)]],
                           device const uint32_t* part_idx [[buffer(2)]],
                           constant ArgSplitParams& p [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) {
    return;
  }
  const uint64_t base =
      static_cast<uint64_t>(row) * static_cast<uint64_t>(p.num_chunks);
  float held = Op::identity();
  uint32_t held_index = 0xFFFFFFFFu;
  if (tid < p.num_chunks) {
    held = part_val[base + tid];
    held_index = part_idx[base + tid];
  }

  const ExtremumF sg_best = fold_row<Op>(held, held_index);
  threadgroup float s_val[4];
  threadgroup uint32_t s_idx[4];
  if (lane == 0u) {
    s_val[sg] = sg_best.value;
    s_idx[sg] = sg_best.index;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float v = (lane < 4u) ? s_val[lane] : Op::identity();
    uint32_t idx = (lane < 4u) ? s_idx[lane] : 0xFFFFFFFFu;
    fold_pair<Op>(v, idx, 1u);
    fold_pair<Op>(v, idx, 2u);
    if (lane == 0u) {
      out[row] = static_cast<long>(idx);
    }
  }
}

#define REGISTER_ARG_SPLIT_DTYPE(DTYPE)                                       \
  template [[host_name("argmax_split_part_" #DTYPE)]] kernel void             \
  arg_split_part_inner<arg_max_f, DTYPE>(                                     \
      device float * part_val [[buffer(0)]],                                  \
      device uint32_t * part_idx [[buffer(1)]],                               \
      device const DTYPE * src [[buffer(2)]],                                 \
      constant ArgSplitParams & p [[buffer(3)]],                              \
      uint2 tgid [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_index_in_threadgroup]],                               \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]]);                            \
  template [[host_name("argmin_split_part_" #DTYPE)]] kernel void             \
  arg_split_part_inner<arg_min_f, DTYPE>(                                     \
      device float * part_val [[buffer(0)]],                                  \
      device uint32_t * part_idx [[buffer(1)]],                               \
      device const DTYPE * src [[buffer(2)]],                                 \
      constant ArgSplitParams & p [[buffer(3)]],                              \
      uint2 tgid [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_index_in_threadgroup]],                               \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]]);

REGISTER_ARG_SPLIT_DTYPE(float)
REGISTER_ARG_SPLIT_DTYPE(half)
REGISTER_ARG_SPLIT_DTYPE(bfloat)

template [[host_name("argmax_split_final")]] kernel void
arg_split_final_inner<arg_max_f>(
    device long* out [[buffer(0)]],
    device const float* part_val [[buffer(1)]],
    device const uint32_t* part_idx [[buffer(2)]],
    constant ArgSplitParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]);

template [[host_name("argmin_split_final")]] kernel void
arg_split_final_inner<arg_min_f>(
    device long* out [[buffer(0)]],
    device const float* part_val [[buffer(1)]],
    device const uint32_t* part_idx [[buffer(2)]],
    constant ArgSplitParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]);

// ---------------------------------------------------------------------------
// hash_tensor XOR reduction (widens floats to exact IEEE-754 double bits)
// ---------------------------------------------------------------------------

inline ulong hash_f32_to_f64_bits(float x) {
  const uint u = as_type<uint>(x);
  const ulong sign = static_cast<ulong>(u >> 31u) << 63ul;
  const uint exp = (u >> 23u) & 0xFFu;
  const uint frac = u & 0x7FFFFFu;
  if (exp == 0u) {
    if (frac == 0u) {
      return sign;
    }
    const uint shift = clz(frac) - 8u;
    const uint norm_frac = (frac << shift) & 0x7FFFFFu;
    const ulong dexp = static_cast<ulong>(1023u - 126u - shift);
    return sign | (dexp << 52ul) | (static_cast<ulong>(norm_frac) << 29ul);
  }
  if (exp == 0xFFu) {
    if (frac == 0u) {
      return sign | (0x7FFul << 52ul);
    }
    return sign | (0x7FFul << 52ul) | (1ul << 51ul) |
           (static_cast<ulong>(frac) << 29ul);
  }
  const ulong dexp = static_cast<ulong>(exp) + 896ul;
  return sign | (dexp << 52ul) | (static_cast<ulong>(frac) << 29ul);
}

inline ulong hash_elem_u64(float v) { return hash_f32_to_f64_bits(v); }
inline ulong hash_elem_u64(half v) { return hash_f32_to_f64_bits(static_cast<float>(v)); }
inline ulong hash_elem_u64(bfloat v) { return hash_f32_to_f64_bits(static_cast<float>(v)); }
inline ulong hash_elem_u64(bool v) { return v ? 1ul : 0ul; }
inline ulong hash_elem_u64(uchar v) { return static_cast<ulong>(v); }
inline ulong hash_elem_u64(char v) { return static_cast<ulong>(static_cast<long>(v)); }
inline ulong hash_elem_u64(short v) { return static_cast<ulong>(static_cast<long>(v)); }
inline ulong hash_elem_u64(int v) { return static_cast<ulong>(static_cast<long>(v)); }
inline ulong hash_elem_u64(long v) { return static_cast<ulong>(v); }

struct HashReduceParams {
  uint rows;
  uint cols;
};

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]]
void hash_tensor_xor_rows(device ulong* out [[buffer(0)]],
                          device const T* src [[buffer(1)]],
                          constant HashReduceParams& p [[buffer(2)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) {
    return;
  }
  device const T* row_ptr = src + static_cast<ulong>(row) * static_cast<ulong>(p.cols);
  ulong acc = 0ul;
  for (uint i = tid; i < p.cols; i += 256u) {
    acc ^= hash_elem_u64(row_ptr[i]);
  }
  // SIMDgroup XOR reduction across 32 lanes via uint2 shuffles.
  uint2 bits = as_type<uint2>(acc);
  for (ushort delta = 16u; delta >= 1u; delta >>= 1u) {
    bits ^= simd_shuffle_xor(bits, delta);
  }
  threadgroup ulong s_xor[8];
  if (lane == 0u) {
    s_xor[sg] = as_type<ulong>(bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    ulong v = (lane < 8u) ? s_xor[lane] : 0ul;
    uint2 vbits = as_type<uint2>(v);
    vbits ^= simd_shuffle_xor(vbits, 4u);
    vbits ^= simd_shuffle_xor(vbits, 2u);
    vbits ^= simd_shuffle_xor(vbits, 1u);
    if (lane == 0u) {
      out[row] = as_type<ulong>(vbits);
    }
  }
}

#define REGISTER_HASH_XOR(DTYPE)                                               \
  template [[host_name("hash_tensor_xor_" #DTYPE)]] kernel void                \
  hash_tensor_xor_rows<DTYPE>(                                                 \
      device ulong * out [[buffer(0)]],                                        \
      device const DTYPE * src [[buffer(1)]],                                  \
      constant HashReduceParams & p [[buffer(2)]],                             \
      uint row [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]);

REGISTER_HASH_XOR(float)
REGISTER_HASH_XOR(half)
REGISTER_HASH_XOR(bfloat)
REGISTER_HASH_XOR(long)
REGISTER_HASH_XOR(int)
REGISTER_HASH_XOR(short)
REGISTER_HASH_XOR(char)
REGISTER_HASH_XOR(uchar)
REGISTER_HASH_XOR(bool)

// ---------------------------------------------------------------------------
// Extended loss kernels: KL div, L1 backward, MultiMargin, MultiLabelMargin,
// and state-parallel GPU CTC forward + backward
// ---------------------------------------------------------------------------

struct RowLossElemParams {
  uint numel;
  uint flags;
  float p0;
  float p1;
};

template <typename T>
kernel void kl_div_elem_fwd(device T* out [[buffer(0)]],
                            device const T* inp [[buffer(1)]],
                            device const T* tgt [[buffer(2)]],
                            constant RowLossElemParams& p [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
  const uint first = tid * 4u;
  const bool log_target = (p.flags & 1u) != 0u;
  for (uint i = first; i < min(first + 4u, p.numel); ++i) {
    const float x = static_cast<float>(inp[i]);
    const float t = static_cast<float>(tgt[i]);
    float r;
    if (log_target) {
      r = ::metal::precise::exp(t) * (t - x);
    } else {
      r = (t > 0.0f) ? (t * (::metal::precise::log(t) - x))
                     : ((t == 0.0f) ? 0.0f : (t * (NAN - x)));
    }
    out[i] = static_cast<T>(r);
  }
}

template <typename T>
kernel void kl_div_elem_bwd(device T* out [[buffer(0)]],
                            device const T* grad_out [[buffer(1)]],
                            device const T* tgt [[buffer(2)]],
                            constant RowLossElemParams& p [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
  const uint first = tid * 4u;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const bool log_target = (p.flags & 2u) != 0u;
  const float norm = p.p0;
  const float g0 = scalar_g ? (norm * static_cast<float>(grad_out[0])) : 0.0f;
  for (uint i = first; i < min(first + 4u, p.numel); ++i) {
    const float t = static_cast<float>(tgt[i]);
    const float coeff = scalar_g ? g0 : (norm * static_cast<float>(grad_out[i]));
    float d;
    if (log_target) {
      d = -::metal::precise::exp(t);
    } else {
      d = (t != 0.0f) ? (-t) : 0.0f;
    }
    out[i] = static_cast<T>(d * coeff);
  }
}

template <typename T>
kernel void l1_elem_bwd(device T* out [[buffer(0)]],
                        device const T* grad_out [[buffer(1)]],
                        device const T* inp [[buffer(2)]],
                        device const T* tgt [[buffer(3)]],
                        constant RowLossElemParams& p [[buffer(4)]],
                        uint tid [[thread_position_in_grid]]) {
  const uint first = tid * 4u;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const float norm = p.p0;
  const float g0 = scalar_g ? (norm * static_cast<float>(grad_out[0])) : 0.0f;
  for (uint i = first; i < min(first + 4u, p.numel); ++i) {
    const float d = static_cast<float>(inp[i]) - static_cast<float>(tgt[i]);
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float coeff = scalar_g ? g0 : (norm * static_cast<float>(grad_out[i]));
    out[i] = static_cast<T>(sgn * coeff);
  }
}

struct MultiMarginParams {
  uint nframe;
  uint dim;
  uint p_order;
  uint flags;  // bit 0: has_weight, bit 1: scalar_grad
  float margin;
  float scale;
};

template <typename T>
kernel void multi_margin_fwd(device T* out [[buffer(0)]],
                             device const T* inp [[buffer(1)]],
                             device const long* tgt [[buffer(2)]],
                             device const T* weight [[buffer(3)]],
                             constant MultiMarginParams& p [[buffer(4)]],
                             uint t [[thread_position_in_grid]]) {
  if (t >= p.nframe) {
    return;
  }
  const long idx = tgt[t];
  if (idx < 0L || idx >= static_cast<long>(p.dim)) {
    out[t] = static_cast<T>(NAN);
    return;
  }
  const bool has_w = (p.flags & 1u) != 0u;
  const float w = has_w ? static_cast<float>(weight[idx]) : 1.0f;
  device const T* row = inp + static_cast<ulong>(t) * static_cast<ulong>(p.dim);
  const float x_y = static_cast<float>(row[idx]);
  float sum = 0.0f;
  for (uint d = 0u; d < p.dim; ++d) {
    if (static_cast<long>(d) == idx) {
      continue;
    }
    const float z = p.margin - x_y + static_cast<float>(row[d]);
    if (z > 0.0f) {
      float h = (p.p_order == 1u) ? z : (z * z);
      sum += h * w;
    }
  }
  out[t] = static_cast<T>(sum / static_cast<float>(p.dim));
}

template <typename T>
kernel void multi_margin_bwd(device T* grad_in [[buffer(0)]],
                             device const T* grad_out [[buffer(1)]],
                             device const T* inp [[buffer(2)]],
                             device const long* tgt [[buffer(3)]],
                             device const T* weight [[buffer(4)]],
                             constant MultiMarginParams& p [[buffer(5)]],
                             uint t [[thread_position_in_grid]]) {
  if (t >= p.nframe) {
    return;
  }
  const long idx = tgt[t];
  const bool has_w = (p.flags & 1u) != 0u;
  const bool scalar_g = (p.flags & 2u) != 0u;
  const float go = static_cast<float>(scalar_g ? grad_out[0] : grad_out[t]);
  device const T* row = inp + static_cast<ulong>(t) * static_cast<ulong>(p.dim);
  device T* grow = grad_in + static_cast<ulong>(t) * static_cast<ulong>(p.dim);
  if (idx < 0L || idx >= static_cast<long>(p.dim)) {
    for (uint d = 0u; d < p.dim; ++d) {
      grow[d] = static_cast<T>(0.0f);
    }
    return;
  }
  const float w = has_w ? static_cast<float>(weight[idx]) : 1.0f;
  const float x_y = static_cast<float>(row[idx]);
  float grad_y = 0.0f;
  for (uint d = 0u; d < p.dim; ++d) {
    if (static_cast<long>(d) == idx) {
      continue;
    }
    const float z = p.margin - x_y + static_cast<float>(row[d]);
    if (z > 0.0f) {
      const float h = ((p.p_order == 1u) ? p.scale : (2.0f * p.scale * z)) * w;
      grad_y -= h;
      grow[d] = static_cast<T>(h * go);
    } else {
      grow[d] = static_cast<T>(0.0f);
    }
  }
  grow[idx] = static_cast<T>(grad_y * go);
}

struct MultiLabelMarginParams {
  uint nframe;
  uint dim;
  uint flags;  // bit 0: scalar_grad
  float scale;
};

template <typename T>
kernel void multilabel_margin_fwd(device T* out [[buffer(0)]],
                                  device T* is_target [[buffer(1)]],
                                  device const T* inp [[buffer(2)]],
                                  device const long* tgt [[buffer(3)]],
                                  constant MultiLabelMarginParams& p [[buffer(4)]],
                                  uint t [[thread_position_in_grid]]) {
  if (t >= p.nframe) {
    return;
  }
  const ulong off = static_cast<ulong>(t) * static_cast<ulong>(p.dim);
  device const T* row_in = inp + off;
  device const long* row_tg = tgt + off;
  device T* row_is = is_target + off;
  for (uint d = 0u; d < p.dim; ++d) {
    row_is[d] = static_cast<T>(0.0f);
  }
  for (uint dt = 0u; dt < p.dim; ++dt) {
    const long idx = row_tg[dt];
    if (idx < 0L) {
      break;
    }
    if (idx < static_cast<long>(p.dim)) {
      row_is[idx] = static_cast<T>(1.0f);
    }
  }
  float sum = 0.0f;
  for (uint dt = 0u; dt < p.dim; ++dt) {
    const long idx = row_tg[dt];
    if (idx < 0L) {
      break;
    }
    if (idx >= static_cast<long>(p.dim)) {
      continue;
    }
    const float x_t = static_cast<float>(row_in[idx]);
    for (uint d = 0u; d < p.dim; ++d) {
      if (static_cast<float>(row_is[d]) == 0.0f) {
        const float z = 1.0f - x_t + static_cast<float>(row_in[d]);
        if (z > 0.0f) {
          sum += z;
        }
      }
    }
  }
  out[t] = static_cast<T>(sum / static_cast<float>(p.dim));
}

template <typename T>
kernel void multilabel_margin_bwd(device T* grad_in [[buffer(0)]],
                                  device const T* grad_out [[buffer(1)]],
                                  device const T* inp [[buffer(2)]],
                                  device const long* tgt [[buffer(3)]],
                                  device const T* is_target [[buffer(4)]],
                                  constant MultiLabelMarginParams& p [[buffer(5)]],
                                  uint t [[thread_position_in_grid]]) {
  if (t >= p.nframe) {
    return;
  }
  const ulong off = static_cast<ulong>(t) * static_cast<ulong>(p.dim);
  device const T* row_in = inp + off;
  device const long* row_tg = tgt + off;
  device const T* row_is = is_target + off;
  device T* row_gi = grad_in + off;
  const bool scalar_g = (p.flags & 1u) != 0u;
  const float go = static_cast<float>(scalar_g ? grad_out[0] : grad_out[t]);
  const float step = p.scale * go;
  for (uint d = 0u; d < p.dim; ++d) {
    row_gi[d] = static_cast<T>(0.0f);
  }
  for (uint dt = 0u; dt < p.dim; ++dt) {
    const long idx = row_tg[dt];
    if (idx < 0L) {
      break;
    }
    if (idx >= static_cast<long>(p.dim)) {
      continue;
    }
    const float x_t = static_cast<float>(row_in[idx]);
    float acc_t = static_cast<float>(row_gi[idx]);
    for (uint d = 0u; d < p.dim; ++d) {
      if (static_cast<float>(row_is[d]) == 0.0f) {
        const float z = 1.0f - x_t + static_cast<float>(row_in[d]);
        if (z > 0.0f) {
          acc_t -= step;
          row_gi[d] = static_cast<T>(static_cast<float>(row_gi[d]) + step);
        }
      }
    }
    row_gi[idx] = static_cast<T>(acc_t);
  }
}

// State-parallel GPU CTC forward (alpha) and backward (beta + collect).
struct CtcLossParams {
  uint max_input_len;
  uint batch_size;
  uint num_labels;
  uint max_target_len;
  uint blank;
  uint target_stride;
  uint grad_stride;
  uint flags;  // bit 0: zero_infinity
};

inline uint ctc_target_prime(device const long* targets,
                             long batch_offset,
                             uint target_stride,
                             uint s,
                             uint blank) {
  return ((s & 1u) == 0u)
             ? blank
             : static_cast<uint>(
                   targets[batch_offset + static_cast<long>(s >> 1u) *
                                              static_cast<long>(target_stride)]);
}

inline bool ctc_is_neg_inf(float x) {
  return as_type<uint>(x) == 0xFF800000u;
}
inline bool ctc_is_pos_inf(float x) {
  return as_type<uint>(x) == 0x7F800000u;
}
inline bool ctc_is_finite(float x) {
  return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}
inline float ctc_neg_inf() {
  return as_type<float>(0xFF800000u);
}
inline float ctc_pos_inf() {
  return as_type<float>(0x7F800000u);
}

inline float ctc_logsumexp3(float a, float b, float c) {
  const bool va = !ctc_is_neg_inf(a);
  const bool vb = !ctc_is_neg_inf(b);
  const bool vc = !ctc_is_neg_inf(c);
  if (!va && !vb && !vc) {
    return ctc_neg_inf();
  }
  float m = va ? a : (vb ? b : c);
  if (vb && b > m) m = b;
  if (vc && c > m) m = c;
  float sum = 0.0f;
  if (va) sum += (a == m) ? 1.0f : ::metal::precise::exp(a - m);
  if (vb) sum += (b == m) ? 1.0f : ::metal::precise::exp(b - m);
  if (vc) sum += (c == m) ? 1.0f : ::metal::precise::exp(c - m);
  return (sum == 1.0f) ? m : (::metal::precise::log(sum) + m);
}

inline float ctc_logsumexp2(float a, float b) {
  const bool va = !ctc_is_neg_inf(a);
  const bool vb = !ctc_is_neg_inf(b);
  if (!va && !vb) {
    return ctc_neg_inf();
  }
  const float m = (va && vb) ? ((a > b) ? a : b) : (va ? a : b);
  float sum = 0.0f;
  if (va) sum += (a == m) ? 1.0f : ::metal::precise::exp(a - m);
  if (vb) sum += (b == m) ? 1.0f : ::metal::precise::exp(b - m);
  return (sum == 1.0f) ? m : (::metal::precise::log(sum) + m);
}

template <typename T>
kernel void ctc_loss_alpha(device float* log_alpha [[buffer(0)]],
                           device T* nll_out [[buffer(1)]],
                           device float* nll_acc_out [[buffer(2)]],
                           device const T* log_probs [[buffer(3)]],
                           device const long* input_lengths [[buffer(4)]],
                           device const long* targets [[buffer(5)]],
                           device const long* target_offsets [[buffer(6)]],
                           device const long* target_lengths [[buffer(7)]],
                           constant CtcLossParams& p [[buffer(8)]],
                           uint b [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tptg [[threads_per_threadgroup]]) {
  if (b >= p.batch_size) {
    return;
  }
  const uint il = static_cast<uint>(input_lengths[b]);
  const uint tl = static_cast<uint>(target_lengths[b]);
  const long tgt_off = target_offsets[b];
  const uint states = 2u * p.max_target_len + 1u;
  const uint active_states = 2u * tl + 1u;
  const ulong alpha_base =
      static_cast<ulong>(b) * static_cast<ulong>(p.max_input_len) *
      static_cast<ulong>(states);
  const float ninf = ctc_neg_inf();
  threadgroup float sh_row[2][1024];

  if (states <= 1024u) {
    for (uint s = tid; s < states; s += tptg) {
      float val = ninf;
      if (il > 0u && s == 0u) {
        val = static_cast<float>(
            log_probs[static_cast<ulong>(b) * p.num_labels + p.blank]);
      } else if (il > 0u && s == 1u && tl > 0u) {
        const uint ch = ctc_target_prime(targets, tgt_off, p.target_stride, 1u,
                                         p.blank);
        val = static_cast<float>(
            log_probs[static_cast<ulong>(b) * p.num_labels + ch]);
      }
      sh_row[0][s] = val;
      log_alpha[alpha_base + s] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 1u; t < p.max_input_len; ++t) {
      const uint prev_buf = (t - 1u) & 1u;
      const uint cur_buf = t & 1u;
      for (uint s = tid; s < states; s += tptg) {
        float out_v = ninf;
        if (t < il && s < active_states) {
          const uint cur_ch = (tl > 0u)
                                  ? ctc_target_prime(targets, tgt_off,
                                                     p.target_stride, s, p.blank)
                                  : p.blank;
          const bool have_three =
              (tl > 0u) && (s > 1u) &&
              (ctc_target_prime(targets, tgt_off, p.target_stride, s - 2u,
                                p.blank) != cur_ch);
          const float la1 = sh_row[prev_buf][s];
          const float la2 = (s > 0u) ? sh_row[prev_buf][s - 1u] : ninf;
          const float la3 = have_three ? sh_row[prev_buf][s - 2u] : ninf;
          const float lse = ctc_logsumexp3(la1, la2, la3);
          const float lp = static_cast<float>(
              log_probs[(static_cast<ulong>(t) * p.batch_size + b) * p.num_labels +
                        cur_ch]);
          out_v = ctc_is_neg_inf(lse) ? (ninf + lp) : (lse + lp);
        }
        sh_row[cur_buf][s] = out_v;
        log_alpha[alpha_base + static_cast<ulong>(t) * states + s] = out_v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      float nll_val;
      if (il == 0u) {
        nll_val = (tl == 0u) ? 0.0f : ctc_pos_inf();
      } else {
        const ulong last_row = alpha_base + static_cast<ulong>(il - 1u) * states;
        const float l1 = log_alpha[last_row + 2u * tl];
        const float l2 =
            (tl > 0u) ? log_alpha[last_row + (2u * tl - 1u)] : ninf;
        nll_val = -ctc_logsumexp2(l1, l2);
      }
      nll_out[b] = static_cast<T>(nll_val);
      nll_acc_out[b] = nll_val;
    }
    return;
  }

  for (uint block_s = 0u; block_s < states; block_s += tptg) {
    const uint s = block_s + tid;
    float val = ninf;
    if (il > 0u && s == 0u) {
      val = static_cast<float>(
          log_probs[static_cast<ulong>(b) * p.num_labels + p.blank]);
    } else if (il > 0u && s == 1u && tl > 0u) {
      const uint ch = ctc_target_prime(targets, tgt_off, p.target_stride, 1u,
                                       p.blank);
      val = static_cast<float>(
          log_probs[static_cast<ulong>(b) * p.num_labels + ch]);
    }
    if (s < states) {
      log_alpha[alpha_base + s] = val;
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  for (uint block_s = 0u; block_s < states; block_s += tptg) {
    const uint s = block_s + tid;
    uint cur_ch = p.blank;
    bool have_three = false;
    if (tl > 0u && s < active_states) {
      cur_ch = ctc_target_prime(targets, tgt_off, p.target_stride, s, p.blank);
      have_three = (s > 1u) &&
                   (ctc_target_prime(targets, tgt_off, p.target_stride, s - 2u,
                                     p.blank) != cur_ch);
    }
    for (uint t = 1u; t < p.max_input_len; ++t) {
      threadgroup_barrier(mem_flags::mem_device);
      if (t < il && s < active_states) {
        const ulong prev_row = alpha_base + static_cast<ulong>(t - 1u) * states;
        const float la1 = log_alpha[prev_row + s];
        const float la2 = (s > 0u) ? log_alpha[prev_row + (s - 1u)] : ninf;
        const float la3 = have_three ? log_alpha[prev_row + (s - 2u)] : ninf;
        const float lse = ctc_logsumexp3(la1, la2, la3);
        const float lp = static_cast<float>(
            log_probs[(static_cast<ulong>(t) * p.batch_size + b) * p.num_labels +
                      cur_ch]);
        log_alpha[alpha_base + static_cast<ulong>(t) * states + s] =
            ctc_is_neg_inf(lse) ? (ninf + lp) : (lse + lp);
      } else if (s < states) {
        log_alpha[alpha_base + static_cast<ulong>(t) * states + s] = ninf;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  if (tid == 0u) {
    float nll_val;
    if (il == 0u) {
      nll_val = (tl == 0u) ? 0.0f : ctc_pos_inf();
    } else {
      const ulong last_row = alpha_base + static_cast<ulong>(il - 1u) * states;
      const float l1 = log_alpha[last_row + 2u * tl];
      const float l2 = (tl > 0u) ? log_alpha[last_row + (2u * tl - 1u)] : ninf;
      nll_val = -ctc_logsumexp2(l1, l2);
    }
    nll_out[b] = static_cast<T>(nll_val);
    nll_acc_out[b] = nll_val;
  }
}

template <typename T>
kernel void ctc_loss_beta(device float* log_beta [[buffer(0)]],
                          device const T* log_probs [[buffer(1)]],
                          device const long* input_lengths [[buffer(2)]],
                          device const long* targets [[buffer(3)]],
                          device const long* target_offsets [[buffer(4)]],
                          device const long* target_lengths [[buffer(5)]],
                          constant CtcLossParams& p [[buffer(6)]],
                          uint b [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tptg [[threads_per_threadgroup]]) {
  if (b >= p.batch_size) {
    return;
  }
  const uint il = static_cast<uint>(input_lengths[b]);
  const uint tl = static_cast<uint>(target_lengths[b]);
  const long tgt_off = target_offsets[b];
  const uint states = 2u * p.max_target_len + 1u;
  const uint active_states = 2u * tl + 1u;
  const ulong beta_base =
      static_cast<ulong>(b) * static_cast<ulong>(p.max_input_len) *
      static_cast<ulong>(states);
  const float ninf = ctc_neg_inf();
  threadgroup float sh_row[2][1024];

  if (states <= 1024u) {
    for (uint t = il; t < p.max_input_len; ++t) {
      for (uint s = tid; s < states; s += tptg) {
        log_beta[beta_base + static_cast<ulong>(t) * states + s] = ninf;
      }
    }
    if (il == 0u) {
      return;
    }
    const uint last_t = il - 1u;
    for (uint s = tid; s < states; s += tptg) {
      float val = ninf;
      if (s == 2u * tl) {
        val = static_cast<float>(
            log_probs[(static_cast<ulong>(last_t) * p.batch_size + b) *
                          p.num_labels +
                      p.blank]);
      } else if (tl > 0u && s == 2u * tl - 1u) {
        const uint ch = ctc_target_prime(targets, tgt_off, p.target_stride, s,
                                         p.blank);
        val = static_cast<float>(
            log_probs[(static_cast<ulong>(last_t) * p.batch_size + b) *
                          p.num_labels +
                      ch]);
      }
      sh_row[last_t & 1u][s] = val;
      log_beta[beta_base + static_cast<ulong>(last_t) * states + s] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = static_cast<int>(last_t) - 1; t >= 0; --t) {
      const uint tu = static_cast<uint>(t);
      const uint next_buf = (tu + 1u) & 1u;
      const uint cur_buf = tu & 1u;
      for (uint s = tid; s < states; s += tptg) {
        float out_v = ninf;
        if (s < active_states) {
          const uint cur_ch = (tl > 0u)
                                  ? ctc_target_prime(targets, tgt_off,
                                                     p.target_stride, s, p.blank)
                                  : p.blank;
          const bool have_three =
              (tl > 0u) && (s + 2u < active_states) &&
              (ctc_target_prime(targets, tgt_off, p.target_stride, s + 2u,
                                p.blank) != cur_ch);
          const float lb1 = sh_row[next_buf][s];
          const float lb2 = (s < 2u * tl) ? sh_row[next_buf][s + 1u] : ninf;
          const float lb3 = have_three ? sh_row[next_buf][s + 2u] : ninf;
          const float lse = ctc_logsumexp3(lb1, lb2, lb3);
          const float lp = static_cast<float>(
              log_probs[(static_cast<ulong>(tu) * p.batch_size + b) * p.num_labels +
                        cur_ch]);
          out_v = ctc_is_neg_inf(lse) ? (ninf + lp) : (lse + lp);
        }
        sh_row[cur_buf][s] = out_v;
        log_beta[beta_base + static_cast<ulong>(tu) * states + s] = out_v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  const int last_block =
      static_cast<int>(states - 1u - ((states - 1u) % tptg));

  for (int block_s = last_block; block_s >= 0; block_s -= static_cast<int>(tptg)) {
    const uint s = static_cast<uint>(block_s) + tid;
    float val = ninf;
    if (il > 0u && s == 2u * tl) {
      val = static_cast<float>(
          log_probs[(static_cast<ulong>(il - 1u) * p.batch_size + b) *
                        p.num_labels +
                    p.blank]);
    } else if (il > 0u && tl > 0u && s == 2u * tl - 1u) {
      const uint ch = ctc_target_prime(targets, tgt_off, p.target_stride, s,
                                       p.blank);
      val = static_cast<float>(
          log_probs[(static_cast<ulong>(il - 1u) * p.batch_size + b) *
                        p.num_labels +
                    ch]);
    }
    if (s < states) {
      const uint init_t = (il > 0u) ? (il - 1u) : 0u;
      log_beta[beta_base + static_cast<ulong>(init_t) * states + s] = val;
    }
    threadgroup_barrier(mem_flags::mem_device);

    uint cur_ch = p.blank;
    bool have_three = false;
    if (tl > 0u && s < active_states) {
      cur_ch = ctc_target_prime(targets, tgt_off, p.target_stride, s, p.blank);
      have_three = (s + 2u < active_states) &&
                   (ctc_target_prime(targets, tgt_off, p.target_stride, s + 2u,
                                     p.blank) != cur_ch);
    }

    for (int t = static_cast<int>(p.max_input_len) - 2; t >= 0; --t) {
      threadgroup_barrier(mem_flags::mem_device);
      const uint tu = static_cast<uint>(t);
      if (il > 1u && tu < il - 1u && s < active_states) {
        const ulong next_row = beta_base + static_cast<ulong>(tu + 1u) * states;
        const float lb1 = log_beta[next_row + s];
        const float lb2 = (s < 2u * tl) ? log_beta[next_row + (s + 1u)] : ninf;
        const float lb3 = have_three ? log_beta[next_row + (s + 2u)] : ninf;
        const float lse = ctc_logsumexp3(lb1, lb2, lb3);
        const float lp = static_cast<float>(
            log_probs[(static_cast<ulong>(tu) * p.batch_size + b) * p.num_labels +
                      cur_ch]);
        log_beta[beta_base + static_cast<ulong>(tu) * states + s] =
            ctc_is_neg_inf(lse) ? (ninf + lp) : (lse + lp);
      } else if (s < states && (s >= active_states || tu >= il)) {
        log_beta[beta_base + static_cast<ulong>(tu) * states + s] = ninf;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}

template <typename T>
kernel void ctc_loss_collect(device T* grad_out_buf [[buffer(0)]],
                             device float* grad_ws [[buffer(1)]],
                             device const T* grad_in [[buffer(2)]],
                             device const float* log_alpha [[buffer(3)]],
                             device const float* log_beta [[buffer(4)]],
                             device const T* log_probs [[buffer(5)]],
                             device const long* input_lengths [[buffer(6)]],
                             device const long* targets [[buffer(7)]],
                             device const long* target_offsets [[buffer(8)]],
                             device const long* target_lengths [[buffer(9)]],
                             device const float* nll_acc [[buffer(10)]],
                             device const T* nll_orig [[buffer(11)]],
                             constant CtcLossParams& p [[buffer(12)]],
                             uint2 pos [[thread_position_in_grid]]) {
  const uint t = pos.x;
  const uint b = pos.y;
  if (t >= p.max_input_len || b >= p.batch_size) {
    return;
  }
  const uint il = static_cast<uint>(input_lengths[b]);
  const uint tl = static_cast<uint>(target_lengths[b]);
  const long tgt_off = target_offsets[b];
  const uint states = 2u * p.max_target_len + 1u;
  const ulong lp_off =
      (static_cast<ulong>(t) * p.batch_size + b) * p.num_labels;
  const ulong ab_off =
      (static_cast<ulong>(b) * p.max_input_len + t) * states;
  const float ninf = ctc_neg_inf();

  for (uint c = 0u; c < p.num_labels; ++c) {
    grad_ws[lp_off + c] = ninf;
  }
  if (t < il) {
    for (uint s = 0u; s < 2u * tl + 1u; ++s) {
      const uint label =
          ctc_target_prime(targets, tgt_off, p.target_stride, s, p.blank);
      const float la = log_alpha[ab_off + s];
      const float lb = log_beta[ab_off + s];
      if (ctc_is_neg_inf(la) || ctc_is_neg_inf(lb)) {
        continue;
      }
      const float lab = la + lb;
      const float cur = grad_ws[lp_off + label];
      grad_ws[lp_off + label] = ctc_logsumexp2(cur, lab);
    }
  }

  const bool zero_inf = (p.flags & 1u) != 0u;
  const float nll = nll_acc[b];
  const bool nll_is_inf =
      ctc_is_pos_inf(nll) || ctc_is_pos_inf(static_cast<float>(nll_orig[b]));
  const float grad_scale =
      static_cast<float>(grad_in[static_cast<ulong>(b) * p.grad_stride]);
  const bool active = (t < il) && (!zero_inf || !nll_is_inf);
  const bool nll_finite = ctc_is_finite(nll);

  for (uint c = 0u; c < p.num_labels; ++c) {
    if (!active) {
      grad_out_buf[lp_off + c] = static_cast<T>(0.0f);
      continue;
    }
    const float col = grad_ws[lp_off + c];
    const float lp = static_cast<float>(log_probs[lp_off + c]);
    float res;
    if (ctc_is_neg_inf(col) && nll_finite && !ctc_is_neg_inf(lp)) {
      res = ::metal::precise::exp(lp) * grad_scale;
    } else {
      res = (::metal::precise::exp(lp) -
             ::metal::precise::exp(col + nll - lp)) *
            grad_scale;
    }
    grad_out_buf[lp_off + c] = static_cast<T>(res);
  }
}

#define REGISTER_EXT_LOSS_DTYPE(DTYPE)                                         \
  template [[host_name("kl_div_elem_fwd_" #DTYPE)]] kernel void                \
  kl_div_elem_fwd<DTYPE>(device DTYPE*, device const DTYPE*,                   \
                         device const DTYPE*, constant RowLossElemParams&,     \
                         uint);                                                \
  template [[host_name("kl_div_elem_bwd_" #DTYPE)]] kernel void                \
  kl_div_elem_bwd<DTYPE>(device DTYPE*, device const DTYPE*,                   \
                         device const DTYPE*, constant RowLossElemParams&,     \
                         uint);                                                \
  template [[host_name("l1_elem_bwd_" #DTYPE)]] kernel void                    \
  l1_elem_bwd<DTYPE>(device DTYPE*, device const DTYPE*, device const DTYPE*,  \
                     device const DTYPE*, constant RowLossElemParams&, uint);  \
  template [[host_name("multi_margin_fwd_" #DTYPE)]] kernel void               \
  multi_margin_fwd<DTYPE>(device DTYPE*, device const DTYPE*,                  \
                          device const long*, device const DTYPE*,             \
                          constant MultiMarginParams&, uint);                  \
  template [[host_name("multi_margin_bwd_" #DTYPE)]] kernel void               \
  multi_margin_bwd<DTYPE>(device DTYPE*, device const DTYPE*,                  \
                          device const DTYPE*, device const long*,             \
                          device const DTYPE*, constant MultiMarginParams&,    \
                          uint);                                               \
  template [[host_name("multilabel_margin_fwd_" #DTYPE)]] kernel void          \
  multilabel_margin_fwd<DTYPE>(device DTYPE*, device DTYPE*,                   \
                               device const DTYPE*, device const long*,        \
                               constant MultiLabelMarginParams&, uint);        \
  template [[host_name("multilabel_margin_bwd_" #DTYPE)]] kernel void          \
  multilabel_margin_bwd<DTYPE>(device DTYPE*, device const DTYPE*,             \
                               device const DTYPE*, device const long*,        \
                               device const DTYPE*,                            \
                               constant MultiLabelMarginParams&, uint);        \
  template [[host_name("ctc_loss_alpha_" #DTYPE)]] kernel void                 \
  ctc_loss_alpha<DTYPE>(device float*, device DTYPE*, device float*,           \
                        device const DTYPE*, device const long*,               \
                        device const long*, device const long*,                \
                        device const long*, constant CtcLossParams&, uint,     \
                        uint, uint);                                           \
  template [[host_name("ctc_loss_beta_" #DTYPE)]] kernel void                  \
  ctc_loss_beta<DTYPE>(device float*, device const DTYPE*,                     \
                       device const long*, device const long*,                 \
                       device const long*, device const long*,                 \
                       constant CtcLossParams&, uint, uint, uint);             \
  template [[host_name("ctc_loss_collect_" #DTYPE)]] kernel void               \
  ctc_loss_collect<DTYPE>(device DTYPE*, device float*, device const DTYPE*,   \
                          device const float*, device const float*,            \
                          device const DTYPE*, device const long*,             \
                          device const long*, device const long*,              \
                          device const long*, device const float*,             \
                          device const DTYPE*, constant CtcLossParams&, uint2);

REGISTER_EXT_LOSS_DTYPE(float)
REGISTER_EXT_LOSS_DTYPE(half)
REGISTER_EXT_LOSS_DTYPE(bfloat)
