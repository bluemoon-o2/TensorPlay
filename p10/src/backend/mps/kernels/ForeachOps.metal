// Batched multi-tensor (foreach) Metal compute kernels for Apple Silicon MPS.
// Supports up to 64 tensors and 256 threadgroups per launch via Metal 3+/4
// direct GPU virtual address pointer tables (`buffer.gpuAddress`) packed inline
// with `setBytes:` (<= 4096 bytes), requiring zero per-launch buffer allocation
// and zero per-tensor synchronization.

#include <metal_array>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

constexpr constant uint kForeachMaxTensors = 64u;
constexpr constant uint kForeachMaxTGs = 256u;
constexpr constant uint kForeachChunkSize = 32768u;

template <typename T>
struct ForeachArgs1 {
  metal::array<device T*, kForeachMaxTensors> a [[id(0)]];
};

template <typename T>
struct ForeachArgs2 {
  metal::array<device T*, kForeachMaxTensors> a [[id(0)]];
  metal::array<device T*, kForeachMaxTensors> b [[id(64)]];
};

template <typename T>
struct ForeachArgs3 {
  metal::array<device T*, kForeachMaxTensors> a [[id(0)]];
  metal::array<device T*, kForeachMaxTensors> b [[id(64)]];
  metal::array<device T*, kForeachMaxTensors> c [[id(128)]];
};

template <typename T>
struct ForeachArgs4 {
  metal::array<device T*, kForeachMaxTensors> a [[id(0)]];
  metal::array<device T*, kForeachMaxTensors> b [[id(64)]];
  metal::array<device T*, kForeachMaxTensors> c [[id(128)]];
  metal::array<device T*, kForeachMaxTensors> d [[id(192)]];
};

template <typename T>
struct ForeachArgs5 {
  metal::array<device T*, kForeachMaxTensors> a [[id(0)]];
  metal::array<device T*, kForeachMaxTensors> b [[id(64)]];
  metal::array<device T*, kForeachMaxTensors> c [[id(128)]];
  metal::array<device T*, kForeachMaxTensors> d [[id(192)]];
  metal::array<device T*, kForeachMaxTensors> e [[id(256)]];
};

// Exact layout shared with ForeachKernels.mm (2864 bytes, no implicit padding).
struct ForeachBatchMeta {
  uint64_t numels[kForeachMaxTensors];       // offset 0 (512 B)
  uint32_t tg_to_chunk[kForeachMaxTGs];      // offset 512 (1024 B)
  uint16_t tg_to_tensor[kForeachMaxTGs];     // offset 1536 (512 B)
  float scalars[kForeachMaxTensors];         // offset 2048 (256 B)
  float aux_scalars[kForeachMaxTensors];     // offset 2304 (256 B)
  uint32_t global_idx[kForeachMaxTensors];   // offset 2560 (256 B)
  uint64_t aligned_mask;                     // offset 2816 (8 B)
  uint32_t op_code;                          // offset 2824 (4 B)
  uint32_t flags;                            // offset 2828 (4 B)
  float param0;                              // offset 2832 (4 B)
  float param1;                              // offset 2836 (4 B)
  float param2;                              // offset 2840 (4 B)
  float param3;                              // offset 2844 (4 B)
  float param4;                              // offset 2848 (4 B)
  uint32_t tg_base_offset;                   // offset 2852 (4 B)
  int64_t scalar_stride;                     // offset 2856 (8 B)
};

// Exact layout shared with ForeachKernels.mm (520 bytes, no implicit padding).
struct ForeachReduceFinalizeMeta {
  uint32_t starts[kForeachMaxTensors];
  uint32_t ends[kForeachMaxTensors];
  uint32_t op_code;   // 0 = max, 1 = powsum
  uint32_t out_base;
};

// ---------------------------------------------------------------------------
// FP32 math helpers (faithful rounding, overflow-safe, NaN-preserving)
// ---------------------------------------------------------------------------

constant constexpr float kForeachGammaNumC[8] = {
    -1.71618513886549492534e+0f, 2.47656508055759199108e+1f,
    -3.79804256470945635098e+2f, 6.29331155312818442661e+2f,
    8.66966202790413211295e+2f,  -3.14512729688483675254e+4f,
    -3.61444134186911729807e+4f, 6.64561438202405440628e+4f};

constant constexpr float kForeachGammaDenC[8] = {
    -3.08402300119738975254e+1f, 3.15350626979604161529e+2f,
    -1.01515636749021914166e+3f, -3.10777167157231109440e+3f,
    2.25381184209801510330e+4f,  4.75584627752788110768e+3f,
    -1.34659959864969306392e+5f, -1.15132259675553483497e+5f};

constant constexpr float kForeachLgammaSeriesC[8] = {
    1.0f / 12.0f,    -1.0f / 360.0f,    1.0f / 1260.0f,     -1.0f / 1680.0f,
    1.0f / 1188.0f,  -691.0f / 360360.0f, 1.0f / 156.0f,    -3617.0f / 122400.0f};

constant constexpr float kForeachHalfLogTwoPi = 0.91893853320467274178f;
constant constexpr float kForeachLogPi = 1.14472988584940017414f;

inline float tp_foreach_erf_f(float a) {
  if (::metal::isnan(a)) {
    return a;
  }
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

inline float tp_foreach_erfc_f(float a) {
  if (::metal::isnan(a)) {
    return a;
  }
  if (::metal::isinf(a)) {
    return a > 0.0f ? 0.0f : 2.0f;
  }
  const float t = ::metal::abs(a);
  if (t > 0.927734375f) {
    const float s = a * a;
    float r = ::metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
    const float u = ::metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
    r = ::metal::fma(r, s, u);
    r = ::metal::fma(r, t, -1.06777877e-1f);
    r = ::metal::fma(r, t, -6.34846687e-1f);
    r = ::metal::fma(r, t, -1.28717512e-1f);
    r = ::metal::fma(r, t, -t);
    const float tail = ::metal::precise::exp(r);
    return a >= 0.0f ? tail : (2.0f - tail);
  }
  return 1.0f - tp_foreach_erf_f(a);
}

inline float tp_foreach_expm1_f(float a) {
  if (::metal::abs(a) < 1e-4f) {
    return ::metal::fma(0.5f * a, a, a);
  }
  return ::metal::precise::exp(a) - 1.0f;
}

inline float tp_foreach_log1p_f(float x) {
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

inline float tp_foreach_tanh_f(float z) {
  if (::metal::isnan(z)) {
    return z;
  }
  return ::metal::tanh(::metal::clamp(z, -10.0f, 10.0f));
}

inline float tp_foreach_lgamma_f(float x);

inline float tp_foreach_gamma_pos_f(float x) {
  if (x < 0.001f) {
    return 1.0f / (x * (1.0f + 0.5772156649f * x));
  }
  if (x >= 12.0f) {
    return ::metal::precise::exp(tp_foreach_lgamma_f(x));
  }
  float y = 1.0f + ::metal::fract(x);
  const float z = y - 1.0f;
  float num = 0.0f;
  float den = 1.0f;
  for (int i = 0; i < 8; ++i) {
    num = (num + kForeachGammaNumC[i]) * z;
    den = den * z + kForeachGammaDenC[i];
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

inline float tp_foreach_lgamma_f(float x) {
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
    rc = ::metal::precise::log(::metal::abs(tp_foreach_gamma_pos_f(abs_x)));
  } else {
    const float z = 1.0f / (abs_x * abs_x);
    float sum = kForeachLgammaSeriesC[7];
    for (int i = 6; i >= 0; --i) {
      sum = ::metal::fma(sum, z, kForeachLgammaSeriesC[i]);
    }
    rc = (abs_x - 0.5f) * ::metal::precise::log(abs_x) - abs_x +
         kForeachHalfLogTwoPi + (sum / abs_x);
  }
  if (x >= 0.0f) {
    return rc;
  }
  const float log_arg = abs_x * ::metal::abs(::metal::sinpi(abs_x));
  return kForeachLogPi - rc - ::metal::precise::log(log_arg);
}

inline float tp_foreach_pow_f(float x, float y) {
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
  if (x < 0.0f && ::metal::isfinite(y) && ::metal::trunc(y) == y) {
    const float mag = ::metal::precise::pow(-x, y);
    const float half_y = ::metal::abs(y) * 0.5f;
    const bool is_odd = (half_y != ::metal::trunc(half_y));
    return is_odd ? -mag : mag;
  }
  return ::metal::precise::pow(x, y);
}

inline float tp_foreach_max_nan(float a, float b) {
  if (::metal::isnan(a)) {
    return a;
  }
  if (::metal::isnan(b)) {
    return b;
  }
  return a > b ? a : b;
}

inline float tp_foreach_min_nan(float a, float b) {
  if (::metal::isnan(a)) {
    return a;
  }
  if (::metal::isnan(b)) {
    return b;
  }
  return a < b ? a : b;
}

inline float tp_foreach_lerp_f(float a, float b, float w) {
  return (::metal::abs(w) < 0.5f) ? (a + w * (b - a))
                                  : (b - (b - a) * (1.0f - w));
}

inline float tp_foreach_apply_unary(float a, uint32_t op) {
  switch (op) {
    case 0u:  // sqrt
      return ::metal::precise::sqrt(a);
    case 1u:  // rsqrt
      return 1.0f / ::metal::precise::sqrt(a);
    case 2u:  // neg
      return -1.0f * a;
    case 3u:  // abs
      return ::metal::abs(a);
    case 4u:  // sign
      return a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : a);
    case 5u:  // reciprocal
      return 1.0f / a;
    case 6u:  // acos
      return ::metal::precise::acos(a);
    case 7u:  // asin
      return ::metal::precise::asin(a);
    case 8u:  // atan
      return ::metal::precise::atan(a);
    case 9u:  // ceil
      return ::metal::ceil(a);
    case 10u:  // cos
      return ::metal::precise::cos(a);
    case 11u:  // cosh
      return ::metal::precise::cosh(a);
    case 12u:  // erf
      return tp_foreach_erf_f(a);
    case 13u:  // erfc
      return tp_foreach_erfc_f(a);
    case 14u:  // exp
      return ::metal::precise::exp(a);
    case 15u:  // expm1
      return tp_foreach_expm1_f(a);
    case 16u:  // floor
      return ::metal::floor(a);
    case 17u:  // frac
      return a - ::metal::trunc(a);
    case 18u:  // lgamma
      return tp_foreach_lgamma_f(a);
    case 19u:  // log
      return ::metal::precise::log(a);
    case 20u:  // log10
      return ::metal::precise::log10(a);
    case 21u:  // log1p
      return tp_foreach_log1p_f(a);
    case 22u:  // log2
      return ::metal::precise::log2(a);
    case 23u:  // round (half to even)
      return ::metal::rint(a);
    case 24u:  // sigmoid
      return 1.0f / (1.0f + ::metal::precise::exp(-a));
    case 25u:  // sin
      return ::metal::precise::sin(a);
    case 26u:  // sinh
      return ::metal::precise::sinh(a);
    case 27u:  // tan
      return ::metal::precise::tan(a);
    case 28u:  // tanh
      return tp_foreach_tanh_f(a);
    case 29u:  // trunc
      return ::metal::trunc(a);
    default:  // 30 = identity / clone / copy
      return a;
  }
}

inline float tp_foreach_apply_scalar(float a, float s, uint32_t op) {
  switch (op) {
    case 0u:  // add
      return a + s;
    case 1u:  // sub
      return a - s;
    case 2u:  // mul
      return a * s;
    case 3u:  // div
      return a / s;
    case 4u:  // pow(a, s)
      return tp_foreach_pow_f(a, s);
    case 5u:  // clamp_min / maximum
      return tp_foreach_max_nan(a, s);
    case 6u:  // clamp_max / minimum
      return tp_foreach_min_nan(a, s);
    case 7u:  // pow(s, a)
      return tp_foreach_pow_f(s, a);
    default:
      return a;
  }
}

inline float tp_foreach_apply_binary(float a, float b, float w, uint32_t op) {
  switch (op) {
    case 0u:  // add with alpha
      return ::metal::fma(w, b, a);
    case 1u:  // sub with alpha
      return ::metal::fma(-w, b, a);
    case 2u:  // mul
      return a * b;
    case 3u:  // div
      return a / b;
    case 4u:  // pow
      return tp_foreach_pow_f(a, b);
    case 5u:  // maximum / clamp_min
      return tp_foreach_max_nan(a, b);
    case 6u:  // minimum / clamp_max
      return tp_foreach_min_nan(a, b);
    case 7u:  // lerp
      return tp_foreach_lerp_f(a, b, w);
    default:
      return a;
  }
}

inline float tp_foreach_apply_ternary(float a,
                                      float b,
                                      float c,
                                      float s,
                                      uint32_t op) {
  switch (op) {
    case 0u:  // addcmul
      return (s == 1.0f) ? ::metal::fma(b, c, a) : ::metal::fma(s, b * c, a);
    case 1u: {  // addcdiv
      const float q = b / c;
      return (s == 1.0f) ? (a + q) : ::metal::fma(s, q, a);
    }
    case 2u:  // lerp list (c = weight tensor)
      return tp_foreach_lerp_f(a, b, c);
    default:
      return a;
  }
}

// ---------------------------------------------------------------------------
// 1. Unary & Clone/Copy Multi-Tensor Kernels
// ---------------------------------------------------------------------------

template <typename T>
kernel void tp_foreach_unary_inplace(
    constant ForeachArgs1<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* ptr = args.a[loc] + off;
  const uint32_t op = meta.op_code;
  for (uint32_t i = tid; i < len; i += tptg) {
    ptr[i] = static_cast<T>(tp_foreach_apply_unary(static_cast<float>(ptr[i]), op));
  }
}

template <typename T>
kernel void tp_foreach_unary_out(
    constant ForeachArgs2<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device const T* src = args.a[loc] + off;
  device T* dst = args.b[loc] + off;
  const uint32_t op = meta.op_code;
  if (op == 30u) {
    for (uint32_t i = tid; i < len; i += tptg) {
      dst[i] = src[i];
    }
    return;
  }
  for (uint32_t i = tid; i < len; i += tptg) {
    dst[i] = static_cast<T>(tp_foreach_apply_unary(static_cast<float>(src[i]), op));
  }
}

// Raw typed copy kernel for integer/bool multi-tensor clone & copy.
template <typename T>
kernel void tp_foreach_copy_raw(
    constant ForeachArgs2<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device const T* src = args.a[loc] + off;
  device T* dst = args.b[loc] + off;
  for (uint32_t i = tid; i < len; i += tptg) {
    dst[i] = src[i];
  }
}

// ---------------------------------------------------------------------------
// 2. Host Scalar & ScalarList Multi-Tensor Kernels
// ---------------------------------------------------------------------------

template <typename T>
kernel void tp_foreach_scalar_inplace(
    constant ForeachArgs1<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* ptr = args.a[loc] + off;
  const float s = (meta.flags != 0u) ? meta.scalars[loc] : meta.param0;
  const uint32_t op = meta.op_code;
  for (uint32_t i = tid; i < len; i += tptg) {
    ptr[i] = static_cast<T>(tp_foreach_apply_scalar(static_cast<float>(ptr[i]), s, op));
  }
}

template <typename T>
kernel void tp_foreach_scalar_out(
    constant ForeachArgs2<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device const T* src = args.a[loc] + off;
  device T* dst = args.b[loc] + off;
  const float s = (meta.flags != 0u) ? meta.scalars[loc] : meta.param0;
  const uint32_t op = meta.op_code;
  for (uint32_t i = tid; i < len; i += tptg) {
    dst[i] = static_cast<T>(tp_foreach_apply_scalar(static_cast<float>(src[i]), s, op));
  }
}

// ---------------------------------------------------------------------------
// 3. Device 0-D Scalar Tensor Multi-Tensor Kernels (zero GPU-CPU sync)
// ---------------------------------------------------------------------------

template <typename T>
kernel void tp_foreach_dev_scalar_inplace(
    constant ForeachArgs1<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    device const float* dev_scalar [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* ptr = args.a[loc] + off;
  const float raw_s = dev_scalar[0];
  const uint32_t op = meta.op_code;
  const float s = (op <= 1u) ? (meta.param0 * raw_s) : raw_s;
  for (uint32_t i = tid; i < len; i += tptg) {
    ptr[i] = static_cast<T>(tp_foreach_apply_scalar(static_cast<float>(ptr[i]), s, op));
  }
}

template <typename T>
kernel void tp_foreach_dev_scalar_out(
    constant ForeachArgs2<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    device const float* dev_scalar [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device const T* src = args.a[loc] + off;
  device T* dst = args.b[loc] + off;
  const float raw_s = dev_scalar[0];
  const uint32_t op = meta.op_code;
  const float s = (op <= 1u) ? (meta.param0 * raw_s) : raw_s;
  for (uint32_t i = tid; i < len; i += tptg) {
    dst[i] = static_cast<T>(tp_foreach_apply_scalar(static_cast<float>(src[i]), s, op));
  }
}

// ---------------------------------------------------------------------------
// 4. Binary List & Binary+Scalar/ScalarList (add/sub/mul/div/pow/min/max/lerp)
// ---------------------------------------------------------------------------

template <typename T>
kernel void tp_foreach_binary_inplace(
    constant ForeachArgs2<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* a_ptr = args.a[loc] + off;
  device const T* b_ptr = args.b[loc] + off;
  const float w = (meta.flags != 0u) ? meta.scalars[loc] : meta.param0;
  const uint32_t op = meta.op_code;
  for (uint32_t i = tid; i < len; i += tptg) {
    a_ptr[i] = static_cast<T>(tp_foreach_apply_binary(
        static_cast<float>(a_ptr[i]), static_cast<float>(b_ptr[i]), w, op));
  }
}

template <typename T>
kernel void tp_foreach_binary_out(
    constant ForeachArgs3<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device const T* a_ptr = args.a[loc] + off;
  device const T* b_ptr = args.b[loc] + off;
  device T* c_ptr = args.c[loc] + off;
  const float w = (meta.flags != 0u) ? meta.scalars[loc] : meta.param0;
  const uint32_t op = meta.op_code;
  for (uint32_t i = tid; i < len; i += tptg) {
    c_ptr[i] = static_cast<T>(tp_foreach_apply_binary(
        static_cast<float>(a_ptr[i]), static_cast<float>(b_ptr[i]), w, op));
  }
}

// ---------------------------------------------------------------------------
// 5. Ternary List (addcmul / addcdiv / lerp.List)
// ---------------------------------------------------------------------------

template <typename T>
kernel void tp_foreach_ternary_inplace(
    constant ForeachArgs3<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    device const float* dev_scalars [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* a_ptr = args.a[loc] + off;
  device const T* b_ptr = args.b[loc] + off;
  device const T* c_ptr = args.c[loc] + off;
  float s = meta.param0;
  if (meta.flags == 1u) {
    s = meta.scalars[loc];
  } else if (meta.flags == 2u) {
    const int64_t idx =
        static_cast<int64_t>(meta.global_idx[loc]) * meta.scalar_stride;
    s = dev_scalars[idx];
  }
  const uint32_t op = meta.op_code;
  for (uint32_t i = tid; i < len; i += tptg) {
    a_ptr[i] = static_cast<T>(tp_foreach_apply_ternary(
        static_cast<float>(a_ptr[i]),
        static_cast<float>(b_ptr[i]),
        static_cast<float>(c_ptr[i]),
        s,
        op));
  }
}

template <typename T>
kernel void tp_foreach_ternary_out(
    constant ForeachArgs4<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    device const float* dev_scalars [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device const T* a_ptr = args.a[loc] + off;
  device const T* b_ptr = args.b[loc] + off;
  device const T* c_ptr = args.c[loc] + off;
  device T* d_ptr = args.d[loc] + off;
  float s = meta.param0;
  if (meta.flags == 1u) {
    s = meta.scalars[loc];
  } else if (meta.flags == 2u) {
    const int64_t idx =
        static_cast<int64_t>(meta.global_idx[loc]) * meta.scalar_stride;
    s = dev_scalars[idx];
  }
  const uint32_t op = meta.op_code;
  for (uint32_t i = tid; i < len; i += tptg) {
    d_ptr[i] = static_cast<T>(tp_foreach_apply_ternary(
        static_cast<float>(a_ptr[i]),
        static_cast<float>(b_ptr[i]),
        static_cast<float>(c_ptr[i]),
        s,
        op));
  }
}

// ---------------------------------------------------------------------------
// 6. Multi-Tensor Reductions (_foreach_max & _foreach_powsum)
// ---------------------------------------------------------------------------

inline float tp_foreach_block_sum(float val,
                                  uint lane,
                                  uint sg_id,
                                  uint num_sgs,
                                  threadgroup float* shared) {
  const float sg_val = ::metal::simd_sum(val);
  if (lane == 0u) {
    shared[sg_id] = sg_val;
  }
  ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (sg_id == 0u) {
    const float v = (lane < num_sgs) ? shared[lane] : 0.0f;
    total = ::metal::simd_sum(v);
  }
  return total;
}

inline float tp_foreach_block_max_nan(float val,
                                      uint lane,
                                      uint sg_id,
                                      uint num_sgs,
                                      threadgroup float* shared) {
  const float qnan = as_type<float>(0x7fc00000u);
  const bool sg_nan = ::metal::simd_any(::metal::isnan(val));
  const float sg_val = sg_nan ? qnan : ::metal::simd_max(val);
  if (lane == 0u) {
    shared[sg_id] = sg_val;
  }
  ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
  float total = -INFINITY;
  if (sg_id == 0u) {
    const float v = (lane < num_sgs) ? shared[lane] : -INFINITY;
    const bool any_nan = ::metal::simd_any(::metal::isnan(v));
    total = any_nan ? qnan : ::metal::simd_max(v);
  }
  return total;
}

template <typename T>
kernel void tp_foreach_reduce_partials(
    constant ForeachArgs1<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    device float* partials [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float shared[32];
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device const T* ptr = args.a[loc] + off;

  if (meta.op_code == 0u) {
    // _foreach_max (NaN-propagating)
    float acc = -INFINITY;
    bool has_nan = false;
    for (uint32_t i = tid; i < len; i += tptg) {
      const float v = static_cast<float>(ptr[i]);
      if (::metal::isnan(v)) {
        has_nan = true;
      } else if (v > acc) {
        acc = v;
      }
    }
    if (has_nan) {
      acc = as_type<float>(0x7fc00000u);
    }
    const float total =
        tp_foreach_block_max_nan(acc, lane, sg_id, num_sgs, shared);
    if (tid == 0u) {
      partials[meta.tg_base_offset + tgid] = total;
    }
    return;
  }

  // _foreach_powsum: sum(|x|^ord)
  float acc = 0.0f;
  if (meta.flags == 0u) {
    // ord == 2
    for (uint32_t i = tid; i < len; i += tptg) {
      const float v = static_cast<float>(ptr[i]);
      acc = ::metal::fma(v, v, acc);
    }
  } else if (meta.flags == 1u) {
    // ord == 1
    for (uint32_t i = tid; i < len; i += tptg) {
      acc += ::metal::abs(static_cast<float>(ptr[i]));
    }
  } else if (meta.flags == 2u) {
    // ord == 0: pow(|x|, 0) == 1.0 for every element (including 0 and NaN)
    for (uint32_t i = tid; i < len; i += tptg) {
      acc += 1.0f;
    }
  } else {
    const float p = meta.param0;
    for (uint32_t i = tid; i < len; i += tptg) {
      acc += tp_foreach_pow_f(::metal::abs(static_cast<float>(ptr[i])), p);
    }
  }
  const float total = tp_foreach_block_sum(acc, lane, sg_id, num_sgs, shared);
  if (tid == 0u) {
    partials[meta.tg_base_offset + tgid] = total;
  }
}

template <typename T>
kernel void tp_foreach_reduce_finalize(
    device const float* partials [[buffer(0)]],
    device T* out_flat [[buffer(1)]],
    constant ForeachReduceFinalizeMeta& meta [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float shared[32];
  const uint32_t s = meta.starts[tgid];
  const uint32_t e = meta.ends[tgid];
  if (meta.op_code == 0u) {
    float acc = -INFINITY;
    bool has_nan = false;
    for (uint32_t i = s + tid; i < e; i += tptg) {
      const float v = partials[i];
      if (::metal::isnan(v)) {
        has_nan = true;
      } else if (v > acc) {
        acc = v;
      }
    }
    if (has_nan) {
      acc = as_type<float>(0x7fc00000u);
    }
    const float total =
        tp_foreach_block_max_nan(acc, lane, sg_id, num_sgs, shared);
    if (tid == 0u) {
      out_flat[meta.out_base + tgid] = static_cast<T>(total);
    }
    return;
  }
  float acc = 0.0f;
  for (uint32_t i = s + tid; i < e; i += tptg) {
    acc += partials[i];
  }
  const float total = tp_foreach_block_sum(acc, lane, sg_id, num_sgs, shared);
  if (tid == 0u) {
    out_flat[meta.out_base + tgid] = static_cast<T>(total);
  }
}

// ---------------------------------------------------------------------------
// 7. Multi-Tensor Optimizer Kernels (_foreach_sgd & _foreach_adam)
// ---------------------------------------------------------------------------

template <typename T>
kernel void tp_foreach_opt_sgd(
    constant ForeachArgs2<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* param = args.a[loc] + off;
  device const T* grad = args.b[loc] + off;
  const float lr = meta.param0;
  const float wd = meta.param3;
  for (uint32_t i = tid; i < len; i += tptg) {
    const float p = static_cast<float>(param[i]);
    float g = static_cast<float>(grad[i]);
    if (wd != 0.0f) {
      g = ::metal::fma(wd, p, g);
    }
    param[i] = static_cast<T>(p - lr * g);
  }
}

template <typename T>
kernel void tp_foreach_opt_sgd_mom(
    constant ForeachArgs3<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* param = args.a[loc] + off;
  device const T* grad = args.b[loc] + off;
  device T* mom_buf = args.c[loc] + off;
  const float lr = meta.param0;
  const float momentum = meta.param1;
  const float one_minus_damp = 1.0f - meta.param2;
  const float wd = meta.param3;
  const bool nesterov = (meta.flags & 1u) != 0u;
  const bool first_step = (meta.flags & 2u) != 0u;
  for (uint32_t i = tid; i < len; i += tptg) {
    const float p = static_cast<float>(param[i]);
    float g = static_cast<float>(grad[i]);
    if (wd != 0.0f) {
      g = ::metal::fma(wd, p, g);
    }
    const float buf = first_step
        ? g
        : ::metal::fma(momentum, static_cast<float>(mom_buf[i]),
                       one_minus_damp * g);
    mom_buf[i] = static_cast<T>(buf);
    const float upd = nesterov ? ::metal::fma(momentum, buf, g) : buf;
    param[i] = static_cast<T>(p - lr * upd);
  }
}

template <typename T>
kernel void tp_foreach_opt_adam(
    constant ForeachArgs4<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* param = args.a[loc] + off;
  device const T* grad = args.b[loc] + off;
  device T* exp_avg = args.c[loc] + off;
  device T* exp_avg_sq = args.d[loc] + off;
  const float step_size = meta.scalars[loc];
  const float inv_bc2_sqrt = meta.aux_scalars[loc];
  const float beta1 = meta.param1;
  const float beta2 = meta.param2;
  const float eps = meta.param3;
  const float wd = meta.param4;
  const float lerp_w = 1.0f - beta1;
  const float one_m_b2 = 1.0f - beta2;
  for (uint32_t i = tid; i < len; i += tptg) {
    const float p = static_cast<float>(param[i]);
    float g = static_cast<float>(grad[i]);
    if (wd != 0.0f) {
      g = ::metal::fma(wd, p, g);
    }
    const float old_ea = static_cast<float>(exp_avg[i]);
    const float ea = tp_foreach_lerp_f(old_ea, g, lerp_w);
    const float es =
        ::metal::fma(beta2, static_cast<float>(exp_avg_sq[i]), one_m_b2 * (g * g));
    exp_avg[i] = static_cast<T>(ea);
    exp_avg_sq[i] = static_cast<T>(es);
    const float denom =
        ::metal::fma(::metal::precise::sqrt(es), inv_bc2_sqrt, eps);
    param[i] = static_cast<T>(p - (step_size * ea) / denom);
  }
}

template <typename T>
kernel void tp_foreach_opt_adam_amsgrad(
    constant ForeachArgs5<T>& args [[buffer(0)]],
    constant ForeachBatchMeta& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t loc = static_cast<uint32_t>(meta.tg_to_tensor[tgid]);
  const uint64_t off = static_cast<uint64_t>(meta.tg_to_chunk[tgid]) * kForeachChunkSize;
  const uint64_t rem = meta.numels[loc] - off;
  const uint32_t len = static_cast<uint32_t>(rem < kForeachChunkSize ? rem : kForeachChunkSize);
  device T* param = args.a[loc] + off;
  device const T* grad = args.b[loc] + off;
  device T* exp_avg = args.c[loc] + off;
  device T* exp_avg_sq = args.d[loc] + off;
  device T* max_es = args.e[loc] + off;
  const float step_size = meta.scalars[loc];
  const float inv_bc2_sqrt = meta.aux_scalars[loc];
  const float beta1 = meta.param1;
  const float beta2 = meta.param2;
  const float eps = meta.param3;
  const float wd = meta.param4;
  const float lerp_w = 1.0f - beta1;
  const float one_m_b2 = 1.0f - beta2;
  for (uint32_t i = tid; i < len; i += tptg) {
    const float p = static_cast<float>(param[i]);
    float g = static_cast<float>(grad[i]);
    if (wd != 0.0f) {
      g = ::metal::fma(wd, p, g);
    }
    const float old_ea = static_cast<float>(exp_avg[i]);
    const float ea = tp_foreach_lerp_f(old_ea, g, lerp_w);
    const float es =
        ::metal::fma(beta2, static_cast<float>(exp_avg_sq[i]), one_m_b2 * (g * g));
    const float prev_max = static_cast<float>(max_es[i]);
    const float v = (prev_max < es) ? es : prev_max;
    exp_avg[i] = static_cast<T>(ea);
    exp_avg_sq[i] = static_cast<T>(es);
    max_es[i] = static_cast<T>(v);
    const float denom =
        ::metal::fma(::metal::precise::sqrt(v), inv_bc2_sqrt, eps);
    param[i] = static_cast<T>(p - (step_size * ea) / denom);
  }
}

// ---------------------------------------------------------------------------
// Explicit Kernel Instantiations (50 total host names across float/half/bfloat
// + int/long raw copy)
// ---------------------------------------------------------------------------

#define REGISTER_TP_FOREACH_FLOAT_DTYPES(DTYPE)                                \
  template [[host_name("tp_foreach_unary_inplace_" #DTYPE)]] kernel void       \
  tp_foreach_unary_inplace<DTYPE>(                                             \
      constant ForeachArgs1<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_unary_out_" #DTYPE)]] kernel void           \
  tp_foreach_unary_out<DTYPE>(                                                 \
      constant ForeachArgs2<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_scalar_inplace_" #DTYPE)]] kernel void      \
  tp_foreach_scalar_inplace<DTYPE>(                                            \
      constant ForeachArgs1<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_scalar_out_" #DTYPE)]] kernel void          \
  tp_foreach_scalar_out<DTYPE>(                                                \
      constant ForeachArgs2<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_dev_scalar_inplace_" #DTYPE)]] kernel void  \
  tp_foreach_dev_scalar_inplace<DTYPE>(                                        \
      constant ForeachArgs1<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      device const float* dev_scalar [[buffer(2)]],                            \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_dev_scalar_out_" #DTYPE)]] kernel void      \
  tp_foreach_dev_scalar_out<DTYPE>(                                            \
      constant ForeachArgs2<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      device const float* dev_scalar [[buffer(2)]],                            \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_binary_inplace_" #DTYPE)]] kernel void      \
  tp_foreach_binary_inplace<DTYPE>(                                            \
      constant ForeachArgs2<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_binary_out_" #DTYPE)]] kernel void          \
  tp_foreach_binary_out<DTYPE>(                                                \
      constant ForeachArgs3<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_ternary_inplace_" #DTYPE)]] kernel void     \
  tp_foreach_ternary_inplace<DTYPE>(                                           \
      constant ForeachArgs3<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      device const float* dev_scalars [[buffer(2)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_ternary_out_" #DTYPE)]] kernel void         \
  tp_foreach_ternary_out<DTYPE>(                                               \
      constant ForeachArgs4<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      device const float* dev_scalars [[buffer(2)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_reduce_partials_" #DTYPE)]] kernel void     \
  tp_foreach_reduce_partials<DTYPE>(                                           \
      constant ForeachArgs1<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      device float* partials [[buffer(2)]],                                    \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint num_sgs [[simdgroups_per_threadgroup]]);                            \
  template [[host_name("tp_foreach_reduce_finalize_" #DTYPE)]] kernel void     \
  tp_foreach_reduce_finalize<DTYPE>(                                           \
      device const float* partials [[buffer(0)]],                              \
      device DTYPE* out_flat [[buffer(1)]],                                    \
      constant ForeachReduceFinalizeMeta& meta [[buffer(2)]],                  \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint num_sgs [[simdgroups_per_threadgroup]]);                            \
  template [[host_name("tp_foreach_opt_sgd_" #DTYPE)]] kernel void             \
  tp_foreach_opt_sgd<DTYPE>(                                                   \
      constant ForeachArgs2<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_opt_sgd_mom_" #DTYPE)]] kernel void         \
  tp_foreach_opt_sgd_mom<DTYPE>(                                               \
      constant ForeachArgs3<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_opt_adam_" #DTYPE)]] kernel void            \
  tp_foreach_opt_adam<DTYPE>(                                                  \
      constant ForeachArgs4<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("tp_foreach_opt_adam_amsgrad_" #DTYPE)]] kernel void    \
  tp_foreach_opt_adam_amsgrad<DTYPE>(                                          \
      constant ForeachArgs5<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);

REGISTER_TP_FOREACH_FLOAT_DTYPES(float)
REGISTER_TP_FOREACH_FLOAT_DTYPES(half)
REGISTER_TP_FOREACH_FLOAT_DTYPES(bfloat)

#define REGISTER_TP_FOREACH_COPY_RAW(DTYPE)                                    \
  template [[host_name("tp_foreach_copy_raw_" #DTYPE)]] kernel void            \
  tp_foreach_copy_raw<DTYPE>(                                                  \
      constant ForeachArgs2<DTYPE>& args [[buffer(0)]],                        \
      constant ForeachBatchMeta& meta [[buffer(1)]],                           \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);

REGISTER_TP_FOREACH_COPY_RAW(int)
REGISTER_TP_FOREACH_COPY_RAW(long)
