// Factory kernels: eye, randint, and strided constant fill.
// eye: one thread per element writes 1 on the diagonal and 0 elsewhere.
// randint: each element maps a hashed 64-bit draw into [low, low+range).
// fill_strided: fills arbitrary strided / offset views up to 16D on GPU.

#include <metal_stdlib>
#include "common.h"
using namespace metal;

inline uint rng_hash(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

inline ulong rng_hash64(uint seed, uint idx) {
  const uint h0 = rng_hash(seed + 2 * idx * 0x9e3779b9U);
  const uint h1 = rng_hash(seed + (2 * idx + 1) * 0x9e3779b9U);
  return (static_cast<ulong>(h0) << 32) | static_cast<ulong>(h1);
}

template <typename T>
kernel void eye_fill(device T* out [[buffer(0)]],
                     constant uint& rows [[buffer(1)]],
                     constant uint& cols [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
  if (tid >= rows * cols) {
    return;
  }
  const uint i = tid / cols;
  const uint j = tid % cols;
  out[tid] = (i == j) ? T(1) : T(0);
}

template <typename T>
kernel void randint_fill(device T* out [[buffer(0)]],
                         constant long& low [[buffer(1)]],
                         constant ulong& range [[buffer(2)]],
                         constant uint& seed [[buffer(3)]],
                         constant uint& numel [[buffer(4)]],
                         uint tid [[thread_position_in_grid]]) {
  if (tid >= numel) {
    return;
  }
  const ulong draw = rng_hash64(seed, tid) % range;
  out[tid] = static_cast<T>(low + static_cast<long>(draw));
}

struct StridedFillParams {
  ulong base_index;
  ulong dst_offset;
  uint chunk_numel;
  uint ndim;
  ulong sizes[16];
  long dst_strides[16];
};

template <typename T>
kernel void fill_strided_kernel(device T* out [[buffer(0)]],
                                constant T& value [[buffer(1)]],
                                constant StridedFillParams& params [[buffer(2)]],
                                uint tid [[thread_position_in_grid]]) {
  if (tid >= params.chunk_numel) {
    return;
  }
  ulong rem = params.base_index + static_cast<ulong>(tid);
  long dst_idx = static_cast<long>(params.dst_offset);
  for (int d = static_cast<int>(params.ndim) - 1; d >= 0; --d) {
    const ulong sz = params.sizes[d];
    const ulong coord = rem % sz;
    rem /= sz;
    dst_idx += static_cast<long>(coord) * params.dst_strides[d];
  }
  out[dst_idx] = value;
}

#define REGISTER_EYE(DTYPE)                                                \
  template [[host_name("eye_" #DTYPE)]] kernel void                        \
  eye_fill<DTYPE>(device DTYPE * out [[buffer(0)]],                        \
                  constant uint& rows [[buffer(1)]],                       \
                  constant uint& cols [[buffer(2)]],                       \
                  uint tid [[thread_position_in_grid]]);

#define REGISTER_RANDINT(DTYPE)                                            \
  template [[host_name("randint_" #DTYPE)]] kernel void                    \
  randint_fill<DTYPE>(device DTYPE * out [[buffer(0)]],                    \
                      constant long& low [[buffer(1)]],                    \
                      constant ulong& range [[buffer(2)]],                 \
                      constant uint& seed [[buffer(3)]],                   \
                      constant uint& numel [[buffer(4)]],                  \
                      uint tid [[thread_position_in_grid]]);

#define REGISTER_FILL_STRIDED(DTYPE)                                       \
  template [[host_name("fill_strided_" #DTYPE)]] kernel void               \
  fill_strided_kernel<DTYPE>(device DTYPE * out [[buffer(0)]],             \
                             constant DTYPE& value [[buffer(1)]],          \
                             constant StridedFillParams& params [[buffer(2)]], \
                             uint tid [[thread_position_in_grid]]);

REGISTER_EYE(float)
REGISTER_EYE(half)
REGISTER_EYE(bfloat)
REGISTER_EYE(long)
REGISTER_EYE(int)
REGISTER_EYE(short)
REGISTER_EYE(char)
REGISTER_EYE(uchar)
REGISTER_EYE(bool)

REGISTER_RANDINT(long)
REGISTER_RANDINT(int)
REGISTER_RANDINT(short)
REGISTER_RANDINT(char)
REGISTER_RANDINT(uchar)

REGISTER_FILL_STRIDED(float)
REGISTER_FILL_STRIDED(half)
REGISTER_FILL_STRIDED(bfloat)
REGISTER_FILL_STRIDED(long)
REGISTER_FILL_STRIDED(int)
REGISTER_FILL_STRIDED(short)
REGISTER_FILL_STRIDED(char)
REGISTER_FILL_STRIDED(uchar)
REGISTER_FILL_STRIDED(bool)

// ---------------------------------------------------------------------------
// Native GPU Philox-4x32-10 PRNG + Stateless Philox + Special Distributions.
// ---------------------------------------------------------------------------

inline uint2 tp_mulhilo32(uint a, uint b) {
  return uint2(a * b, mulhi(a, b));
}

inline uint4 tp_philox_round(uint4 ctr, uint2 key) {
  constexpr uint kPhiloxSA = 0xD2511F53u;
  constexpr uint kPhiloxSB = 0xCD9E8D57u;
  const uint2 r0 = tp_mulhilo32(kPhiloxSA, ctr.x);
  const uint2 r1 = tp_mulhilo32(kPhiloxSB, ctr.z);
  return uint4(r1.y ^ ctr.y ^ key.x, r1.x, r0.y ^ ctr.w ^ key.y, r0.x);
}

inline uint4 tp_philox_4x32(ulong seed, ulong offset) {
  uint2 key = uint2(static_cast<uint>(seed), static_cast<uint>(seed >> 32));
  uint4 ctr = uint4(static_cast<uint>(offset),
                    static_cast<uint>(offset >> 32), 0u, 0u);
  constexpr uint kPhilox10A = 0x9E3779B9u;
  constexpr uint kPhilox10B = 0xBB67AE85u;
  for (int i = 0; i < 9; ++i) {
    ctr = tp_philox_round(ctr, key);
    key.x += kPhilox10A;
    key.y += kPhilox10B;
  }
  return tp_philox_round(ctr, key);
}

inline void tp_philox_derive_key(uint4 r, device ulong* out_seed,
                                 device ulong* out_offset) {
  *out_seed = static_cast<ulong>(r.x) | (static_cast<ulong>(r.y) << 32);
  *out_offset = static_cast<ulong>(r.z) | (static_cast<ulong>(r.w) << 32);
}

inline float tp_u32_to_uniform_f32(uint v) {
  // 24-bit mantissa precision uniform in [0, 1).
  return static_cast<float>(v & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

inline float tp_u32_to_open_uniform_f32(uint v) {
  // Open interval (0, 1), safely bounded away from 0 and 1 for log/tan.
  return (static_cast<float>(v & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
}

inline float4 tp_box_muller_4(uint4 r) {
  constexpr float kInvRange = 2.3283064365386963e-10f;  // 2^-32
  constexpr float kTwoPi = 6.2831853071795864f;
  const float u1 = fma(static_cast<float>(r.x), kInvRange, kInvRange * 0.5f);
  const float u2 = fma(static_cast<float>(r.y), kInvRange, kInvRange * 0.5f);
  const float u3 = fma(static_cast<float>(r.z), kInvRange, kInvRange * 0.5f);
  const float u4 = fma(static_cast<float>(r.w), kInvRange, kInvRange * 0.5f);
  const float rad1 = sqrt(-2.0f * log(u1));
  const float rad2 = sqrt(-2.0f * log(u3));
  float c1, c2;
  const float s1 = sincos(kTwoPi * u2, c1);
  const float s2 = sincos(kTwoPi * u4, c2);
  return float4(rad1 * c1, rad1 * s1, rad2 * c2, rad2 * s2);
}

struct TpPhiloxStream {
  ulong seed;
  ulong counter;
  uint4 buf;
  uint pos;

  void init(ulong base_seed, ulong tid) {
    // Mix thread id into the 64-bit key so every thread gets an independent
    // 2^64-step Philox counter subsequence with zero collisions.
    seed = base_seed ^ (tid * 0x9E3779B97F4A7C15ul + 0xBF58476D1CE4E5B9ul);
    counter = 0ul;
    buf = uint4(0u);
    pos = 4u;
  }

  uint next_u32() {
    if (pos >= 4u) {
      buf = tp_philox_4x32(seed, counter++);
      pos = 0u;
    }
    const uint idx = pos++;
    return (idx == 0u) ? buf.x : ((idx == 1u) ? buf.y : ((idx == 2u) ? buf.z : buf.w));
  }

  float next_uniform() {
    return tp_u32_to_uniform_f32(next_u32());
  }

  float next_uniform_open() {
    return tp_u32_to_open_uniform_f32(next_u32());
  }

  float next_normal() {
    const float u1 = next_uniform_open();
    const float u2 = next_uniform_open();
    return sqrt(-2.0f * log(u1)) * cos(6.2831853071795864f * u2);
  }
};

// --- Stateless Philox key ops & distributions ------------------------------

kernel void philox_key_split_u64(
    const device ulong* input [[buffer(0)]],
    device ulong* output [[buffer(1)]],
    constant ulong& num_keys [[buffer(2)]],
    constant ulong& num_splits [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = num_keys * num_splits;
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= total) {
    return;
  }
  const ulong split_idx = idx / num_keys;
  const ulong key_idx = idx - split_idx * num_keys;
  const ulong seed = input[key_idx * 2ul];
  const ulong offset = input[key_idx * 2ul + 1ul];
  const uint4 r = tp_philox_4x32(seed, offset + split_idx);
  const ulong out_pos = (split_idx * num_keys + key_idx) * 2ul;
  tp_philox_derive_key(r, output + out_pos, output + out_pos + 1ul);
}

kernel void philox_key_fold_in_scalar_u64(
    const device ulong* input [[buffer(0)]],
    device ulong* output [[buffer(1)]],
    constant ulong& num_keys [[buffer(2)]],
    constant ulong& data [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= num_keys) {
    return;
  }
  const ulong seed = input[idx * 2ul];
  const ulong offset = input[idx * 2ul + 1ul];
  const uint4 r = tp_philox_4x32(seed, offset + data);
  tp_philox_derive_key(r, output + idx * 2ul, output + idx * 2ul + 1ul);
}

kernel void philox_key_fold_in_tensor_u64(
    const device ulong* input [[buffer(0)]],
    device ulong* output [[buffer(1)]],
    const device ulong* data [[buffer(2)]],
    constant ulong& num_keys [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= num_keys) {
    return;
  }
  const ulong seed = input[idx * 2ul];
  const ulong offset = input[idx * 2ul + 1ul];
  const uint4 r = tp_philox_4x32(seed, offset + data[0]);
  tp_philox_derive_key(r, output + idx * 2ul, output + idx * 2ul + 1ul);
}

template <typename T>
kernel void philox_uniform_kernel(
    device T* out [[buffer(0)]],
    const device ulong* key [[buffer(1)]],
    constant ulong& numel [[buffer(2)]],
    constant float& low [[buffer(3)]],
    constant float& high [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong group_idx = static_cast<ulong>(tid);
  const ulong base = group_idx * 4ul;
  if (base >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(key[0], key[1] + base);
  const float span = high - low;
  const uint vals[4] = {r.x, r.y, r.z, r.w};
  for (ulong j = 0ul; j < 4ul; ++j) {
    if (base + j < numel) {
      out[base + j] = static_cast<T>(tp_u32_to_uniform_f32(vals[j]) * span + low);
    }
  }
}

template <typename T>
kernel void philox_normal_kernel(
    device T* out [[buffer(0)]],
    const device ulong* key [[buffer(1)]],
    constant ulong& numel [[buffer(2)]],
    constant float& mean [[buffer(3)]],
    constant float& stddev [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong group_idx = static_cast<ulong>(tid);
  const ulong base = group_idx * 4ul;
  if (base >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(key[0], key[1] + base);
  const float4 z = tp_box_muller_4(r);
  const float vals[4] = {z.x, z.y, z.z, z.w};
  for (ulong j = 0ul; j < 4ul; ++j) {
    if (base + j < numel) {
      out[base + j] = static_cast<T>(vals[j] * stddev + mean);
    }
  }
}

#define REGISTER_PHILOX_STATELESS(DTYPE)                                     \
  template [[host_name("philox_uniform_" #DTYPE)]] kernel void               \
  philox_uniform_kernel<DTYPE>(                                              \
      device DTYPE * out [[buffer(0)]],                                      \
      const device ulong * key [[buffer(1)]],                                \
      constant ulong & numel [[buffer(2)]],                                  \
      constant float & low [[buffer(3)]],                                    \
      constant float & high [[buffer(4)]],                                   \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("philox_normal_" #DTYPE)]] kernel void                \
  philox_normal_kernel<DTYPE>(                                               \
      device DTYPE * out [[buffer(0)]],                                      \
      const device ulong * key [[buffer(1)]],                                \
      constant ulong & numel [[buffer(2)]],                                  \
      constant float & mean [[buffer(3)]],                                   \
      constant float & stddev [[buffer(4)]],                                 \
      uint tid [[thread_position_in_grid]]);

REGISTER_PHILOX_STATELESS(float)
REGISTER_PHILOX_STATELESS(half)
REGISTER_PHILOX_STATELESS(bfloat)

// --- Single-pass Philox distributions (exponential, cauchy, log_normal,
//     geometric, bernoulli scalar/tensor, random_ range) --------------------

template <typename T>
kernel void dist_exponential_kernel(
    device T* out [[buffer(0)]],
    constant ulong& seed [[buffer(1)]],
    constant ulong& numel [[buffer(2)]],
    constant float& lambd [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(seed, idx);
  const float u = tp_u32_to_open_uniform_f32(r.x);
  out[idx] = static_cast<T>(-log(u) / lambd);
}

template <typename T>
kernel void dist_cauchy_kernel(
    device T* out [[buffer(0)]],
    constant ulong& seed [[buffer(1)]],
    constant ulong& numel [[buffer(2)]],
    constant float& median [[buffer(3)]],
    constant float& sigma [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(seed, idx);
  constexpr float kEps = 1.19209290e-7f;
  const float u = clamp(tp_u32_to_open_uniform_f32(r.x), kEps, 1.0f - kEps);
  out[idx] = static_cast<T>(median + sigma * tan(3.14159265358979323846f * (u - 0.5f)));
}

template <typename T>
kernel void dist_log_normal_kernel(
    device T* out [[buffer(0)]],
    constant ulong& seed [[buffer(1)]],
    constant ulong& numel [[buffer(2)]],
    constant float& mean [[buffer(3)]],
    constant float& stddev [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(seed, idx);
  const float4 z = tp_box_muller_4(r);
  out[idx] = static_cast<T>(exp(mean + stddev * z.x));
}

template <typename T>
kernel void dist_geometric_kernel(
    device T* out [[buffer(0)]],
    constant ulong& seed [[buffer(1)]],
    constant ulong& numel [[buffer(2)]],
    constant float& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(seed, idx);
  const float u = tp_u32_to_open_uniform_f32(r.x);
  const float val = ceil(log(u) / log(1.0f - p));
  out[idx] = static_cast<T>(val);
}

template <typename T>
kernel void dist_bernoulli_scalar_kernel(
    device T* out [[buffer(0)]],
    constant ulong& seed [[buffer(1)]],
    constant ulong& numel [[buffer(2)]],
    constant float& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(seed, idx);
  const float u = tp_u32_to_uniform_f32(r.x);
  out[idx] = (u < p) ? T(1) : T(0);
}

template <typename T>
kernel void dist_bernoulli_tensor_kernel(
    device T* out [[buffer(0)]],
    const device float* prob [[buffer(1)]],
    constant ulong& seed [[buffer(2)]],
    constant ulong& numel [[buffer(3)]],
    device long* err [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const float p = prob[idx];
  if (!(p >= 0.0f && p <= 1.0f)) {
    err[1] = static_cast<long>(idx);
    err[2] = 1L;
    err[0] = 1L;
    out[idx] = T(0);
    return;
  }
  const uint4 r = tp_philox_4x32(seed, idx);
  const float u = tp_u32_to_uniform_f32(r.x);
  out[idx] = (u < p) ? T(1) : T(0);
}

template <typename T>
kernel void dist_random_range_kernel(
    device T* out [[buffer(0)]],
    constant long& low [[buffer(1)]],
    constant ulong& range [[buffer(2)]],
    constant ulong& seed [[buffer(3)]],
    constant ulong& numel [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const uint4 r = tp_philox_4x32(seed, idx);
  const ulong bits = (static_cast<ulong>(r.x) << 32) | static_cast<ulong>(r.y);
  const long val = (range == 0ul)
      ? static_cast<long>(bits)
      : static_cast<long>((bits % range) + static_cast<ulong>(low));
  if IF_CONSTEXPR (metal::is_same_v<T, bool>) {
    out[idx] = (val != 0L);
  } else {
    out[idx] = static_cast<T>(val);
  }
}

#define REGISTER_FLOAT_SIMPLE_DISTS(DTYPE)                                   \
  template [[host_name("dist_exponential_" #DTYPE)]] kernel void             \
  dist_exponential_kernel<DTYPE>(                                            \
      device DTYPE * out [[buffer(0)]],                                      \
      constant ulong & seed [[buffer(1)]],                                   \
      constant ulong & numel [[buffer(2)]],                                  \
      constant float & lambd [[buffer(3)]],                                  \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_cauchy_" #DTYPE)]] kernel void                  \
  dist_cauchy_kernel<DTYPE>(                                                 \
      device DTYPE * out [[buffer(0)]],                                      \
      constant ulong & seed [[buffer(1)]],                                   \
      constant ulong & numel [[buffer(2)]],                                  \
      constant float & median [[buffer(3)]],                                 \
      constant float & sigma [[buffer(4)]],                                  \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_log_normal_" #DTYPE)]] kernel void              \
  dist_log_normal_kernel<DTYPE>(                                             \
      device DTYPE * out [[buffer(0)]],                                      \
      constant ulong & seed [[buffer(1)]],                                   \
      constant ulong & numel [[buffer(2)]],                                  \
      constant float & mean [[buffer(3)]],                                   \
      constant float & stddev [[buffer(4)]],                                 \
      uint tid [[thread_position_in_grid]]);

REGISTER_FLOAT_SIMPLE_DISTS(float)
REGISTER_FLOAT_SIMPLE_DISTS(half)
REGISTER_FLOAT_SIMPLE_DISTS(bfloat)

#define REGISTER_ALL_DTYPE_DISTS(DTYPE)                                      \
  template [[host_name("dist_geometric_" #DTYPE)]] kernel void               \
  dist_geometric_kernel<DTYPE>(                                              \
      device DTYPE * out [[buffer(0)]],                                      \
      constant ulong & seed [[buffer(1)]],                                   \
      constant ulong & numel [[buffer(2)]],                                  \
      constant float & p [[buffer(3)]],                                      \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_bernoulli_scalar_" #DTYPE)]] kernel void        \
  dist_bernoulli_scalar_kernel<DTYPE>(                                       \
      device DTYPE * out [[buffer(0)]],                                      \
      constant ulong & seed [[buffer(1)]],                                   \
      constant ulong & numel [[buffer(2)]],                                  \
      constant float & p [[buffer(3)]],                                      \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_bernoulli_tensor_" #DTYPE)]] kernel void        \
  dist_bernoulli_tensor_kernel<DTYPE>(                                       \
      device DTYPE * out [[buffer(0)]],                                      \
      const device float * prob [[buffer(1)]],                               \
      constant ulong & seed [[buffer(2)]],                                   \
      constant ulong & numel [[buffer(3)]],                                  \
      device long * err [[buffer(4)]],                                       \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_random_range_" #DTYPE)]] kernel void            \
  dist_random_range_kernel<DTYPE>(                                           \
      device DTYPE * out [[buffer(0)]],                                      \
      constant long & low [[buffer(1)]],                                     \
      constant ulong & range [[buffer(2)]],                                  \
      constant ulong & seed [[buffer(3)]],                                   \
      constant ulong & numel [[buffer(4)]],                                  \
      uint tid [[thread_position_in_grid]]);

REGISTER_ALL_DTYPE_DISTS(float)
REGISTER_ALL_DTYPE_DISTS(half)
REGISTER_ALL_DTYPE_DISTS(bfloat)
REGISTER_ALL_DTYPE_DISTS(long)
REGISTER_ALL_DTYPE_DISTS(int)
REGISTER_ALL_DTYPE_DISTS(short)
REGISTER_ALL_DTYPE_DISTS(char)
REGISTER_ALL_DTYPE_DISTS(uchar)
REGISTER_ALL_DTYPE_DISTS(bool)

// --- Special rejection samplers & reparameterized gradients ----------------

constant float kDigammaTail[7] = {
  8.33333333333333333333e-2f, -2.10927960927960927961e-2f,
  7.57575757575757575758e-3f, -4.16666666666666666667e-3f,
  3.96825396825396825397e-3f, -8.33333333333333333333e-3f,
  8.33333333333333333333e-2f
};

constant float kGammaGradCoefUV[3][8] = {
  {0.16009398f, -0.094634809f, 0.025146376f, -0.0030648343f,
   1.0f, 0.32668115f, 0.10406089f, 0.0014179084f},
  {0.53487893f, 0.1298071f, 0.065735949f, -0.0015649758f,
   0.16639465f, 0.020070113f, -0.0035938915f, -0.00058392623f},
  {0.040121004f, -0.0065914022f, -0.0026286047f, -0.0013441777f,
   0.017050642f, -0.0021309326f, 0.00085092367f, -1.5247877e-07f}
};

constant float kBinomialStirlingTail[10] = {
  0.0810614667953272f, 0.0413406959554092f, 0.0276779256849983f,
  0.02079067210376509f, 0.0166446911898211f, 0.0138761288230707f,
  0.0118967099458917f, 0.0104112652619720f, 0.00925546218271273f,
  0.00833056343336287f
};

constant float kDirichletGradC[2][3][3][4] = {
  {{{1.003668233f, -0.01061107488f, -0.0657888334f, 0.01201642863f},
    {0.6336835991f, -0.3557432599f, 0.05486251648f, -0.001465281033f},
    {-0.03276231906f, 0.004474107445f, 0.002429354597f, -0.0001557569013f}},
   {{0.221950385f, -0.3187676331f, 0.01799915743f, 0.01074823814f},
    {-0.2951249643f, 0.06219954479f, 0.01535556598f, 0.001550077057f},
    {0.02155310298f, 0.004170831599f, 0.001292462449f, 6.976601077e-05f}},
   {{-0.05980841433f, 0.008441916499f, 0.01085618172f, 0.002319392565f},
    {0.02911413504f, 0.01400243777f, -0.002721828457f, 0.000751041181f},
    {0.005900514878f, -0.001936558688f, -9.495446725e-06f, 5.385558597e-05f}}},
  {{{1.0f, -0.02924021934f, -0.04438342661f, 0.007285809825f},
    {0.6357567472f, -0.3473456711f, 0.05454656494f, -0.002407477521f},
    {-0.03301322327f, 0.004845219414f, 0.00231480583f, -0.0002307248149f}},
   {{0.5925320577f, -0.1757678135f, 0.01505928619f, 0.000564515273f},
    {0.1014815858f, -0.06589186703f, 0.01272886114f, -0.0007316646956f},
    {-0.007258481865f, 0.001096195486f, 0.0003934994223f, -4.12701925e-05f}},
   {{0.06469649321f, -0.0236701437f, 0.002902096474f, -5.896963079e-05f},
    {0.001925008108f, -0.002869809258f, 0.0008000589141f, -6.063713228e-05f},
    {-0.0003477407336f, 6.959756487e-05f, 1.097287507e-05f, -1.650964693e-06f}}}
};

inline float tp_lgamma_pos_f32(float x) {
  // Lanczos g=5 approximation for x > 0 (relative accuracy ~1e-7 in FP32).
  constexpr float kHalfLog2Pi = 0.9189385332046727f;
  float xm1 = x - 1.0f;
  float s = 1.000000000190015f
      + 76.18009172947146f / (xm1 + 1.0f)
      - 86.50532032941677f / (xm1 + 2.0f)
      + 24.01409824083091f / (xm1 + 3.0f)
      - 1.231739572450155f / (xm1 + 4.0f)
      + 1.208650973866179e-3f / (xm1 + 5.0f)
      - 5.395239384953e-6f / (xm1 + 6.0f);
  float t = xm1 + 5.5f;
  return kHalfLog2Pi + (xm1 + 0.5f) * log(t) - t + log(s);
}

inline float tp_digamma_f32(float x) {
  constexpr float PSI_10 = 2.25175258906672110764f;
  if (x == 0.0f) return INFINITY;
  float extra = 0.0f;
  if (x < 0.0f) {
    if (x == floor(x)) return INFINITY;
    constexpr float PI_F = 3.14159265358979323846f;
    extra = -PI_F / tan(PI_F * x);
    x = 1.0f - x;
  }
  float result = 0.0f;
  while (x < 10.0f) {
    result -= 1.0f / x;
    x += 1.0f;
  }
  if (x == 10.0f) return result + PSI_10 + extra;
  float y = 0.0f;
  if (x < 1.0e17f) {
    const float z = 1.0f / (x * x);
    float term = kDigammaTail[6];
    for (int k = 5; k >= 0; --k) term = term * z + kDigammaTail[k];
    y = z * term;
  }
  return result + log(x) - (0.5f / x) - y + extra;
}

inline float tp_binomial_stirling_tail(float k) {
  if (k < 10.0f) {
    return kBinomialStirlingTail[clamp(static_cast<int>(k), 0, 9)];
  }
  const float kp1sq = (k + 1.0f) * (k + 1.0f);
  return (1.0f / 12.0f - (1.0f / 360.0f - 1.0f / 1260.0f / kp1sq) / kp1sq) /
      (k + 1.0f);
}

inline float tp_sample_poisson_f32(thread TpPhiloxStream& rng, float lambda) {
  if (isnan(lambda) || lambda < 0.0f) {
    return NAN;
  }
  if (lambda == 0.0f) {
    return 0.0f;
  }
  if (lambda < 30.0f) {
    // Knuth algorithm for small/moderate rates.
    const float L = exp(-lambda);
    float k = 0.0f;
    float prod = 1.0f;
    for (uint iter = 0u; iter < 4096u; ++iter) {
      k += 1.0f;
      prod *= rng.next_uniform_open();
      if (prod <= L) {
        return k - 1.0f;
      }
    }
    return k;
  }
  // Hormann PTRS transformed rejection for large rates (lambda >= 30).
  const float smu = sqrt(lambda);
  const float b = 0.931f + 2.53f * smu;
  const float a = -0.059f + 0.02483f * b;
  const float invalpha = 1.1239f + 1.1328f / (b - 3.4f);
  const float vr = 0.9277f - 3.6224f / (b - 2.0f);
  const float log_lam = log(lambda);
  for (uint iter = 0u; iter < 4096u; ++iter) {
    const float u = rng.next_uniform() - 0.5f;
    const float v = rng.next_uniform_open();
    const float us = 0.5f - fabs(u);
    const float k = floor((2.0f * a / us + b) * u + lambda + 0.43f);
    if (k < 0.0f) {
      continue;
    }
    if (us >= 0.07f && v <= vr) {
      return k;
    }
    if (us < 0.013f && v > us) {
      continue;
    }
    if (log(v * invalpha / (a / (us * us) + b)) <=
        -lambda + k * log_lam - tp_lgamma_pos_f32(k + 1.0f)) {
      return k;
    }
  }
  return floor(lambda);
}

inline float tp_sample_standard_gamma_f32(thread TpPhiloxStream& rng,
                                          float alpha) {
  if (isnan(alpha)) return NAN;
  if (alpha <= 0.0f) return 0.0f;
  float scale = 1.0f;
  if (alpha < 1.0f) {
    const float u = rng.next_uniform_open();
    scale = pow(u, 1.0f / alpha);
    alpha += 1.0f;
  }
  const float d = alpha - (1.0f / 3.0f);
  const float c = 1.0f / sqrt(9.0f * d);
  for (uint iter = 0u; iter < 4096u; ++iter) {
    float x = 0.0f;
    float y = 0.0f;
    for (uint inner = 0u; inner < 64u; ++inner) {
      x = rng.next_normal();
      y = 1.0f + c * x;
      if (y > 0.0f) break;
    }
    if (y <= 0.0f) continue;
    const float v = y * y * y;
    const float u = rng.next_uniform_open();
    const float xx = x * x;
    if (u < 1.0f - 0.0331f * xx * xx) {
      return scale * d * v;
    }
    if (log(u) < 0.5f * xx + d * (1.0f - v + log(v))) {
      return scale * d * v;
    }
  }
  return scale * d;
}

inline float tp_standard_gamma_grad_f32(float alpha, float x) {
  if (x < 0.8f) {
    float numer = 1.0f;
    float denom = alpha;
    float series1 = numer / denom;
    float series2 = numer / (denom * denom);
    for (int i = 1; i <= 5; ++i) {
      numer *= -x / static_cast<float>(i);
      denom += 1.0f;
      series1 += numer / denom;
      series2 += numer / (denom * denom);
    }
    const float pow_x_alpha = pow(x, alpha);
    const float gamma_pdf = pow(x, alpha - 1.0f) * exp(-x);
    const float gamma_cdf = pow_x_alpha * series1;
    const float gamma_cdf_alpha =
        (log(x) - tp_digamma_f32(alpha)) * gamma_cdf - pow_x_alpha * series2;
    const float result = -gamma_cdf_alpha / gamma_pdf;
    return isnan(result) ? 0.0f : result;
  }
  if (alpha > 8.0f) {
    if (0.9f * alpha <= x && x <= 1.1f * alpha) {
      const float numer_1 = 1.0f + 24.0f * alpha * (1.0f + 12.0f * alpha);
      const float numer_2 = 1440.0f * (alpha * alpha) +
          6.0f * x * (53.0f - 120.0f * x) - 65.0f * x * x / alpha +
          alpha * (107.0f + 3600.0f * x);
      const float denom = 1244160.0f * (alpha * alpha) * (alpha * alpha);
      return numer_1 * numer_2 / denom;
    }
    const float denom = sqrt(8.0f * alpha);
    const float term2 = denom / (alpha - x);
    const float term3 = pow(x - alpha - alpha * log(x / alpha), -1.5f);
    const float term23 = (x < alpha) ? (term2 - term3) : (term2 + term3);
    const float term1 = log(x / alpha) * term23 -
        sqrt(2.0f / alpha) * (alpha + x) / ((alpha - x) * (alpha - x));
    const float stirling =
        1.0f + (1.0f / (12.0f * alpha)) * (1.0f + 1.0f / (24.0f * alpha));
    const float numer = x * term1;
    return -stirling * numer / denom;
  }
  const float u = log(x / alpha);
  const float v = log(alpha);
  float coef_v[8];
  for (int i = 0; i < 8; ++i) {
    coef_v[i] = kGammaGradCoefUV[0][i] +
        u * (kGammaGradCoefUV[1][i] + u * kGammaGradCoefUV[2][i]);
  }
  const float p = coef_v[0] + v * (coef_v[1] + v * (coef_v[2] + v * coef_v[3]));
  const float q = coef_v[4] + v * (coef_v[5] + v * (coef_v[6] + v * coef_v[7]));
  return exp(p / q);
}

inline float tp_sample_binomial_f32(thread TpPhiloxStream& rng, float count,
                                    float prob) {
  if (count <= 0.0f || prob <= 0.0f) return 0.0f;
  if (prob >= 1.0f) return count;
  if (!(prob > 0.0f)) return NAN;
  const bool flip = (prob > 0.5f);
  const float p = flip ? (1.0f - prob) : prob;
  float res = 0.0f;
  if (count * p < 10.0f) {
    float num_geom = 0.0f;
    float geom_sum = 0.0f;
    const float logprob = log(1.0f - p);
    for (uint iter = 0u; iter < 4096u; ++iter) {
      const float u = rng.next_uniform_open();
      geom_sum += ceil(log(u) / logprob);
      if (geom_sum > count) break;
      num_geom += 1.0f;
    }
    res = num_geom;
  } else {
    const float stddev = sqrt(count * p * (1.0f - p));
    const float b = 1.15f + 2.53f * stddev;
    const float a = -0.0873f + 0.0248f * b + 0.01f * p;
    const float c = count * p + 0.5f;
    const float v_r = 0.92f - 4.2f / b;
    const float r = p / (1.0f - p);
    const float alpha = (2.83f + 5.1f / b) * stddev;
    const float m = floor((count + 1.0f) * p);
    res = m;
    for (uint iter = 0u; iter < 4096u; ++iter) {
      const float u = rng.next_uniform() - 0.5f;
      const float v = rng.next_uniform_open();
      const float us = 0.5f - fabs(u);
      const float k = floor((2.0f * a / us + b) * u + c);
      if (k < 0.0f || k > count) continue;
      if (us >= 0.07f && v <= v_r) {
        res = k;
        break;
      }
      const float v_log = log(v * alpha / (a / (us * us) + b));
      const float upperbound =
          (m + 0.5f) * log((m + 1.0f) / (r * (count - m + 1.0f))) +
          (count + 1.0f) * log((count - m + 1.0f) / (count - k + 1.0f)) +
          (k + 0.5f) * log(r * (count - k + 1.0f) / (k + 1.0f)) +
          tp_binomial_stirling_tail(m) + tp_binomial_stirling_tail(count - m) -
          tp_binomial_stirling_tail(k) - tp_binomial_stirling_tail(count - k);
      if (v_log <= upperbound) {
        res = k;
        break;
      }
    }
  }
  return flip ? (count - res) : res;
}

inline float tp_dirichlet_grad_alpha_small(float x, float alpha, float beta) {
  const float factor = tp_digamma_f32(alpha) - tp_digamma_f32(alpha + beta) - log(x);
  float numer = 1.0f;
  float series = numer / alpha * (factor + 1.0f / alpha);
  for (int i = 1; i <= 10; ++i) {
    const float fi = static_cast<float>(i);
    numer *= (fi - beta) * x / fi;
    const float denom = alpha + fi;
    series += numer / denom * (factor + 1.0f / denom);
  }
  const float result = x * pow(1.0f - x, -beta) * series;
  return isnan(result) ? 0.0f : result;
}

inline float tp_dirichlet_grad_beta_small(float x, float alpha, float beta) {
  const float factor = tp_digamma_f32(alpha + beta) - tp_digamma_f32(beta);
  float numer = 1.0f;
  float betas = 1.0f;
  float dbetas = 0.0f;
  float series = factor / alpha;
  for (int i = 1; i <= 8; ++i) {
    const float fi = static_cast<float>(i);
    numer *= -x / fi;
    dbetas = dbetas * (beta - fi) + betas;
    betas = betas * (beta - fi);
    series += numer / (alpha + fi) * (dbetas + factor * betas);
  }
  const float result = -pow(1.0f - x, 1.0f - beta) * series;
  return isnan(result) ? 0.0f : result;
}

inline float tp_dirichlet_grad_alpha_mid(float x, float alpha, float beta) {
  const float total = alpha + beta;
  const float mean = alpha / total;
  const float std = sqrt(alpha * beta / (total + 1.0f)) / total;
  if (mean - 0.1f * std <= x && x <= mean + 0.1f * std) {
    const float poly =
        47.0f * x * (beta * beta) * (beta * beta) + alpha * (
            (43.0f + 20.0f * (16.0f + 27.0f * beta) * x) * (beta * beta) * beta + alpha * (
                3.0f * (59.0f + 180.0f * beta - 90.0f * x) * (beta * beta) + alpha * (
                    (453.0f + 1620.0f * beta * (1.0f - x) - 455.0f * x) * beta + alpha * (
                        8.0f * (1.0f - x) * (135.0f * beta - 11.0f)))));
    const float prefactor_num =
        (1.0f + 12.0f * alpha) * (1.0f + 12.0f * beta) / (total * total);
    const float prefactor_den =
        12960.0f * alpha * alpha * alpha * beta * beta * (1.0f + 12.0f * total);
    return prefactor_num / (1.0f - x) * poly / prefactor_den;
  }
  const float prefactor = -x / sqrt(2.0f * alpha * beta / total);
  const float stirling =
      (1.0f + 1.0f / (12.0f * alpha) + 1.0f / (288.0f * alpha * alpha)) *
      (1.0f + 1.0f / (12.0f * beta) + 1.0f / (288.0f * beta * beta)) /
      (1.0f + 1.0f / (12.0f * total) + 1.0f / (288.0f * total * total));
  const float term1_num =
      2.0f * (alpha * alpha) * (x - 1.0f) + alpha * beta * (x - 1.0f) - x * (beta * beta);
  const float axbx = alpha * (x - 1.0f) + beta * x;
  const float term1_den =
      sqrt(2.0f * alpha / beta) * pow(total, 1.5f) * axbx * axbx;
  const float term1 = term1_num / term1_den;
  const float term2 = 0.5f * log(alpha / (total * x));
  const float term3_num = sqrt(8.0f * alpha * beta / total);
  const float term3_den = beta * x + alpha * (x - 1.0f);
  const float term3 = term3_num / term3_den;
  const float term4_base =
      beta * log(beta / (total * (1.0f - x))) +
      alpha * log(alpha / (total * x));
  const float term4 = pow(term4_base, -1.5f);
  const float term1234 =
      term1 + term2 * (term3 + ((x < mean) ? term4 : -term4));
  return stirling * prefactor * term1234;
}

inline float tp_dirichlet_grad_rational(float x, float alpha, float total) {
  const float u = log(x);
  const float a = log(alpha) - u;
  const float b = log(total) - a;
  const float pow_u[3] = {1.0f, u, u * u};
  const float pow_a[3] = {1.0f, a, a * a};
  float p = 0.0f;
  float q = 0.0f;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const float ua = pow_u[i] * pow_a[j];
      p += ua * (kDirichletGradC[0][i][j][0] +
                 b * (kDirichletGradC[0][i][j][1] +
                      b * (kDirichletGradC[0][i][j][2] +
                           b * kDirichletGradC[0][i][j][3])));
      q += ua * (kDirichletGradC[1][i][j][0] +
                 b * (kDirichletGradC[1][i][j][1] +
                      b * (kDirichletGradC[1][i][j][2] +
                           b * kDirichletGradC[1][i][j][3])));
    }
  }
  const float approx =
      x * (tp_digamma_f32(total) - tp_digamma_f32(alpha)) / (total - alpha);
  return p / q * approx;
}

inline float tp_dirichlet_grad_f32(float x, float alpha, float total) {
  const float beta = total - alpha;
  const float boundary = total * x * (1.0f - x);
  if (x <= 0.5f && boundary < 2.5f) {
    return tp_dirichlet_grad_alpha_small(x, alpha, beta);
  }
  if (x >= 0.5f && boundary < 0.75f) {
    return -tp_dirichlet_grad_beta_small(1.0f - x, beta, alpha);
  }
  if (alpha > 6.0f && beta > 6.0f) {
    return tp_dirichlet_grad_alpha_mid(x, alpha, beta);
  }
  return tp_dirichlet_grad_rational(x, alpha, total);
}

template <typename T>
kernel void dist_poisson_kernel(
    const device T* rate [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant ulong& seed [[buffer(2)]],
    constant ulong& numel [[buffer(3)]],
    device long* err [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const float lam = static_cast<float>(rate[idx]);
  if (!(lam >= 0.0f)) {
    err[1] = static_cast<long>(idx);
    err[2] = 0L;
    err[0] = 1L;
    out[idx] = static_cast<T>(NAN);
    return;
  }
  TpPhiloxStream rng;
  rng.init(seed, idx);
  out[idx] = static_cast<T>(tp_sample_poisson_f32(rng, lam));
}

template <typename T>
kernel void dist_standard_gamma_kernel(
    const device T* alpha [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant ulong& seed [[buffer(2)]],
    constant ulong& numel [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const float a = static_cast<float>(alpha[idx]);
  TpPhiloxStream rng;
  rng.init(seed, idx);
  const float sample = tp_sample_standard_gamma_f32(rng, a);
  float min_val = 1.17549435e-38f;
  if IF_CONSTEXPR (metal::is_same_v<T, half>) {
    min_val = 6.103515625e-5f;
  }
  out[idx] = static_cast<T>((a > 0.0f && sample < min_val) ? min_val : sample);
}

template <typename T>
kernel void dist_standard_gamma_grad_kernel(
    const device T* alpha [[buffer(0)]],
    const device T* sample [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant ulong& numel [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  out[idx] = static_cast<T>(tp_standard_gamma_grad_f32(
      static_cast<float>(alpha[idx]), static_cast<float>(sample[idx])));
}

template <typename T>
kernel void dist_binomial_kernel(
    const device T* count [[buffer(0)]],
    const device T* prob [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant ulong& seed [[buffer(3)]],
    constant ulong& numel [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  const float c = static_cast<float>(count[idx]);
  const float p = static_cast<float>(prob[idx]);
  if (c <= 0.0f || p <= 0.0f) {
    out[idx] = T(0);
    return;
  }
  if (p >= 1.0f) {
    out[idx] = static_cast<T>(c);
    return;
  }
  if (!(p > 0.0f)) {
    out[idx] = static_cast<T>(NAN);
    return;
  }
  TpPhiloxStream rng;
  rng.init(seed, idx);
  out[idx] = static_cast<T>(tp_sample_binomial_f32(rng, c, p));
}

template <typename T>
kernel void dist_dirichlet_normalize_kernel(
    device T* data [[buffer(0)]],
    const device T* sums [[buffer(1)]],
    constant ulong& total [[buffer(2)]],
    constant ulong& cols [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= total) {
    return;
  }
  float lower = 1.17549435e-38f;
  float upper = 1.0f - 1.19209290e-7f;
  if IF_CONSTEXPR (metal::is_same_v<T, half>) {
    lower = 6.103515625e-5f;
    upper = 1.0f - 9.765625e-4f;
  } else if IF_CONSTEXPR (metal::is_same_v<T, bfloat>) {
    upper = 1.0f - 7.8125e-3f;
  }
  const float s = static_cast<float>(sums[idx / cols]);
  const float v = clamp(static_cast<float>(data[idx]) / s, lower, upper);
  data[idx] = static_cast<T>(v);
}

template <typename T>
kernel void dist_dirichlet_grad_kernel(
    const device T* x [[buffer(0)]],
    const device T* alpha [[buffer(1)]],
    const device T* total [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant ulong& numel [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= numel) {
    return;
  }
  out[idx] = static_cast<T>(tp_dirichlet_grad_f32(
      static_cast<float>(x[idx]), static_cast<float>(alpha[idx]),
      static_cast<float>(total[idx])));
}

#define REGISTER_SPECIAL_DISTS(DTYPE)                                        \
  template [[host_name("dist_poisson_" #DTYPE)]] kernel void                 \
  dist_poisson_kernel<DTYPE>(                                                \
      const device DTYPE * rate [[buffer(0)]],                               \
      device DTYPE * out [[buffer(1)]],                                      \
      constant ulong & seed [[buffer(2)]],                                   \
      constant ulong & numel [[buffer(3)]],                                  \
      device long * err [[buffer(4)]],                                       \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_standard_gamma_" #DTYPE)]] kernel void          \
  dist_standard_gamma_kernel<DTYPE>(                                         \
      const device DTYPE * alpha [[buffer(0)]],                              \
      device DTYPE * out [[buffer(1)]],                                      \
      constant ulong & seed [[buffer(2)]],                                   \
      constant ulong & numel [[buffer(3)]],                                  \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_standard_gamma_grad_" #DTYPE)]] kernel void     \
  dist_standard_gamma_grad_kernel<DTYPE>(                                    \
      const device DTYPE * alpha [[buffer(0)]],                              \
      const device DTYPE * sample [[buffer(1)]],                             \
      device DTYPE * out [[buffer(2)]],                                      \
      constant ulong & numel [[buffer(3)]],                                  \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_binomial_" #DTYPE)]] kernel void                \
  dist_binomial_kernel<DTYPE>(                                               \
      const device DTYPE * count [[buffer(0)]],                              \
      const device DTYPE * prob [[buffer(1)]],                               \
      device DTYPE * out [[buffer(2)]],                                      \
      constant ulong & seed [[buffer(3)]],                                   \
      constant ulong & numel [[buffer(4)]],                                  \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_dirichlet_normalize_" #DTYPE)]] kernel void     \
  dist_dirichlet_normalize_kernel<DTYPE>(                                    \
      device DTYPE * data [[buffer(0)]],                                     \
      const device DTYPE * sums [[buffer(1)]],                               \
      constant ulong & total [[buffer(2)]],                                  \
      constant ulong & cols [[buffer(3)]],                                   \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("dist_dirichlet_grad_" #DTYPE)]] kernel void          \
  dist_dirichlet_grad_kernel<DTYPE>(                                         \
      const device DTYPE * x [[buffer(0)]],                                  \
      const device DTYPE * alpha [[buffer(1)]],                              \
      const device DTYPE * total [[buffer(2)]],                              \
      device DTYPE * out [[buffer(3)]],                                      \
      constant ulong & numel [[buffer(4)]],                                  \
      uint tid [[thread_position_in_grid]]);

REGISTER_SPECIAL_DISTS(float)
REGISTER_SPECIAL_DISTS(half)
REGISTER_SPECIAL_DISTS(bfloat)
