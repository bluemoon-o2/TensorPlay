#include "random.h"
#include "utils.h"
#include <metal_stdlib>

using namespace metal;

// Fused forward dropout: one Philox-4x32-10 round per thread produces 4
// uniforms; each is thresholded against `p_comp = 1 - p` to derive a mask
// element, and the corresponding output is written as `mask ? input * scale :
// 0`. This collapses bernoulli + mask*scale into a single bandwidth-bound
// pass. `cast_to` converts the scalar `0` and the scaled product into the
// destination dtype while preserving complex zero as `T(0, 0)`.
template <typename T>
kernel void dropout_fwd(
    device T* output [[buffer(0)]],
    device bool* mask [[buffer(1)]],
    device const T* input [[buffer(2)]],
    constant float2& params [[buffer(3)]],
    constant long2& seed_base_offset [[buffer(4)]],
    constant uint& numel [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  uint base = tid * 4;
  if (base >= numel) {
    return;
  }
  uint4 raw =
      p10::metal::philox4::rand(seed_base_offset.x, seed_base_offset.y + tid);
  float p_comp = params.x;
  float scale = params.y;
  uint count = min(4u, numel - base);
  for (uint i = 0; i < count; ++i) {
    float u = p10::metal::detail::uint32_to_uniform_float(raw[i]);
    bool m = u < p_comp;
    mask[base + i] = m;
    output[base + i] = p10::metal::cast_to<T>(m ? input[base + i] * scale : 0);
  }
}

// Backward: grad_input = mask ? grad * scale : 0.
// Processes 4 contiguous elements per thread in a single streaming pass.
template <typename T>
kernel void dropout_bwd(
    device T* grad_input [[buffer(0)]],
    device const T* grad_output [[buffer(1)]],
    device const bool* mask [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& numel [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  uint base = tid * 4;
  if (base >= numel) {
    return;
  }
  uint count = min(4u, numel - base);
  for (uint i = 0; i < count; ++i) {
    grad_input[base + i] = p10::metal::cast_to<T>(
        mask[base + i] ? grad_output[base + i] * scale : 0);
  }
}

// Generates a 0.0f / 1.0f float32 Bernoulli mask using Philox-4x32-10.
// Used by feature dropout so the small (N, C) mask stays on GPU with zero
// extra fill/cast passes.
kernel void dropout_bernoulli_mask_f32(
    device float* mask [[buffer(0)]],
    constant float& keep_prob [[buffer(1)]],
    constant long2& seed_base_offset [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const uint base = tid * 4u;
  if (base >= numel) {
    return;
  }
  const uint4 raw =
      p10::metal::philox4::rand(seed_base_offset.x, seed_base_offset.y + tid);
  const uint count = min(4u, numel - base);
  for (uint i = 0u; i < count; ++i) {
    const float u = p10::metal::detail::uint32_to_uniform_float(raw[i]);
    mask[base + i] = (u < keep_prob) ? 1.0f : 0.0f;
  }
}

// Channel-broadcast feature dropout apply (forward and backward):
// out[i] = T(float(in[i]) * mask[i / inner] * scale).
template <typename T>
kernel void feature_dropout_apply(
    device T* output [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant ulong2& dims [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong numel = dims.x;
  const ulong inner = dims.y;
  const ulong base = ulong(tid) * 4ul;
  if (base >= numel) {
    return;
  }
  const uint count = uint(min(4ul, numel - base));
  for (uint i = 0u; i < count; ++i) {
    const ulong idx = base + ulong(i);
    const float w = mask[idx / inner] * scale;
    output[idx] = static_cast<T>(static_cast<float>(input[idx]) * w);
  }
}

// Fused alpha dropout forward: draws Philox uniforms, writes the float32
// keep mask (0.0 / 1.0), and applies the variance-preserving affine transform:
//   out = mask * (x * a + alpha * a) + alpha * a * (p - 1).
// params = (keep_prob, a, alpha_a, drop_bias).
template <typename T>
kernel void alpha_dropout_fwd(
    device T* output [[buffer(0)]],
    device float* mask [[buffer(1)]],
    device const T* input [[buffer(2)]],
    constant float4& params [[buffer(3)]],
    constant long2& seed_base_offset [[buffer(4)]],
    constant uint& numel [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const uint base = tid * 4u;
  if (base >= numel) {
    return;
  }
  const uint4 raw =
      p10::metal::philox4::rand(seed_base_offset.x, seed_base_offset.y + tid);
  const float keep_prob = params.x;
  const float a = params.y;
  const float alpha_a = params.z;
  const float drop_bias = params.w;
  const uint count = min(4u, numel - base);
  for (uint i = 0u; i < count; ++i) {
    const float u = p10::metal::detail::uint32_to_uniform_float(raw[i]);
    const float m = (u < keep_prob) ? 1.0f : 0.0f;
    mask[base + i] = m;
    const float x = static_cast<float>(input[base + i]);
    const float y = m * (x * a + alpha_a) + drop_bias;
    output[base + i] = static_cast<T>(y);
  }
}

// Alpha dropout backward: grad_input = grad_output * mask * a.
template <typename T>
kernel void alpha_dropout_bwd(
    device T* grad_input [[buffer(0)]],
    device const T* grad_output [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant float& a [[buffer(3)]],
    constant uint& numel [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const uint base = tid * 4u;
  if (base >= numel) {
    return;
  }
  const uint count = min(4u, numel - base);
  for (uint i = 0u; i < count; ++i) {
    const uint idx = base + i;
    grad_input[idx] =
        static_cast<T>(static_cast<float>(grad_output[idx]) * mask[idx] * a);
  }
}

#define REGISTER_DROPOUT(DTYPE)                             \
  template [[host_name("dropout_fwd_" #DTYPE)]] kernel void \
  dropout_fwd<DTYPE>(                                       \
      device DTYPE*,                                        \
      device bool*,                                         \
      device const DTYPE*,                                  \
      constant float2&,                                     \
      constant long2&,                                      \
      constant uint&,                                       \
      uint);                                                \
  template [[host_name("dropout_bwd_" #DTYPE)]] kernel void \
  dropout_bwd<DTYPE>(                                       \
      device DTYPE*,                                        \
      device const DTYPE*,                                  \
      device const bool*,                                   \
      constant float&,                                      \
      constant uint&,                                       \
      uint)

#define REGISTER_REAL_DROPOUT(DTYPE)                                    \
  template [[host_name("feature_dropout_apply_" #DTYPE)]] kernel void   \
  feature_dropout_apply<DTYPE>(                                         \
      device DTYPE*,                                                    \
      device const DTYPE*,                                              \
      device const float*,                                              \
      constant float&,                                                  \
      constant ulong2&,                                                 \
      uint);                                                            \
  template [[host_name("alpha_dropout_fwd_" #DTYPE)]] kernel void       \
  alpha_dropout_fwd<DTYPE>(                                             \
      device DTYPE*,                                                    \
      device float*,                                                    \
      device const DTYPE*,                                              \
      constant float4&,                                                 \
      constant long2&,                                                  \
      constant uint&,                                                   \
      uint);                                                            \
  template [[host_name("alpha_dropout_bwd_" #DTYPE)]] kernel void       \
  alpha_dropout_bwd<DTYPE>(                                             \
      device DTYPE*,                                                    \
      device const DTYPE*,                                              \
      device const float*,                                              \
      constant float&,                                                  \
      constant uint&,                                                   \
      uint)

REGISTER_DROPOUT(float);
REGISTER_DROPOUT(half);
REGISTER_DROPOUT(bfloat);
REGISTER_DROPOUT(float2);
REGISTER_DROPOUT(half2);

REGISTER_REAL_DROPOUT(float);
REGISTER_REAL_DROPOUT(half);
REGISTER_REAL_DROPOUT(bfloat);
