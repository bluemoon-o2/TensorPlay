// Fused Adam / AdamW / SGD multi-tensor optimizer kernels, multi-tensor
// foreach norm / grad-clip / scale / zero kernels, and sequence LSTM
// backward / bidirectional helpers.

#include <metal_array>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using metal::max;
bfloat max(bfloat a, bfloat b) {
  return a > b ? a : b;
}

enum ADAM_MODE : uint8_t { ORIGINAL = 0, ADAMW = 1 };

inline float4 adam_step_vec4_impl(
    float4 p,
    float4 g,
    thread float4& ea_io,
    thread float4& es_io,
    const float lr,
    const float beta1,
    const float beta2,
    const float weight_decay,
    const float eps,
    const uint8_t maximize,
    const float step_size,
    const float inv_bc2_sqrt,
    const bool is_adamw) {
  if (maximize) {
    g = -g;
  }
  if (weight_decay != 0.0f) {
    if (is_adamw) {
      p -= (lr * weight_decay) * p;
    } else {
      g += weight_decay * p;
    }
  }
  const float one_m_b1 = 1.0f - beta1;
  const float one_m_b2 = 1.0f - beta2;
  const float4 ea = metal::fma(float4(beta1), ea_io, one_m_b1 * g);
  const float4 es = metal::fma(float4(beta2), es_io, one_m_b2 * (g * g));
  ea_io = ea;
  es_io = es;
  const float4 denom =
      metal::fma(metal::precise::sqrt(es), float4(inv_bc2_sqrt), float4(eps));
  return p - (step_size * ea) / denom;
}

inline float4 sgd_step_vec4_impl(
    float4 p,
    float4 g,
    const float weight_decay,
    const float lr,
    const uint8_t maximize) {
  if (maximize) {
    g = -g;
  }
  if (weight_decay != 0.0f) {
    g += weight_decay * p;
  }
  return p - lr * g;
}

inline float4 sgd_mom_step_vec4_impl(
    float4 p,
    float4 g,
    thread float4& buf_io,
    const float weight_decay,
    const float momentum,
    const float lr,
    const float dampening,
    const uint8_t nesterov,
    const uint8_t maximize,
    const uint8_t is_first_step) {
  if (maximize) {
    g = -g;
  }
  if (weight_decay != 0.0f) {
    g += weight_decay * p;
  }
  const float4 buf = is_first_step
      ? g
      : metal::fma(float4(momentum), buf_io, (1.0f - dampening) * g);
  buf_io = buf;
  if (nesterov) {
    g += momentum * buf;
  } else {
    g = buf;
  }
  return p - lr * g;
}

template <typename T, ADAM_MODE adam_mode>
inline void adam_math_amsgrad_precomputed(
    device T& param,
    device T& grad,
    device T& exp_avg,
    device T& exp_avg_sq,
    device T& max_exp_avg_sq,
    const float lr,
    const float beta1,
    const float beta2,
    const float weight_decay,
    const float eps,
    const uint8_t maximize,
    const float step_size,
    const float inv_bias_correction2_sqrt,
    device const float* grad_scale) {
  float g = static_cast<float>(grad);
  if (grad_scale) {
    g /= *grad_scale;
    grad = static_cast<T>(g);
  }

  if (maximize) {
    g = -g;
  }

  float p = static_cast<float>(param);
  if (weight_decay != 0.0f) {
    switch (adam_mode) {
      case ADAM_MODE::ORIGINAL:
        g += p * weight_decay;
        break;
      case ADAM_MODE::ADAMW:
        p -= lr * weight_decay * p;
        break;
    }
  }

  const float ea = beta1 * static_cast<float>(exp_avg) + (1.0f - beta1) * g;
  const float es = beta2 * static_cast<float>(exp_avg_sq) + (1.0f - beta2) * g * g;
  exp_avg = static_cast<T>(ea);
  exp_avg_sq = static_cast<T>(es);

  const float max_es = metal::max(static_cast<float>(max_exp_avg_sq), es);
  max_exp_avg_sq = static_cast<T>(max_es);

  const float denom =
      (metal::precise::sqrt(max_es) * inv_bias_correction2_sqrt) + eps;
  p -= step_size * ea / denom;
  param = static_cast<T>(p);
}

template <typename T, ADAM_MODE adam_mode>
inline void adam_math_precomputed(
    device T& param,
    device T& grad,
    device T& exp_avg,
    device T& exp_avg_sq,
    const float lr,
    const float beta1,
    const float beta2,
    const float weight_decay,
    const float eps,
    const uint8_t maximize,
    const float step_size,
    const float inv_bias_correction2_sqrt,
    device const float* grad_scale) {
  float g = static_cast<float>(grad);
  if (grad_scale) {
    g /= *grad_scale;
    grad = static_cast<T>(g);
  }

  if (maximize) {
    g = -g;
  }

  float p = static_cast<float>(param);
  if (weight_decay != 0.0f) {
    switch (adam_mode) {
      case ADAM_MODE::ORIGINAL:
        g += p * weight_decay;
        break;
      case ADAM_MODE::ADAMW:
        p -= lr * weight_decay * p;
        break;
    }
  }

  const float ea = beta1 * static_cast<float>(exp_avg) + (1.0f - beta1) * g;
  const float es = beta2 * static_cast<float>(exp_avg_sq) + (1.0f - beta2) * g * g;
  exp_avg = static_cast<T>(ea);
  exp_avg_sq = static_cast<T>(es);

  const float denom =
      (metal::precise::sqrt(es) * inv_bias_correction2_sqrt) + eps;
  p -= step_size * ea / denom;
  param = static_cast<T>(p);
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
inline void adam_math_amsgrad(
    device T& param,
    device T& grad,
    device T& exp_avg,
    device T& exp_avg_sq,
    device T& max_exp_avg_sq,
    device state_steps_t& state_steps,
    const float lr,
    const float beta1,
    const float beta2,
    const float weight_decay,
    const float eps,
    const uint8_t maximize,
    device const float* grad_scale) {
  const float casted_state_steps = static_cast<float>(state_steps);
  const float bias_correction1 =
      1.0f - metal::precise::pow(beta1, casted_state_steps);
  const float step_size = lr / bias_correction1;
  const float bias_correction2 =
      1.0f - metal::precise::pow(beta2, casted_state_steps);
  const float inv_bc2_sqrt = 1.0f / metal::precise::sqrt(bias_correction2);
  adam_math_amsgrad_precomputed<T, adam_mode>(
      param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, lr, beta1, beta2,
      weight_decay, eps, maximize, step_size, inv_bc2_sqrt, grad_scale);
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
inline void adam_math(
    device T& param,
    device T& grad,
    device T& exp_avg,
    device T& exp_avg_sq,
    device state_steps_t& state_steps,
    const float lr,
    const float beta1,
    const float beta2,
    const float weight_decay,
    const float eps,
    const uint8_t maximize,
    device const float* grad_scale) {
  const float casted_state_steps = static_cast<float>(state_steps);
  const float bias_correction1 =
      1.0f - metal::precise::pow(beta1, casted_state_steps);
  const float step_size = lr / bias_correction1;
  const float bias_correction2 =
      1.0f - metal::precise::pow(beta2, casted_state_steps);
  const float inv_bc2_sqrt = 1.0f / metal::precise::sqrt(bias_correction2);
  adam_math_precomputed<T, adam_mode>(
      param, grad, exp_avg, exp_avg_sq, lr, beta1, beta2, weight_decay, eps,
      maximize, step_size, inv_bc2_sqrt, grad_scale);
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
kernel void fused_adam_amsgrad_single(
    device T* param [[buffer(0)]],
    device T* grad [[buffer(1)]],
    device T* exp_avg [[buffer(2)]],
    device T* exp_avg_sq [[buffer(3)]],
    device T* max_exp_avg_sq [[buffer(4)]],
    device state_steps_t* state_steps [[buffer(5)]],
    constant float& lr [[buffer(6)]],
    constant float& beta1 [[buffer(7)]],
    constant float& beta2 [[buffer(8)]],
    constant float& weight_decay [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    constant uint8_t& maximize [[buffer(11)]],
    device const float* grad_scale [[buffer(12)]],
    device const float* found_inf [[buffer(13)]],
    uint tid [[thread_position_in_grid]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  adam_math_amsgrad<T, state_steps_t, adam_mode>(
      param[tid],
      grad[tid],
      exp_avg[tid],
      exp_avg_sq[tid],
      max_exp_avg_sq[tid],
      state_steps[0],
      lr,
      beta1,
      beta2,
      weight_decay,
      eps,
      maximize,
      grad_scale);
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
kernel void fused_adam_single(
    device T* param [[buffer(0)]],
    device T* grad [[buffer(1)]],
    device T* exp_avg [[buffer(2)]],
    device T* exp_avg_sq [[buffer(3)]],
    device state_steps_t* state_steps [[buffer(4)]],
    constant float& lr [[buffer(5)]],
    constant float& beta1 [[buffer(6)]],
    constant float& beta2 [[buffer(7)]],
    constant float& weight_decay [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant uint8_t& maximize [[buffer(10)]],
    device const float* grad_scale [[buffer(11)]],
    device const float* found_inf [[buffer(12)]],
    uint tid [[thread_position_in_grid]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  adam_math<T, state_steps_t, adam_mode>(
      param[tid],
      grad[tid],
      exp_avg[tid],
      exp_avg_sq[tid],
      state_steps[0],
      lr,
      beta1,
      beta2,
      weight_decay,
      eps,
      maximize,
      grad_scale);
}

#define REGISTER_FUSED_SINGLE(                                              \
    DTYPE, ADAM_MODE_DTYPE, HOST_NAME, KERNEL_NAME, AMSGRAD)                \
  template [[host_name(#HOST_NAME "_" #DTYPE "_float")]] kernel void        \
  KERNEL_NAME<DTYPE, float, ADAM_MODE_DTYPE>(                               \
      device DTYPE* param [[buffer(0)]],                                    \
      device DTYPE* grad [[buffer(1)]],                                     \
      device DTYPE* exp_avg [[buffer(2)]],                                   \
      device DTYPE* exp_avg_sq [[buffer(3)]],                                \
      device DTYPE* max_exp_avg_sq [[buffer(4)]],                           \
      device float* state_steps [[buffer(5)]],                                \
      constant float& lr [[buffer(6)]],                                       \
      constant float& beta1 [[buffer(7)]],                                   \
      constant float& beta2 [[buffer(8)]],                                   \
      constant float& weight_decay [[buffer(9)]],                            \
      constant float& eps [[buffer(10)]],                                    \
      constant uint8_t& maximize [[buffer(11)]],                            \
      device const float* grad_scale [[buffer(12)]],                       \
      device const float* found_inf [[buffer(13)]],                       \
      uint tid [[thread_position_in_grid]])

#define REGISTER_FUSED_ADAM_OP(D1)                       \
  template [[host_name("fused_adam_" #D1 "_float")]]     \
  kernel void fused_adam_single<D1, float, ADAM_MODE::ORIGINAL>(            \
      device D1* param [[buffer(0)]],                                       \
      device D1* grad [[buffer(1)]],                                        \
      device D1* exp_avg [[buffer(2)]],                                    \
      device D1* exp_avg_sq [[buffer(3)]],                                \
      device float* state_steps [[buffer(4)]],                               \
      constant float& lr [[buffer(5)]],                                      \
      constant float& beta1 [[buffer(6)]],                                    \
      constant float& beta2 [[buffer(7)]],                                   \
      constant float& weight_decay [[buffer(8)]],                            \
      constant float& eps [[buffer(9)]],                                     \
      constant uint8_t& maximize [[buffer(10)]],                            \
      device const float* grad_scale [[buffer(11)]],                       \
      device const float* found_inf [[buffer(12)]],                       \
      uint tid [[thread_position_in_grid]])

// clang-format on
#define REGISTER_FUSED_ADAM_AMSGRAD_OP(D1) \
  template [[host_name("fused_adam_amsgrad_" #D1 "_float")]] \
  kernel void fused_adam_amsgrad_single<D1, float, ADAM_MODE::ORIGINAL>( \
      device D1* param [[buffer(0)]], device D1* grad [[buffer(1)]], \
      device D1* exp_avg [[buffer(2)]], device D1* exp_avg_sq [[buffer(3)]], \
      device D1* max_exp_avg_sq [[buffer(4)]], device float* state_steps [[buffer(5)]], \
      constant float& lr [[buffer(6)]], constant float& beta1 [[buffer(7)]], \
      constant float& beta2 [[buffer(8)]], constant float& weight_decay [[buffer(9)]], \
      constant float& eps [[buffer(10)]], constant uint8_t& maximize [[buffer(11)]], \
      device const float* grad_scale [[buffer(12)]], device const float* found_inf [[buffer(13)]], \
      uint tid [[thread_position_in_grid]])

#define REGISTER_FUSED_ADAMW_AMSGRAD_OP(D1) \
  template [[host_name("fused_adamw_amsgrad_" #D1 "_float")]] \
  kernel void fused_adam_amsgrad_single<D1, float, ADAM_MODE::ADAMW>( \
      device D1* param [[buffer(0)]], device D1* grad [[buffer(1)]], \
      device D1* exp_avg [[buffer(2)]], device D1* exp_avg_sq [[buffer(3)]], \
      device D1* max_exp_avg_sq [[buffer(4)]], device float* state_steps [[buffer(5)]], \
      constant float& lr [[buffer(6)]], constant float& beta1 [[buffer(7)]], \
      constant float& beta2 [[buffer(8)]], constant float& weight_decay [[buffer(9)]], \
      constant float& eps [[buffer(10)]], constant uint8_t& maximize [[buffer(11)]], \
      device const float* grad_scale [[buffer(12)]], device const float* found_inf [[buffer(13)]], \
      uint tid [[thread_position_in_grid]])

#define REGISTER_FUSED_ADAMW_OP(D1) \
  template [[host_name("fused_adamw_" #D1 "_float")]] \
  kernel void fused_adam_single<D1, float, ADAM_MODE::ADAMW>( \
      device D1* param [[buffer(0)]], device D1* grad [[buffer(1)]], \
      device D1* exp_avg [[buffer(2)]], device D1* exp_avg_sq [[buffer(3)]], \
      device float* state_steps [[buffer(4)]], \
      constant float& lr [[buffer(5)]], constant float& beta1 [[buffer(6)]], \
      constant float& beta2 [[buffer(7)]], constant float& weight_decay [[buffer(8)]], \
      constant float& eps [[buffer(9)]], constant uint8_t& maximize [[buffer(10)]], \
      device const float* grad_scale [[buffer(11)]], device const float* found_inf [[buffer(12)]], \
      uint tid [[thread_position_in_grid]])

REGISTER_FUSED_ADAM_OP(float);
REGISTER_FUSED_ADAMW_OP(float);
REGISTER_FUSED_ADAM_AMSGRAD_OP(float);
REGISTER_FUSED_ADAMW_AMSGRAD_OP(float);
REGISTER_FUSED_ADAM_OP(half);
REGISTER_FUSED_ADAMW_OP(half);
REGISTER_FUSED_ADAM_AMSGRAD_OP(half);
REGISTER_FUSED_ADAMW_AMSGRAD_OP(half);
REGISTER_FUSED_ADAM_OP(bfloat);
REGISTER_FUSED_ADAMW_OP(bfloat);
REGISTER_FUSED_ADAM_AMSGRAD_OP(bfloat);
REGISTER_FUSED_ADAMW_AMSGRAD_OP(bfloat);

// ---------------------------------------------------------------------------
// Multi-tensor (foreach) kernels: one dispatch updates up to 64 parameters
// across up to 256 threadgroups (zero-allocation direct gpuAddress tables).
// ---------------------------------------------------------------------------

constexpr constant uint kmaxThreadGroups = 256;
constexpr constant uint kmaxTensors = 64;
constexpr constant uint kChunkSize = 32768;

constexpr constant uint kParamIdx = 0;
constexpr constant uint kGradIdx = kParamIdx + kmaxTensors;
constexpr constant uint kExpAvgIdx = kGradIdx + kmaxTensors;
constexpr constant uint kExpAvgSqIdx = kExpAvgIdx + kmaxTensors;
constexpr constant uint kMaxExpAvgSqIdx = kExpAvgSqIdx + kmaxTensors;
constexpr constant uint kStateStepsIdx = kExpAvgSqIdx + kmaxTensors;
constexpr constant uint kStateStepsIdxForAmsgrad =
    kMaxExpAvgSqIdx + kmaxTensors;

template <typename T, typename state_steps_t>
struct AdamArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
  metal::array<device T*, kmaxTensors> exp_avgs [[id(kExpAvgIdx)]];
  metal::array<device T*, kmaxTensors> exp_avg_sqs [[id(kExpAvgSqIdx)]];
  metal::array<device state_steps_t*, kmaxTensors> state_steps
      [[id(kStateStepsIdx)]];
};

template <typename T, typename state_steps_t>
struct AdamAmsgradArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
  metal::array<device T*, kmaxTensors> exp_avgs [[id(kExpAvgIdx)]];
  metal::array<device T*, kmaxTensors> exp_avg_sqs [[id(kExpAvgSqIdx)]];
  metal::array<device T*, kmaxTensors> max_exp_avg_sqs [[id(kMaxExpAvgSqIdx)]];
  metal::array<device state_steps_t*, kmaxTensors> state_steps
      [[id(kStateStepsIdxForAmsgrad)]];
};

struct MetadataArguments {
  uint64_t numels[kmaxTensors];
  uint32_t threadgroup_to_tensor[kmaxThreadGroups];
  uint32_t threadgroup_to_chunk[kmaxThreadGroups];
  float host_steps[kmaxTensors];
  uint64_t aligned_mask;
};

template <ADAM_MODE adam_mode, typename T>
inline void adam_chunk_exec(
    device T* param,
    device T* grad,
    device T* exp_avg,
    device T* exp_avg_sq,
    const uint32_t chunk_len,
    const bool aligned16,
    const float lr,
    const float beta1,
    const float beta2,
    const float weight_decay,
    const float eps,
    const uint8_t maximize,
    const float step_size,
    const float inv_bc2_sqrt,
    device const float* grad_scale,
    const uint tid,
    const uint tptg) {
  (void)aligned16;
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    adam_math_precomputed<T, adam_mode>(
        param[i],
        grad[i],
        exp_avg[i],
        exp_avg_sq[i],
        lr,
        beta1,
        beta2,
        weight_decay,
        eps,
        maximize,
        step_size,
        inv_bc2_sqrt,
        grad_scale);
  }
}

template <ADAM_MODE adam_mode>
inline void adam_chunk_exec(
    device float* param,
    device float* grad,
    device float* exp_avg,
    device float* exp_avg_sq,
    const uint32_t chunk_len,
    const bool aligned16,
    const float lr,
    const float beta1,
    const float beta2,
    const float weight_decay,
    const float eps,
    const uint8_t maximize,
    const float step_size,
    const float inv_bc2_sqrt,
    device const float* grad_scale,
    const uint tid,
    const uint tptg) {
  if (aligned16 && !grad_scale && chunk_len >= 4u) {
    const uint32_t n4 = chunk_len >> 2u;
    device float4* p4 = reinterpret_cast<device float4*>(param);
    device const float4* g4 = reinterpret_cast<device const float4*>(grad);
    device float4* ea4 = reinterpret_cast<device float4*>(exp_avg);
    device float4* es4 = reinterpret_cast<device float4*>(exp_avg_sq);
    const bool is_adamw = (adam_mode == ADAM_MODE::ADAMW);
    for (uint32_t i4 = tid; i4 < n4; i4 += tptg) {
      float4 ea = ea4[i4];
      float4 es = es4[i4];
      p4[i4] = adam_step_vec4_impl(
          p4[i4], g4[i4], ea, es, lr, beta1, beta2, weight_decay, eps,
          maximize, step_size, inv_bc2_sqrt, is_adamw);
      ea4[i4] = ea;
      es4[i4] = es;
    }
    const uint32_t tail = n4 << 2u;
    if (tail + tid < chunk_len) {
      const uint32_t i = tail + tid;
      adam_math_precomputed<float, adam_mode>(
          param[i], grad[i], exp_avg[i], exp_avg_sq[i], lr, beta1, beta2,
          weight_decay, eps, maximize, step_size, inv_bc2_sqrt, grad_scale);
    }
    return;
  }
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    adam_math_precomputed<float, adam_mode>(
        param[i],
        grad[i],
        exp_avg[i],
        exp_avg_sq[i],
        lr,
        beta1,
        beta2,
        weight_decay,
        eps,
        maximize,
        step_size,
        inv_bc2_sqrt,
        grad_scale);
  }
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
kernel void fused_adam_multi(
    constant AdamArguments<T, state_steps_t>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant float& lr [[buffer(2)]],
    constant float& beta1 [[buffer(3)]],
    constant float& beta2 [[buffer(4)]],
    constant float& weight_decay [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint8_t& maximize [[buffer(7)]],
    device const float* grad_scale [[buffer(8)]],
    device const float* found_inf [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = metadata_args.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  const auto step_count = args.state_steps[tensor_loc];

  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;
  auto exp_avg = args.exp_avgs[tensor_loc] + chunk_offset;
  auto exp_avg_sq = args.exp_avg_sqs[tensor_loc] + chunk_offset;

  const float casted_step = step_count
      ? static_cast<float>(*step_count)
      : metadata_args.host_steps[tensor_loc];
  const float bias_correction1 =
      1.0f - metal::precise::pow(beta1, casted_step);
  const float step_size = lr / bias_correction1;
  const float bias_correction2 =
      1.0f - metal::precise::pow(beta2, casted_step);
  const float inv_bc2_sqrt = 1.0f / metal::precise::sqrt(bias_correction2);
  const bool aligned16 =
      ((metadata_args.aligned_mask >> tensor_loc) & 1ULL) != 0ULL;

  adam_chunk_exec<adam_mode>(
      param, grad, exp_avg, exp_avg_sq, chunk_len, aligned16, lr, beta1, beta2,
      weight_decay, eps, maximize, step_size, inv_bc2_sqrt, grad_scale, tid,
      tptg);
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
kernel void fused_adam_amsgrad_multi(
    constant AdamAmsgradArguments<T, state_steps_t>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant float& lr [[buffer(2)]],
    constant float& beta1 [[buffer(3)]],
    constant float& beta2 [[buffer(4)]],
    constant float& weight_decay [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint8_t& maximize [[buffer(7)]],
    device const float* grad_scale [[buffer(8)]],
    device const float* found_inf [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = metadata_args.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  const auto step_count = args.state_steps[tensor_loc];

  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;
  auto exp_avg = args.exp_avgs[tensor_loc] + chunk_offset;
  auto exp_avg_sq = args.exp_avg_sqs[tensor_loc] + chunk_offset;
  auto max_exp_avg_sq = args.max_exp_avg_sqs[tensor_loc] + chunk_offset;

  const float casted_step = step_count
      ? static_cast<float>(*step_count)
      : metadata_args.host_steps[tensor_loc];
  const float bias_correction1 =
      1.0f - metal::precise::pow(beta1, casted_step);
  const float step_size = lr / bias_correction1;
  const float bias_correction2 =
      1.0f - metal::precise::pow(beta2, casted_step);
  const float inv_bc2_sqrt = 1.0f / metal::precise::sqrt(bias_correction2);

  for (uint32_t i_start = tid; i_start < chunk_len; i_start += tptg) {
    adam_math_amsgrad_precomputed<T, adam_mode>(
        *(param + i_start),
        *(grad + i_start),
        *(exp_avg + i_start),
        *(exp_avg_sq + i_start),
        *(max_exp_avg_sq + i_start),
        lr,
        beta1,
        beta2,
        weight_decay,
        eps,
        maximize,
        step_size,
        inv_bc2_sqrt,
        grad_scale);
  }
}

#define REGISTER_FUSED_MULTI(DTYPE, KERNEL_NAME, HOST_NAME, ARGS_TYPE,      \
                              ADAM_MODE_DTYPE)                               \
  template [[host_name(#HOST_NAME "_" #DTYPE "_float")]] kernel void        \
  KERNEL_NAME<DTYPE, float, ADAM_MODE_DTYPE>(                               \
      constant ARGS_TYPE<DTYPE, float>& args [[buffer(0)]],                 \
      constant MetadataArguments& metadata_args [[buffer(1)]],              \
      constant float& lr [[buffer(2)]],                                    \
      constant float& beta1 [[buffer(3)]],                                \
      constant float& beta2 [[buffer(4)]],                                \
      constant float& weight_decay [[buffer(5)]],                          \
      constant float& eps [[buffer(6)]],                                    \
      constant uint8_t& maximize [[buffer(7)]],                           \
      device const float* grad_scale [[buffer(8)]],                       \
      device const float* found_inf [[buffer(9)]],                        \
      uint tid [[thread_position_in_threadgroup]],                         \
      uint tgid [[threadgroup_position_in_grid]],                          \
      uint tptg [[threads_per_threadgroup]])

#define REGISTER_FUSED_MULTI_ADAM(D1) \
  REGISTER_FUSED_MULTI(D1, fused_adam_multi, fused_adam_multi, AdamArguments, \
                       ADAM_MODE::ORIGINAL)

#define REGISTER_FUSED_MULTI_ADAMW(D1) \
  REGISTER_FUSED_MULTI(D1, fused_adam_multi, fused_adamw_multi, AdamArguments, \
                      ADAM_MODE::ADAMW)

#define REGISTER_FUSED_MULTI_ADAM_AMSGRAD(D1) \
  REGISTER_FUSED_MULTI(D1, fused_adam_amsgrad_multi, fused_adam_amsgrad_multi, \
                       AdamAmsgradArguments, ADAM_MODE::ORIGINAL)

#define REGISTER_FUSED_MULTI_ADAMW_AMSGRAD(D1) \
  REGISTER_FUSED_MULTI(D1, fused_adam_amsgrad_multi, fused_adamw_amsgrad_multi, \
                       AdamAmsgradArguments, ADAM_MODE::ADAMW)

REGISTER_FUSED_MULTI_ADAM(float);
REGISTER_FUSED_MULTI_ADAMW(float);
REGISTER_FUSED_MULTI_ADAM_AMSGRAD(float);
REGISTER_FUSED_MULTI_ADAMW_AMSGRAD(float);
REGISTER_FUSED_MULTI_ADAM(half);
REGISTER_FUSED_MULTI_ADAMW(half);
REGISTER_FUSED_MULTI_ADAM_AMSGRAD(half);
REGISTER_FUSED_MULTI_ADAMW_AMSGRAD(half);
REGISTER_FUSED_MULTI_ADAM(bfloat);
REGISTER_FUSED_MULTI_ADAMW(bfloat);
REGISTER_FUSED_MULTI_ADAM_AMSGRAD(bfloat);
REGISTER_FUSED_MULTI_ADAMW_AMSGRAD(bfloat);

constexpr constant uint kMomentumBufferListIdx = kGradIdx + kmaxTensors;

template <typename T>
struct SgdArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
};

template <typename T>
struct SgdMomentumArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
  metal::array<device T*, kmaxTensors> momentum_buffer_list
      [[id(kMomentumBufferListIdx)]];
};

template <typename T>
inline void sgd_momentum_math(
    device T& param,
    device T& grad,
    device T& momentum_buffer,
    const float weight_decay,
    const float momentum,
    const float lr,
    const float dampening,
    const uint8_t nesterov,
    const uint8_t maximize,
    const uint8_t is_first_step,
    device const float* grad_scale) {
  float g = static_cast<float>(grad);
  if (grad_scale) {
    g /= *grad_scale;
    grad = static_cast<T>(g);
  }
  if (maximize) {
    g = -g;
  }
  float p = static_cast<float>(param);
  if (weight_decay != 0.0f) {
    g += weight_decay * p;
  }

  const float buf = is_first_step
      ? g
      : (momentum * static_cast<float>(momentum_buffer) +
         (1.0f - dampening) * g);
  momentum_buffer = static_cast<T>(buf);
  if (nesterov) {
    g += momentum * buf;
  } else {
    g = buf;
  }

  param = static_cast<T>(p - lr * g);
}

template <typename T>
inline void sgd_math(device T& param,
                     device T& grad,
                     const float weight_decay,
                     const float lr,
                     const uint8_t maximize,
                     device const float* grad_scale) {
  float g = static_cast<float>(grad);
  if (grad_scale) {
    g /= *grad_scale;
    grad = static_cast<T>(g);
  }
  if (maximize) {
    g = -g;
  }
  float p = static_cast<float>(param);
  if (weight_decay != 0.0f) {
    g += weight_decay * p;
  }

  param = static_cast<T>(p - lr * g);
}

template <typename T>
inline void sgd_chunk_exec(
    device T* param,
    device T* grad,
    const uint32_t chunk_len,
    const bool aligned16,
    const float weight_decay,
    const float lr,
    const uint8_t maximize,
    device const float* grad_scale,
    const uint tid,
    const uint tptg) {
  (void)aligned16;
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    sgd_math<T>(param[i], grad[i], weight_decay, lr, maximize, grad_scale);
  }
}

inline void sgd_chunk_exec(
    device float* param,
    device float* grad,
    const uint32_t chunk_len,
    const bool aligned16,
    const float weight_decay,
    const float lr,
    const uint8_t maximize,
    device const float* grad_scale,
    const uint tid,
    const uint tptg) {
  if (aligned16 && !grad_scale && chunk_len >= 4u) {
    const uint32_t n4 = chunk_len >> 2u;
    device float4* p4 = reinterpret_cast<device float4*>(param);
    device const float4* g4 = reinterpret_cast<device const float4*>(grad);
    for (uint32_t i4 = tid; i4 < n4; i4 += tptg) {
      p4[i4] = sgd_step_vec4_impl(p4[i4], g4[i4], weight_decay, lr, maximize);
    }
    const uint32_t tail = n4 << 2u;
    if (tail + tid < chunk_len) {
      const uint32_t i = tail + tid;
      sgd_math<float>(param[i], grad[i], weight_decay, lr, maximize, grad_scale);
    }
    return;
  }
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    sgd_math<float>(param[i], grad[i], weight_decay, lr, maximize, grad_scale);
  }
}

template <typename T>
inline void sgd_mom_chunk_exec(
    device T* param,
    device T* grad,
    device T* momentum_buffer,
    const uint32_t chunk_len,
    const bool aligned16,
    const float weight_decay,
    const float momentum,
    const float lr,
    const float dampening,
    const uint8_t nesterov,
    const uint8_t maximize,
    const uint8_t is_first_step,
    device const float* grad_scale,
    const uint tid,
    const uint tptg) {
  (void)aligned16;
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    sgd_momentum_math<T>(param[i], grad[i], momentum_buffer[i], weight_decay,
                         momentum, lr, dampening, nesterov, maximize,
                         is_first_step, grad_scale);
  }
}

inline void sgd_mom_chunk_exec(
    device float* param,
    device float* grad,
    device float* momentum_buffer,
    const uint32_t chunk_len,
    const bool aligned16,
    const float weight_decay,
    const float momentum,
    const float lr,
    const float dampening,
    const uint8_t nesterov,
    const uint8_t maximize,
    const uint8_t is_first_step,
    device const float* grad_scale,
    const uint tid,
    const uint tptg) {
  if (aligned16 && !grad_scale && chunk_len >= 4u) {
    const uint32_t n4 = chunk_len >> 2u;
    device float4* p4 = reinterpret_cast<device float4*>(param);
    device const float4* g4 = reinterpret_cast<device const float4*>(grad);
    device float4* b4 = reinterpret_cast<device float4*>(momentum_buffer);
    for (uint32_t i4 = tid; i4 < n4; i4 += tptg) {
      float4 bv = b4[i4];
      p4[i4] = sgd_mom_step_vec4_impl(
          p4[i4], g4[i4], bv, weight_decay, momentum, lr, dampening, nesterov,
          maximize, is_first_step);
      b4[i4] = bv;
    }
    const uint32_t tail = n4 << 2u;
    if (tail + tid < chunk_len) {
      const uint32_t i = tail + tid;
      sgd_momentum_math<float>(
          param[i], grad[i], momentum_buffer[i], weight_decay, momentum, lr,
          dampening, nesterov, maximize, is_first_step, grad_scale);
    }
    return;
  }
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    sgd_momentum_math<float>(
        param[i], grad[i], momentum_buffer[i], weight_decay, momentum, lr,
        dampening, nesterov, maximize, is_first_step, grad_scale);
  }
}

template <typename T>
kernel void fused_sgd(
    constant SgdArguments<T>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant float& weight_decay [[buffer(2)]],
    constant float& lr [[buffer(3)]],
    constant uint8_t& maximize [[buffer(4)]],
    device const float* grad_scale [[buffer(5)]],
    device const float* found_inf [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = metadata_args.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  const bool aligned16 =
      ((metadata_args.aligned_mask >> tensor_loc) & 1ULL) != 0ULL;

  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;

  sgd_chunk_exec(param, grad, chunk_len, aligned16, weight_decay, lr, maximize,
                 grad_scale, tid, tptg);
}

template <typename T>
kernel void fused_sgd(
    constant SgdMomentumArguments<T>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant float& weight_decay [[buffer(2)]],
    constant float& momentum [[buffer(3)]],
    constant float& lr [[buffer(4)]],
    constant float& dampening [[buffer(5)]],
    constant uint8_t& nesterov [[buffer(6)]],
    constant uint8_t& maximize [[buffer(7)]],
    constant uint8_t& is_first_step [[buffer(8)]],
    device const float* grad_scale [[buffer(9)]],
    device const float* found_inf [[buffer(10)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = metadata_args.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  const bool aligned16 =
      ((metadata_args.aligned_mask >> tensor_loc) & 1ULL) != 0ULL;

  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;
  auto momentum_buffer_list =
      args.momentum_buffer_list[tensor_loc] + chunk_offset;

  sgd_mom_chunk_exec(param, grad, momentum_buffer_list, chunk_len, aligned16,
                     weight_decay, momentum, lr, dampening, nesterov, maximize,
                     is_first_step, grad_scale, tid, tptg);
}

// One parameter per launch, bound directly rather than through an argument
// struct.  These need no argument encoder, so they also run on a GPU image that
// has none.
template <typename T>
kernel void fused_sgd_single(
    device T* param [[buffer(0)]],
    device T* grad [[buffer(1)]],
    constant float& weight_decay [[buffer(2)]],
    constant float& lr [[buffer(3)]],
    constant uint8_t& maximize [[buffer(4)]],
    device const float* grad_scale [[buffer(5)]],
    device const float* found_inf [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  sgd_math<T>(param[tid], grad[tid], weight_decay, lr, maximize, grad_scale);
}

template <typename T>
kernel void fused_sgd_momentum_single(
    device T* param [[buffer(0)]],
    device T* grad [[buffer(1)]],
    device T* momentum_buffer [[buffer(2)]],
    constant float& weight_decay [[buffer(3)]],
    constant float& momentum [[buffer(4)]],
    constant float& lr [[buffer(5)]],
    constant float& dampening [[buffer(6)]],
    constant uint8_t& nesterov [[buffer(7)]],
    constant uint8_t& maximize [[buffer(8)]],
    constant uint8_t& is_first_step [[buffer(9)]],
    device const float* grad_scale [[buffer(10)]],
    device const float* found_inf [[buffer(11)]],
    uint tid [[thread_position_in_grid]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  sgd_momentum_math<T>(param[tid], grad[tid], momentum_buffer[tid], weight_decay,
                       momentum, lr, dampening, nesterov, maximize,
                       is_first_step, grad_scale);
}

#define REGISTER_FUSED_SGD_SINGLE_OP(DTYPE)                                 \
  template [[host_name("fused_sgd_single_" #DTYPE)]] kernel void            \
  fused_sgd_single<DTYPE>(                                                  \
      device DTYPE* param [[buffer(0)]],                                    \
      device DTYPE* grad [[buffer(1)]],                                     \
      constant float& weight_decay [[buffer(2)]],                           \
      constant float& lr [[buffer(3)]],                                     \
      constant uint8_t& maximize [[buffer(4)]],                             \
      device const float* grad_scale [[buffer(5)]],                         \
      device const float* found_inf [[buffer(6)]],                          \
      uint tid [[thread_position_in_grid]])

#define REGISTER_FUSED_SGD_MOMENTUM_SINGLE_OP(DTYPE)                        \
  template [[host_name("fused_sgd_momentum_single_" #DTYPE)]] kernel void    \
  fused_sgd_momentum_single<DTYPE>(                                         \
      device DTYPE* param [[buffer(0)]],                                    \
      device DTYPE* grad [[buffer(1)]],                                     \
      device DTYPE* momentum_buffer [[buffer(2)]],                          \
      constant float& weight_decay [[buffer(3)]],                           \
      constant float& momentum [[buffer(4)]],                               \
      constant float& lr [[buffer(5)]],                                     \
      constant float& dampening [[buffer(6)]],                              \
      constant uint8_t& nesterov [[buffer(7)]],                             \
      constant uint8_t& maximize [[buffer(8)]],                             \
      constant uint8_t& is_first_step [[buffer(9)]],                        \
      device const float* grad_scale [[buffer(10)]],                        \
      device const float* found_inf [[buffer(11)]],                         \
      uint tid [[thread_position_in_grid]])

#define REGISTER_FUSED_SGD_OP(DTYPE)                                        \
  template [[host_name("fused_sgd_" #DTYPE)]] kernel void fused_sgd<DTYPE>(  \
      constant SgdArguments<DTYPE>& args [[buffer(0)]],                     \
      constant MetadataArguments& metadata_args [[buffer(1)]],             \
      constant float& weight_decay [[buffer(2)]],                           \
      constant float& lr [[buffer(3)]],                                      \
      constant uint8_t& maximize [[buffer(4)]],                           \
      device const float* grad_scale [[buffer(5)]],                         \
      device const float* found_inf [[buffer(6)]],                          \
      uint tid [[thread_position_in_threadgroup]],                          \
      uint tgid [[threadgroup_position_in_grid]],                           \
      uint tptg [[threads_per_threadgroup]])

#define REGISTER_FUSED_SGD_MOMENTUM_OP(DTYPE)                       \
  template [[host_name("fused_sgd_momentum_" #DTYPE)]] kernel    \
  void fused_sgd<DTYPE>(                                         \
      constant SgdMomentumArguments<DTYPE>& args [[buffer(0)]],  \
      constant MetadataArguments& metadata_args [[buffer(1)]],   \
      constant float& weight_decay [[buffer(2)]],                 \
      constant float& momentum [[buffer(3)]],                     \
      constant float& lr [[buffer(4)]],                           \
      constant float& dampening [[buffer(5)]],                    \
      constant uint8_t& nesterov [[buffer(6)]],                  \
      constant uint8_t& maximize [[buffer(7)]],                 \
      constant uint8_t& is_first_step [[buffer(8)]],             \
      device const float* grad_scale [[buffer(9)]],              \
      device const float* found_inf [[buffer(10)]],               \
      uint tid [[thread_position_in_threadgroup]],                \
      uint tgid [[threadgroup_position_in_grid]],                \
      uint tptg [[threads_per_threadgroup]])

REGISTER_FUSED_SGD_OP(float);
REGISTER_FUSED_SGD_OP(half);
REGISTER_FUSED_SGD_OP(bfloat);
REGISTER_FUSED_SGD_MOMENTUM_OP(float);
REGISTER_FUSED_SGD_MOMENTUM_OP(half);
REGISTER_FUSED_SGD_MOMENTUM_OP(bfloat);
REGISTER_FUSED_SGD_SINGLE_OP(float);
REGISTER_FUSED_SGD_SINGLE_OP(half);
REGISTER_FUSED_SGD_SINGLE_OP(bfloat);
REGISTER_FUSED_SGD_MOMENTUM_SINGLE_OP(float);
REGISTER_FUSED_SGD_MOMENTUM_SINGLE_OP(half);
REGISTER_FUSED_SGD_MOMENTUM_SINGLE_OP(bfloat);

// ---------------------------------------------------------------------------
// Multi-tensor Foreach Norm, Grad Clipping, Scaling, Add-Scalar, and Zero
// Up to 256 tensors and 256 threadgroups per dispatch via setBytes (<= 4096 B).
// ---------------------------------------------------------------------------

constexpr constant uint kmaxSingleTensors = 256;
constexpr constant uint kmaxSingleTGs = 256;

template <typename T>
struct ForeachSingleListArguments {
  metal::array<device T*, kmaxSingleTensors> tensors [[id(0)]];
};

// Total size: 2048 + 1024 + 512 + 32 + 16 = 3632 bytes (no implicit padding).
struct ForeachSingleMetadata {
  uint64_t numels[kmaxSingleTensors];
  uint32_t threadgroup_to_chunk[kmaxSingleTGs];
  uint16_t threadgroup_to_tensor[kmaxSingleTGs];
  uint64_t aligned_mask[4];
  uint32_t tg_base_offset;
  uint32_t norm_mode;  // 0=L2, 1=L1, 2=Linf, 3=Lp, 4=L0
  float norm_p;
  uint32_t flags;      // bit0: skip_if_one (for dev scalar scale)
};

inline bool foreach_is_aligned16(constant ForeachSingleMetadata& meta,
                                 uint32_t tensor_loc) {
  return ((meta.aligned_mask[tensor_loc >> 6u] >> (tensor_loc & 63u)) & 1ULL) !=
         0ULL;
}

inline float norm_reduce_block_sum(float val,
                                   uint lane,
                                   uint sg_id,
                                   uint num_sgs,
                                   threadgroup float* shared) {
  float sg_val = metal::simd_sum(val);
  if (lane == 0u) {
    shared[sg_id] = sg_val;
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (sg_id == 0u) {
    float v = (lane < num_sgs) ? shared[lane] : 0.0f;
    total = metal::simd_sum(v);
  }
  return total;
}

inline float norm_reduce_block_max_nan(float val,
                                       uint lane,
                                       uint sg_id,
                                       uint num_sgs,
                                       threadgroup float* shared) {
  const float qnan = as_type<float>(0x7fc00000u);
  const bool sg_nan = metal::simd_any(metal::isnan(val));
  float sg_val = sg_nan ? qnan : metal::simd_max(val);
  if (lane == 0u) {
    shared[sg_id] = sg_val;
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (sg_id == 0u) {
    float v = (lane < num_sgs) ? shared[lane] : 0.0f;
    const bool any_nan = metal::simd_any(metal::isnan(v));
    total = any_nan ? qnan : metal::simd_max(v);
  }
  return total;
}

template <typename T>
inline float foreach_norm_chunk_l2(device const T* ptr,
                                   uint32_t chunk_len,
                                   bool aligned16,
                                   uint tid,
                                   uint tptg) {
  (void)aligned16;
  float acc = 0.0f;
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    const float v = static_cast<float>(ptr[i]);
    acc = metal::fma(v, v, acc);
  }
  return acc;
}

inline float foreach_norm_chunk_l2(device const float* ptr,
                                   uint32_t chunk_len,
                                   bool aligned16,
                                   uint tid,
                                   uint tptg) {
  float acc = 0.0f;
  if (aligned16 && chunk_len >= 4u) {
    const uint32_t n4 = chunk_len >> 2u;
    device const float4* p4 = reinterpret_cast<device const float4*>(ptr);
    float4 v4_acc = float4(0.0f);
    for (uint32_t i4 = tid; i4 < n4; i4 += tptg) {
      const float4 v = p4[i4];
      v4_acc = metal::fma(v, v, v4_acc);
    }
    acc = (v4_acc.x + v4_acc.y) + (v4_acc.z + v4_acc.w);
    const uint32_t tail = n4 << 2u;
    if (tail + tid < chunk_len) {
      const float v = ptr[tail + tid];
      acc = metal::fma(v, v, acc);
    }
    return acc;
  }
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    const float v = ptr[i];
    acc = metal::fma(v, v, acc);
  }
  return acc;
}

template <typename T>
kernel void foreach_norm_partials(
    constant ForeachSingleListArguments<T>& args [[buffer(0)]],
    constant ForeachSingleMetadata& meta [[buffer(1)]],
    device float* partials [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float shared[32];
  const uint32_t tensor_loc = static_cast<uint32_t>(meta.threadgroup_to_tensor[tgid]);
  const uint32_t chunk_idx = meta.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = meta.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  device const T* ptr = args.tensors[tensor_loc] + chunk_offset;

  float acc = 0.0f;
  if (meta.norm_mode == 0u) {
    acc = foreach_norm_chunk_l2(
        ptr, chunk_len, foreach_is_aligned16(meta, tensor_loc), tid, tptg);
    const float total = norm_reduce_block_sum(acc, lane, sg_id, num_sgs, shared);
    if (tid == 0u) {
      partials[meta.tg_base_offset + tgid] = total;
    }
    return;
  }
  if (meta.norm_mode == 1u) {
    for (uint32_t i = tid; i < chunk_len; i += tptg) {
      acc += metal::abs(static_cast<float>(ptr[i]));
    }
    const float total = norm_reduce_block_sum(acc, lane, sg_id, num_sgs, shared);
    if (tid == 0u) {
      partials[meta.tg_base_offset + tgid] = total;
    }
    return;
  }
  if (meta.norm_mode == 2u) {
    bool has_nan = false;
    for (uint32_t i = tid; i < chunk_len; i += tptg) {
      const float v = static_cast<float>(ptr[i]);
      if (metal::isnan(v)) {
        has_nan = true;
      } else {
        const float av = metal::abs(v);
        if (av > acc) {
          acc = av;
        }
      }
    }
    if (has_nan) {
      acc = as_type<float>(0x7fc00000u);
    }
    const float total =
        norm_reduce_block_max_nan(acc, lane, sg_id, num_sgs, shared);
    if (tid == 0u) {
      partials[meta.tg_base_offset + tgid] = total;
    }
    return;
  }
  if (meta.norm_mode == 4u) {
    for (uint32_t i = tid; i < chunk_len; i += tptg) {
      const float v = static_cast<float>(ptr[i]);
      acc += (v != 0.0f) ? 1.0f : 0.0f;
    }
    const float total = norm_reduce_block_sum(acc, lane, sg_id, num_sgs, shared);
    if (tid == 0u) {
      partials[meta.tg_base_offset + tgid] = total;
    }
    return;
  }
  const float p = meta.norm_p;
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    acc += metal::pow(metal::abs(static_cast<float>(ptr[i])), p);
  }
  const float total = norm_reduce_block_sum(acc, lane, sg_id, num_sgs, shared);
  if (tid == 0u) {
    partials[meta.tg_base_offset + tgid] = total;
  }
}

struct ClipFinalizeParams {
  uint32_t total_tgs;
  uint32_t norm_mode;
  float norm_p;
  float max_norm;
  uint32_t write_clip_coef;
  uint32_t pad0;
};

template <typename T>
kernel void clip_grad_norm_finalize(
    device const float* partials [[buffer(0)]],
    device T* total_norm_out [[buffer(1)]],
    device float* clip_coef_out [[buffer(2)]],
    constant ClipFinalizeParams& params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float shared[32];
  float acc = 0.0f;
  if (params.norm_mode == 2u) {
    bool has_nan = false;
    for (uint32_t i = tid; i < params.total_tgs; i += tptg) {
      const float v = partials[i];
      if (metal::isnan(v)) {
        has_nan = true;
      } else if (v > acc) {
        acc = v;
      }
    }
    if (has_nan) {
      acc = as_type<float>(0x7fc00000u);
    }
    acc = norm_reduce_block_max_nan(acc, lane, sg_id, num_sgs, shared);
  } else {
    for (uint32_t i = tid; i < params.total_tgs; i += tptg) {
      acc += partials[i];
    }
    acc = norm_reduce_block_sum(acc, lane, sg_id, num_sgs, shared);
  }
  if (tid == 0u) {
    float total_norm = acc;
    if (params.norm_mode == 0u) {
      total_norm = metal::precise::sqrt(acc);
    } else if (params.norm_mode == 3u) {
      total_norm = metal::precise::pow(acc, 1.0f / params.norm_p);
    }
    total_norm_out[0] = static_cast<T>(total_norm);
    if (params.write_clip_coef != 0u) {
      const float tn_cast = static_cast<float>(static_cast<T>(total_norm));
      const float clip_coef = params.max_norm / (tn_cast + 1e-6f);
      float clamped = (clip_coef < 1.0f) ? clip_coef : 1.0f;
      if (metal::isnan(clip_coef)) {
        clamped = clip_coef;
      }
      clip_coef_out[0] = clamped;
    }
  }
}

struct PerTensorNormFinalizeMeta {
  uint32_t starts[kmaxSingleTensors];
  uint32_t ends[kmaxSingleTensors];
  uint32_t norm_mode;
  float norm_p;
  uint32_t out_base;
  uint32_t pad0;
};

template <typename T>
kernel void foreach_norm_per_tensor_finalize(
    device const float* partials [[buffer(0)]],
    device T* norms_out [[buffer(1)]],
    constant PerTensorNormFinalizeMeta& meta [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float shared[32];
  const uint32_t s = meta.starts[tgid];
  const uint32_t e = meta.ends[tgid];
  float acc = 0.0f;
  if (meta.norm_mode == 2u) {
    bool has_nan = false;
    for (uint32_t i = s + tid; i < e; i += tptg) {
      const float v = partials[i];
      if (metal::isnan(v)) {
        has_nan = true;
      } else if (v > acc) {
        acc = v;
      }
    }
    if (has_nan) {
      acc = as_type<float>(0x7fc00000u);
    }
    acc = norm_reduce_block_max_nan(acc, lane, sg_id, num_sgs, shared);
  } else {
    for (uint32_t i = s + tid; i < e; i += tptg) {
      acc += partials[i];
    }
    acc = norm_reduce_block_sum(acc, lane, sg_id, num_sgs, shared);
  }
  if (tid == 0u) {
    float nrm = acc;
    if (meta.norm_mode == 0u) {
      nrm = metal::precise::sqrt(acc);
    } else if (meta.norm_mode == 3u) {
      nrm = metal::precise::pow(acc, 1.0f / meta.norm_p);
    }
    norms_out[meta.out_base + tgid] = static_cast<T>(nrm);
  }
}

template <typename T>
inline void foreach_mul_chunk_exec(device T* ptr,
                                   uint32_t chunk_len,
                                   bool aligned16,
                                   float scale,
                                   uint tid,
                                   uint tptg) {
  (void)aligned16;
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    ptr[i] = static_cast<T>(static_cast<float>(ptr[i]) * scale);
  }
}

inline void foreach_mul_chunk_exec(device float* ptr,
                                   uint32_t chunk_len,
                                   bool aligned16,
                                   float scale,
                                   uint tid,
                                   uint tptg) {
  if (aligned16 && chunk_len >= 4u) {
    const uint32_t n4 = chunk_len >> 2u;
    device float4* p4 = reinterpret_cast<device float4*>(ptr);
    for (uint32_t i4 = tid; i4 < n4; i4 += tptg) {
      p4[i4] *= scale;
    }
    const uint32_t tail = n4 << 2u;
    if (tail + tid < chunk_len) {
      ptr[tail + tid] *= scale;
    }
    return;
  }
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    ptr[i] *= scale;
  }
}

template <typename T>
kernel void foreach_mul_dev_scalar(
    constant ForeachSingleListArguments<T>& args [[buffer(0)]],
    constant ForeachSingleMetadata& meta [[buffer(1)]],
    device const float* scale_ptr [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const float scale = scale_ptr[0];
  if ((meta.flags & 1u) != 0u && scale == 1.0f) {
    return;
  }
  const uint32_t tensor_loc = static_cast<uint32_t>(meta.threadgroup_to_tensor[tgid]);
  const uint32_t chunk_idx = meta.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = meta.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  device T* ptr = args.tensors[tensor_loc] + chunk_offset;
  foreach_mul_chunk_exec(
      ptr, chunk_len, foreach_is_aligned16(meta, tensor_loc), scale, tid, tptg);
}

template <typename T>
kernel void foreach_mul_host_scalar(
    constant ForeachSingleListArguments<T>& args [[buffer(0)]],
    constant ForeachSingleMetadata& meta [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t tensor_loc = static_cast<uint32_t>(meta.threadgroup_to_tensor[tgid]);
  const uint32_t chunk_idx = meta.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = meta.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  device T* ptr = args.tensors[tensor_loc] + chunk_offset;
  foreach_mul_chunk_exec(
      ptr, chunk_len, foreach_is_aligned16(meta, tensor_loc), scale, tid, tptg);
}

template <typename T>
kernel void foreach_add_host_scalar(
    constant ForeachSingleListArguments<T>& args [[buffer(0)]],
    constant ForeachSingleMetadata& meta [[buffer(1)]],
    constant float& alpha [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t tensor_loc = static_cast<uint32_t>(meta.threadgroup_to_tensor[tgid]);
  const uint32_t chunk_idx = meta.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = meta.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  device T* ptr = args.tensors[tensor_loc] + chunk_offset;
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    ptr[i] = static_cast<T>(static_cast<float>(ptr[i]) + alpha);
  }
}

template <typename T>
inline void foreach_zero_chunk_exec(device T* ptr,
                                    uint32_t chunk_len,
                                    bool aligned16,
                                    uint tid,
                                    uint tptg) {
  (void)aligned16;
  const T zero = static_cast<T>(0.0f);
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    ptr[i] = zero;
  }
}

inline void foreach_zero_chunk_exec(device float* ptr,
                                    uint32_t chunk_len,
                                    bool aligned16,
                                    uint tid,
                                    uint tptg) {
  if (aligned16 && chunk_len >= 4u) {
    const uint32_t n4 = chunk_len >> 2u;
    device float4* p4 = reinterpret_cast<device float4*>(ptr);
    const float4 z4 = float4(0.0f);
    for (uint32_t i4 = tid; i4 < n4; i4 += tptg) {
      p4[i4] = z4;
    }
    const uint32_t tail = n4 << 2u;
    if (tail + tid < chunk_len) {
      ptr[tail + tid] = 0.0f;
    }
    return;
  }
  for (uint32_t i = tid; i < chunk_len; i += tptg) {
    ptr[i] = 0.0f;
  }
}

template <typename T>
kernel void foreach_zero_multi(
    constant ForeachSingleListArguments<T>& args [[buffer(0)]],
    constant ForeachSingleMetadata& meta [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  const uint32_t tensor_loc = static_cast<uint32_t>(meta.threadgroup_to_tensor[tgid]);
  const uint32_t chunk_idx = meta.threadgroup_to_chunk[tgid];
  const uint64_t chunk_offset = static_cast<uint64_t>(chunk_idx) * kChunkSize;
  const uint64_t rem = meta.numels[tensor_loc] - chunk_offset;
  const uint32_t chunk_len =
      static_cast<uint32_t>(rem < kChunkSize ? rem : kChunkSize);
  device T* ptr = args.tensors[tensor_loc] + chunk_offset;
  foreach_zero_chunk_exec(
      ptr, chunk_len, foreach_is_aligned16(meta, tensor_loc), tid, tptg);
}

#define REGISTER_FOREACH_CLIP_OPS(DTYPE)                                       \
  template [[host_name("foreach_norm_partials_" #DTYPE)]] kernel void          \
  foreach_norm_partials<DTYPE>(                                                \
      constant ForeachSingleListArguments<DTYPE>& args [[buffer(0)]],          \
      constant ForeachSingleMetadata& meta [[buffer(1)]],                      \
      device float* partials [[buffer(2)]],                                    \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint num_sgs [[simdgroups_per_threadgroup]]);                            \
  template [[host_name("clip_grad_norm_finalize_" #DTYPE)]] kernel void        \
  clip_grad_norm_finalize<DTYPE>(                                              \
      device const float* partials [[buffer(0)]],                              \
      device DTYPE* total_norm_out [[buffer(1)]],                              \
      device float* clip_coef_out [[buffer(2)]],                               \
      constant ClipFinalizeParams& params [[buffer(3)]],                       \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint num_sgs [[simdgroups_per_threadgroup]]);                            \
  template [[host_name("foreach_norm_per_tensor_finalize_" #DTYPE)]] kernel    \
  void foreach_norm_per_tensor_finalize<DTYPE>(                                \
      device const float* partials [[buffer(0)]],                              \
      device DTYPE* norms_out [[buffer(1)]],                                   \
      constant PerTensorNormFinalizeMeta& meta [[buffer(2)]],                  \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint num_sgs [[simdgroups_per_threadgroup]]);                            \
  template [[host_name("foreach_mul_dev_scalar_" #DTYPE)]] kernel void         \
  foreach_mul_dev_scalar<DTYPE>(                                               \
      constant ForeachSingleListArguments<DTYPE>& args [[buffer(0)]],          \
      constant ForeachSingleMetadata& meta [[buffer(1)]],                      \
      device const float* scale_ptr [[buffer(2)]],                             \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("foreach_mul_host_scalar_" #DTYPE)]] kernel void        \
  foreach_mul_host_scalar<DTYPE>(                                              \
      constant ForeachSingleListArguments<DTYPE>& args [[buffer(0)]],          \
      constant ForeachSingleMetadata& meta [[buffer(1)]],                      \
      constant float& scale [[buffer(2)]],                                     \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("foreach_add_host_scalar_" #DTYPE)]] kernel void        \
  foreach_add_host_scalar<DTYPE>(                                              \
      constant ForeachSingleListArguments<DTYPE>& args [[buffer(0)]],          \
      constant ForeachSingleMetadata& meta [[buffer(1)]],                      \
      constant float& alpha [[buffer(2)]],                                     \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("foreach_zero_multi_" #DTYPE)]] kernel void             \
  foreach_zero_multi<DTYPE>(                                                   \
      constant ForeachSingleListArguments<DTYPE>& args [[buffer(0)]],          \
      constant ForeachSingleMetadata& meta [[buffer(1)]],                      \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]]);

REGISTER_FOREACH_CLIP_OPS(float)
REGISTER_FOREACH_CLIP_OPS(half)
REGISTER_FOREACH_CLIP_OPS(bfloat)

// ---------------------------------------------------------------------------
// Sequence-Level LSTM Backward Accumulator & Bidirectional Concat/Split
// ---------------------------------------------------------------------------

template <typename T>
kernel void lstm_cell_bwd_accum_kernel(
    device T* dgates [[buffer(0)]],
    device T* dcx [[buffer(1)]],
    device const T* grad_y_t [[buffer(2)]],
    device const T* d_h_next [[buffer(3)]],
    device const T* d_c_next [[buffer(4)]],
    device const T* cx [[buffer(5)]],
    device const T* cy [[buffer(6)]],
    device const T* ws [[buffer(7)]],
    constant uint& N [[buffer(8)]],
    constant uint& H [[buffer(9)]],
    constant uint& flags [[buffer(10)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = N * H;
  if (idx >= total) {
    return;
  }
  const uint n = idx / H;
  const uint h = idx - n * H;
  const ulong gbase = ulong(n) * ulong(4u * H) + ulong(h);
  const float i_g = static_cast<float>(ws[gbase]);
  const float f_g = static_cast<float>(ws[gbase + H]);
  const float g_g = static_cast<float>(ws[gbase + 2u * H]);
  const float o_g = static_cast<float>(ws[gbase + 3u * H]);
  float gh = 0.0f;
  if (flags & 1u) {
    gh += static_cast<float>(grad_y_t[idx]);
  }
  if (flags & 2u) {
    gh += static_cast<float>(d_h_next[idx]);
  }
  const float gc = (flags & 4u) ? static_cast<float>(d_c_next[idx]) : 0.0f;
  const float tc = metal::tanh(static_cast<float>(cy[idx]));
  const float dc = gc + gh * o_g * (1.0f - tc * tc);
  const float di = dc * g_g * i_g * (1.0f - i_g);
  const float df = dc * static_cast<float>(cx[idx]) * f_g * (1.0f - f_g);
  const float dg = dc * i_g * (1.0f - g_g * g_g);
  const float do_ = gh * tc * o_g * (1.0f - o_g);
  dgates[gbase] = static_cast<T>(di);
  dgates[gbase + H] = static_cast<T>(df);
  dgates[gbase + 2u * H] = static_cast<T>(dg);
  dgates[gbase + 3u * H] = static_cast<T>(do_);
  dcx[idx] = static_cast<T>(dc * f_g);
}

// Combines y_fwd [T, N, H] (time order) and y_rev [T, N, H] (reverse step
// order: step s = T - 1 - t) into y_out [T, N, 2H] in one launch.
template <typename T>
kernel void lstm_bi_concat_rev_kernel(
    device T* y_out [[buffer(0)]],
    device const T* y_fwd [[buffer(1)]],
    device const T* y_rev_step [[buffer(2)]],
    constant uint& T_len [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = T_len * N * H;
  if (idx >= total) {
    return;
  }
  const uint nh = N * H;
  const uint t = idx / nh;
  const uint rem = idx - t * nh;
  const uint n = rem / H;
  const uint h = rem - n * H;
  const uint rev_t = (T_len - 1u) - t;
  const ulong out_base = (ulong(t) * ulong(N) + ulong(n)) * ulong(2u * H) + ulong(h);
  const ulong fwd_idx = ulong(idx);
  const ulong rev_idx = ulong(rev_t) * ulong(nh) + ulong(rem);
  y_out[out_base] = y_fwd[fwd_idx];
  y_out[out_base + H] = y_rev_step[rev_idx];
}

// Splits grad_y [T, N, 2H] into contiguous gy_fwd [T, N, H] and gy_rev [T, N, H]
// (both in time order t = 0..T-1) in one launch.
template <typename T>
kernel void lstm_bi_split_kernel(
    device T* gy_fwd [[buffer(0)]],
    device T* gy_rev [[buffer(1)]],
    device const T* grad_y [[buffer(2)]],
    constant uint& T_len [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = T_len * N * H;
  if (idx >= total) {
    return;
  }
  const uint nh = N * H;
  const uint t = idx / nh;
  const uint rem = idx - t * nh;
  const uint n = rem / H;
  const uint h = rem - n * H;
  const ulong in_base = (ulong(t) * ulong(N) + ulong(n)) * ulong(2u * H) + ulong(h);
  gy_fwd[idx] = grad_y[in_base];
  gy_rev[idx] = grad_y[in_base + H];
}

#define REGISTER_LSTM_SEQ_HELPERS(DTYPE)                                       \
  template [[host_name("lstm_cell_bwd_accum_" #DTYPE)]] kernel void            \
  lstm_cell_bwd_accum_kernel<DTYPE>(                                           \
      device DTYPE* dgates [[buffer(0)]],                                      \
      device DTYPE* dcx [[buffer(1)]],                                         \
      device const DTYPE* grad_y_t [[buffer(2)]],                              \
      device const DTYPE* d_h_next [[buffer(3)]],                              \
      device const DTYPE* d_c_next [[buffer(4)]],                              \
      device const DTYPE* cx [[buffer(5)]],                                    \
      device const DTYPE* cy [[buffer(6)]],                                    \
      device const DTYPE* ws [[buffer(7)]],                                    \
      constant uint& N [[buffer(8)]],                                          \
      constant uint& H [[buffer(9)]],                                          \
      constant uint& flags [[buffer(10)]],                                     \
      uint idx [[thread_position_in_grid]]);                                   \
  template [[host_name("lstm_bi_concat_rev_" #DTYPE)]] kernel void             \
  lstm_bi_concat_rev_kernel<DTYPE>(                                            \
      device DTYPE* y_out [[buffer(0)]],                                       \
      device const DTYPE* y_fwd [[buffer(1)]],                                 \
      device const DTYPE* y_rev_step [[buffer(2)]],                            \
      constant uint& T_len [[buffer(3)]],                                      \
      constant uint& N [[buffer(4)]],                                          \
      constant uint& H [[buffer(5)]],                                          \
      uint idx [[thread_position_in_grid]]);                                   \
  template [[host_name("lstm_bi_split_" #DTYPE)]] kernel void                  \
  lstm_bi_split_kernel<DTYPE>(                                                 \
      device DTYPE* gy_fwd [[buffer(0)]],                                      \
      device DTYPE* gy_rev [[buffer(1)]],                                      \
      device const DTYPE* grad_y [[buffer(2)]],                                \
      constant uint& T_len [[buffer(3)]],                                      \
      constant uint& N [[buffer(4)]],                                          \
      constant uint& H [[buffer(5)]],                                          \
      uint idx [[thread_position_in_grid]]);

REGISTER_LSTM_SEQ_HELPERS(float)
REGISTER_LSTM_SEQ_HELPERS(half)
REGISTER_LSTM_SEQ_HELPERS(bfloat)

// ---------------------------------------------------------------------------
// Coalesced Small GEMM for Sequence LSTM Recurrence
//   - Metal 3.2+ / FP32: 16x16 single-simdgroup barrier-free padded-smem
//     simdgroup_float8x8 (32 threads/TG, 2.5 KB smem, zero bank conflicts,
//     100% coalesced 8-elem loads across NN/NT/TN, 4x more TGs for small N).
//   - Metal 4.0 half/bfloat: 32x32 2-simdgroup MPP hardware matmul2d
//     (strict FP32 accumulation, 64-bit tile pointer offsets).
// ---------------------------------------------------------------------------

struct LstmSmallGemmParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t pad0;
};

// Computes C[M, N] = op(A) @ op(B) with FP32 accumulation in a single Metal 3
// compute encoder (zero encoder teardown, zero cross-queue bridges).
//   TRANS_A=false: A is [M, K] row-major (lda = K)
//   TRANS_A=true : A is [K, M] row-major (lda = M)
//   TRANS_B=false: B is [K, N] row-major (ldb = N)
//   TRANS_B=true : B is [N, K] row-major (ldb = K)
template <typename T, bool TRANS_A, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(32)]]
void lstm_small_gemm_kernel(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    constant LstmSmallGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int M = int(p.M);
  const int N = int(p.N);
  const int K = int(p.K);
  const int row0 = int(tgid.y) * 16;
  const int col0 = int(tgid.x) * 16;
  if (row0 >= M || col0 >= N) {
    return;
  }

  // Stride 20 floats (80 bytes) eliminates threadgroup memory bank conflicts.
  threadgroup float As[16][20];
  threadgroup float Bs[16][20];

  metal::simdgroup_float8x8 acc[2][2];
  acc[0][0] = metal::simdgroup_float8x8(0.0f);
  acc[0][1] = metal::simdgroup_float8x8(0.0f);
  acc[1][0] = metal::simdgroup_float8x8(0.0f);
  acc[1][1] = metal::simdgroup_float8x8(0.0f);

  // 32 threads = 16 rows x 2 halves of 8 contiguous elements each.
  const int r = int(tid >> 1u);
  const int c0 = int(tid & 1u) * 8;

  for (int kk = 0; kk < K; kk += 16) {
    // Load 16x16 A tile with coalesced stride-1 reads.
    if (!TRANS_A) {
      const int gr = row0 + r;
      if (gr < M) {
        device const T* a_row = A + ulong(gr) * ulong(K) + ulong(kk + c0);
        if (kk + c0 + 8 <= K) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            As[r][c0 + j] = static_cast<float>(a_row[j]);
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            As[r][c0 + j] = (kk + c0 + j < K) ? static_cast<float>(a_row[j]) : 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          As[r][c0 + j] = 0.0f;
        }
      }
    } else {
      const int gk = kk + r;
      if (gk < K) {
        device const T* a_row = A + ulong(gk) * ulong(M) + ulong(row0 + c0);
        if (row0 + c0 + 8 <= M) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            As[c0 + j][r] = static_cast<float>(a_row[j]);
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            As[c0 + j][r] = (row0 + c0 + j < M) ? static_cast<float>(a_row[j]) : 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          As[c0 + j][r] = 0.0f;
        }
      }
    }

    // Load 16x16 B tile with coalesced stride-1 reads.
    if (!TRANS_B) {
      const int gk = kk + r;
      if (gk < K) {
        device const T* b_row = B + ulong(gk) * ulong(N) + ulong(col0 + c0);
        if (col0 + c0 + 8 <= N) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            Bs[r][c0 + j] = static_cast<float>(b_row[j]);
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            Bs[r][c0 + j] = (col0 + c0 + j < N) ? static_cast<float>(b_row[j]) : 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          Bs[r][c0 + j] = 0.0f;
        }
      }
    } else {
      const int gn = col0 + r;
      if (gn < N) {
        device const T* b_row = B + ulong(gn) * ulong(K) + ulong(kk + c0);
        if (kk + c0 + 8 <= K) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            Bs[c0 + j][r] = static_cast<float>(b_row[j]);
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            Bs[c0 + j][r] = (kk + c0 + j < K) ? static_cast<float>(b_row[j]) : 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          Bs[c0 + j][r] = 0.0f;
        }
      }
    }

    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    #pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      metal::simdgroup_float8x8 ma0, ma1, mb0, mb1;
      metal::simdgroup_load(ma0, &As[0][ks], 20);
      metal::simdgroup_load(ma1, &As[8][ks], 20);
      metal::simdgroup_load(mb0, &Bs[ks][0], 20);
      metal::simdgroup_load(mb1, &Bs[ks][8], 20);
      metal::simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      metal::simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      metal::simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      metal::simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  // Reuse As[16][20] to stage the 16x16 output tile (zero extra smem).
  metal::simdgroup_store(acc[0][0], &As[0][0], 20);
  metal::simdgroup_store(acc[0][1], &As[0][8], 20);
  metal::simdgroup_store(acc[1][0], &As[8][0], 20);
  metal::simdgroup_store(acc[1][1], &As[8][8], 20);
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

  const int gr = row0 + r;
  if (gr < M) {
    device T* c_row = C + ulong(gr) * ulong(N) + ulong(col0 + c0);
    if (col0 + c0 + 8 <= N) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        c_row[j] = static_cast<T>(As[r][c0 + j]);
      }
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (col0 + c0 + j < N) {
          c_row[j] = static_cast<T>(As[r][c0 + j]);
        }
      }
    }
  }
}

template <typename T>
kernel void lstm_copy_1d_kernel(
    device T* dst [[buffer(0)]],
    device const T* src [[buffer(1)]],
    constant uint32_t& numel [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx < numel) {
    dst[idx] = src[idx];
  }
}

#define REGISTER_LSTM_SMALL_GEMM(DTYPE)                                        \
  template [[host_name("lstm_small_gemm_nt_" #DTYPE)]] kernel void             \
  lstm_small_gemm_kernel<DTYPE, false, true>(                                  \
      device const DTYPE* A [[buffer(0)]],                                     \
      device const DTYPE* B [[buffer(1)]],                                     \
      device DTYPE* C [[buffer(2)]],                                           \
      constant LstmSmallGemmParams& p [[buffer(3)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]]);                               \
  template [[host_name("lstm_small_gemm_nn_" #DTYPE)]] kernel void             \
  lstm_small_gemm_kernel<DTYPE, false, false>(                                 \
      device const DTYPE* A [[buffer(0)]],                                     \
      device const DTYPE* B [[buffer(1)]],                                     \
      device DTYPE* C [[buffer(2)]],                                           \
      constant LstmSmallGemmParams& p [[buffer(3)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]]);                               \
  template [[host_name("lstm_small_gemm_tn_" #DTYPE)]] kernel void             \
  lstm_small_gemm_kernel<DTYPE, true, false>(                                  \
      device const DTYPE* A [[buffer(0)]],                                     \
      device const DTYPE* B [[buffer(1)]],                                     \
      device DTYPE* C [[buffer(2)]],                                           \
      constant LstmSmallGemmParams& p [[buffer(3)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]]);                               \
  template [[host_name("lstm_copy_1d_" #DTYPE)]] kernel void                   \
  lstm_copy_1d_kernel<DTYPE>(                                                  \
      device DTYPE* dst [[buffer(0)]],                                         \
      device const DTYPE* src [[buffer(1)]],                                   \
      constant uint32_t& numel [[buffer(2)]],                                  \
      uint idx [[thread_position_in_grid]]);

REGISTER_LSTM_SMALL_GEMM(float)
REGISTER_LSTM_SMALL_GEMM(half)
REGISTER_LSTM_SMALL_GEMM(bfloat)

#if __METAL_VERSION__ >= 400 && \
    __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_cooperative_tensor>
#include <metal_tensor>

template <typename T, bool TRANS_A, bool TRANS_B>
[[kernel, max_total_threads_per_threadgroup(64)]]
void lstm_small_gemm_mpp_kernel(
    device T* A [[buffer(0)]],
    device T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    constant LstmSmallGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  using namespace metal;
  using namespace mpp::tensor_ops;

  constexpr int BM = 32;
  constexpr int BN = 32;
  const int M = int(p.M);
  const int N = int(p.N);
  const int K = int(p.K);
  const int row = int(tgid.y) * BM;
  const int col = int(tgid.x) * BN;
  if (row >= M || col >= N) {
    return;
  }

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, TRANS_A, TRANS_B, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<2>> op;

  const int lda = TRANS_A ? M : K;
  const int ldb = TRANS_B ? K : N;
  device T* Ab = A + (TRANS_A ? uint64_t(row) : uint64_t(row) * uint64_t(lda));
  device T* Bb = B + (TRANS_B ? uint64_t(col) * uint64_t(ldb) : uint64_t(col));
  device T* Cb = C + uint64_t(row) * uint64_t(N) + uint64_t(col);

  const int rem_m = min(BM, M - row);
  const int rem_n = min(BN, N - col);

  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat1(
      Ab,
      TRANS_A ? dextents<int32_t, 2>(rem_m, K) : dextents<int32_t, 2>(K, rem_m),
      array<int32_t, 2>{1, lda});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> mat2(
      Bb,
      TRANS_B ? dextents<int32_t, 2>(K, rem_n) : dextents<int32_t, 2>(rem_n, K),
      array<int32_t, 2>{1, ldb});
  tensor<device T, dextents<int32_t, 2>, tensor_inline> output(
      Cb, dextents<int32_t, 2>(rem_n, rem_m), array<int32_t, 2>{1, N});

  if (rem_m == BM && rem_n == BN) {
    if constexpr (!TRANS_A && !TRANS_B) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      auto out_ct = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), T>();
      for (uint16_t i = 0; i < res.get_capacity(); ++i) {
        out_ct[i] = static_cast<T>(res[i]);
      }
      out_ct.store(c_);
    } else if constexpr (!TRANS_A && TRANS_B) {
      auto a_ = mat1.template slice<dynamic_extent, BM>(0, 0);
      auto b_ = mat2.template slice<dynamic_extent, BN>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      auto out_ct = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), T>();
      for (uint16_t i = 0; i < res.get_capacity(); ++i) {
        out_ct[i] = static_cast<T>(res[i]);
      }
      out_ct.store(c_);
    } else {
      auto a_ = mat1.template slice<BM, dynamic_extent>(0, 0);
      auto b_ = mat2.template slice<BN, dynamic_extent>(0, 0);
      auto c_ = output.template slice<BN, BM>(0, 0);
      auto res = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), float>();
      op.run(a_, b_, res);
      auto out_ct = op.template get_destination_cooperative_tensor<
          decltype(a_), decltype(b_), T>();
      for (uint16_t i = 0; i < res.get_capacity(); ++i) {
        out_ct[i] = static_cast<T>(res[i]);
      }
      out_ct.store(c_);
    }
  } else {
    auto res = op.template get_destination_cooperative_tensor<
        decltype(mat1), decltype(mat2), float>();
    op.run(mat1, mat2, res);
    auto out_ct = op.template get_destination_cooperative_tensor<
        decltype(mat1), decltype(mat2), T>();
    for (uint16_t i = 0; i < res.get_capacity(); ++i) {
      out_ct[i] = static_cast<T>(res[i]);
    }
    out_ct.store(output);
  }
}

#define REGISTER_LSTM_SMALL_GEMM_MPP(DTYPE)                                    \
  template [[host_name("lstm_small_gemm_mpp_nt_" #DTYPE)]] kernel void         \
  lstm_small_gemm_mpp_kernel<DTYPE, false, true>(                              \
      device DTYPE* A [[buffer(0)]],                                           \
      device DTYPE* B [[buffer(1)]],                                           \
      device DTYPE* C [[buffer(2)]],                                           \
      constant LstmSmallGemmParams& p [[buffer(3)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]]);                            \
  template [[host_name("lstm_small_gemm_mpp_nn_" #DTYPE)]] kernel void         \
  lstm_small_gemm_mpp_kernel<DTYPE, false, false>(                             \
      device DTYPE* A [[buffer(0)]],                                           \
      device DTYPE* B [[buffer(1)]],                                           \
      device DTYPE* C [[buffer(2)]],                                           \
      constant LstmSmallGemmParams& p [[buffer(3)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]]);                            \
  template [[host_name("lstm_small_gemm_mpp_tn_" #DTYPE)]] kernel void         \
  lstm_small_gemm_mpp_kernel<DTYPE, true, false>(                              \
      device DTYPE* A [[buffer(0)]],                                           \
      device DTYPE* B [[buffer(1)]],                                           \
      device DTYPE* C [[buffer(2)]],                                           \
      constant LstmSmallGemmParams& p [[buffer(3)]],                           \
      uint3 tgid [[threadgroup_position_in_grid]]);

REGISTER_LSTM_SMALL_GEMM_MPP(half)
REGISTER_LSTM_SMALL_GEMM_MPP(bfloat)
#endif

// ---------------------------------------------------------------------------
// Single-Dispatch Distribution Constraint Validation & Categorical Sampling
// ---------------------------------------------------------------------------

struct ValidateAllParams {
  uint32_t numel;
  uint32_t mode;   // 0=not_nan, 1=gt, 2=ge, 3=lt, 4=interval, 5=int_interval,
                   // 6=boolean, 7=all_nonzero, 8=half_open, 9=int_le, 10=int_ge
  float lo_f;
  float hi_f;
  int64_t lo_i;
  int64_t hi_i;
};

inline bool validate_float_val(float v, constant ValidateAllParams& p) {
  const uint32_t bits = as_type<uint32_t>(v);
  const bool is_finite = (bits & 0x7f800000u) != 0x7f800000u;
  const bool is_nan = !is_finite && ((bits & 0x007fffffu) != 0u);
  if (p.mode == 7u) {
    return (bits & 0x7fffffffu) != 0u;
  }
  if (is_nan) {
    return false;
  }
  switch (p.mode) {
    case 0u: return true;
    case 1u: return v > p.lo_f;
    case 2u: return v >= p.lo_f;
    case 3u: return v < p.hi_f;
    case 4u: return (v >= p.lo_f) && (v <= p.hi_f);
    case 5u:
      return is_finite && (metal::floor(v) == v) && (v >= p.lo_f) &&
             (v <= p.hi_f);
    case 6u: return (v == 0.0f) || (v == 1.0f);
    case 8u: return (v >= p.lo_f) && (v < p.hi_f);
    case 9u: return is_finite && (metal::floor(v) == v) && (v <= p.hi_f);
    case 10u: return is_finite && (metal::floor(v) == v) && (v >= p.lo_f);
    default: return false;
  }
}

inline bool validate_int_val(int64_t v, constant ValidateAllParams& p) {
  switch (p.mode) {
    case 0u: return true;
    case 1u: return v > p.lo_i;
    case 2u: return v >= p.lo_i;
    case 3u: return v < p.hi_i;
    case 4u:
    case 5u: return (v >= p.lo_i) && (v <= p.hi_i);
    case 6u: return (v == 0) || (v == 1);
    case 7u: return v != 0;
    case 8u: return (v >= p.lo_i) && (v < p.hi_i);
    case 9u: return v <= p.hi_i;
    case 10u: return v >= p.lo_i;
    default: return false;
  }
}

inline bool validate_elem_dispatch(float v, constant ValidateAllParams& p) {
  return validate_float_val(v, p);
}
inline bool validate_elem_dispatch(half v, constant ValidateAllParams& p) {
  return validate_float_val(static_cast<float>(v), p);
}
inline bool validate_elem_dispatch(bfloat v, constant ValidateAllParams& p) {
  return validate_float_val(static_cast<float>(v), p);
}
inline bool validate_elem_dispatch(int64_t v, constant ValidateAllParams& p) {
  return validate_int_val(v, p);
}
inline bool validate_elem_dispatch(int32_t v, constant ValidateAllParams& p) {
  return validate_int_val(static_cast<int64_t>(v), p);
}
inline bool validate_elem_dispatch(uint8_t v, constant ValidateAllParams& p) {
  return validate_int_val(v != 0u ? int64_t(1) : int64_t(0), p);
}

template <typename T>
kernel void validate_all_kernel(
    device const T* src [[buffer(0)]],
    device uint32_t* out [[buffer(1)]],
    constant ValidateAllParams& params [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]],
    uint grid_size [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  const uint32_t stride = tptg * grid_size;
  bool ok = true;
  for (uint32_t i = tgid * tptg + tid; i < params.numel; i += stride) {
    if (!validate_elem_dispatch(src[i], params)) {
      ok = false;
      break;
    }
  }
  ok = metal::simd_all(ok);
  if (num_sgs > 1u) {
    threadgroup uint32_t sg_ok[32];
    if (lane == 0u) {
      sg_ok[sg_id] = ok ? 1u : 0u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
      bool a = (lane < num_sgs) ? (sg_ok[lane] != 0u) : true;
      a = metal::simd_all(a);
      if (lane == 0u) {
        out[tgid] = a ? 1u : 0u;
      }
    }
  } else if (lane == 0u) {
    out[tgid] = ok ? 1u : 0u;
  }
}

#define REGISTER_VALIDATE_ALL(DTYPE, SUFFIX)                                   \
  template [[host_name("validate_all_" #SUFFIX)]] kernel void                  \
  validate_all_kernel<DTYPE>(                                                  \
      device const DTYPE* src [[buffer(0)]],                                   \
      device uint32_t* out [[buffer(1)]],                                      \
      constant ValidateAllParams& params [[buffer(2)]],                        \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint grid_size [[threadgroups_per_grid]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint num_sgs [[simdgroups_per_threadgroup]]);

REGISTER_VALIDATE_ALL(float, float)
REGISTER_VALIDATE_ALL(half, half)
REGISTER_VALIDATE_ALL(bfloat, bfloat)
REGISTER_VALIDATE_ALL(int64_t, long)
REGISTER_VALIDATE_ALL(int32_t, int)
REGISTER_VALIDATE_ALL(uint8_t, bool)

struct CategoricalSampleParams {
  uint32_t rows;
  uint32_t K;
  uint32_t num_samples;
  uint32_t from_logits;
};

// Fused inverse-CDF categorical sampler writing directly in [num_samples, rows]
// int64 layout (zero softmax allocation when sampling from logits, zero cumsum/
// searchsorted/clamp intermediates).
template <typename T>
kernel void categorical_sample_kernel(
    device const T* param [[buffer(0)]],
    device const float* uniforms [[buffer(1)]],
    device int64_t* out [[buffer(2)]],
    constant CategoricalSampleParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  const uint32_t total = p.rows * p.num_samples;
  if (idx >= total) {
    return;
  }
  const uint32_t s = idx / p.rows;
  const uint32_t r = idx - s * p.rows;
  const uint32_t K = p.K;
  device const T* row_ptr = param + ulong(r) * ulong(K);
  const float u = uniforms[ulong(r) * ulong(p.num_samples) + ulong(s)];

  if (K <= 32u) {
    float probs_reg[32];
    float total_p = 0.0f;
    uint32_t last_nz = K - 1u;
    if (p.from_logits != 0u) {
      float m = -INFINITY;
      for (uint32_t k = 0u; k < K; ++k) {
        const float v = static_cast<float>(row_ptr[k]);
        probs_reg[k] = v;
        m = max(m, v);
      }
      for (uint32_t k = 0u; k < K; ++k) {
        const float pk = metal::exp(probs_reg[k] - m);
        probs_reg[k] = pk;
        total_p += pk;
        if (pk > 0.0f) {
          last_nz = k;
        }
      }
    } else {
      for (uint32_t k = 0u; k < K; ++k) {
        const float pk = static_cast<float>(row_ptr[k]);
        probs_reg[k] = pk;
        total_p += pk;
        if (pk > 0.0f) {
          last_nz = k;
        }
      }
    }
    const float thresh = u * total_p;
    float cum = 0.0f;
    uint32_t chosen = last_nz;
    for (uint32_t k = 0u; k < K; ++k) {
      cum += probs_reg[k];
      if (cum > thresh) {
        chosen = k;
        break;
      }
    }
    out[idx] = static_cast<int64_t>(chosen);
    return;
  }

  float max_v = 0.0f;
  float total_p = 0.0f;
  uint32_t last_nz = K - 1u;
  if (p.from_logits != 0u) {
    max_v = -INFINITY;
    for (uint32_t k = 0u; k < K; ++k) {
      max_v = max(max_v, static_cast<float>(row_ptr[k]));
    }
    for (uint32_t k = 0u; k < K; ++k) {
      const float pk = metal::exp(static_cast<float>(row_ptr[k]) - max_v);
      total_p += pk;
      if (pk > 0.0f) {
        last_nz = k;
      }
    }
  } else {
    for (uint32_t k = 0u; k < K; ++k) {
      const float pk = static_cast<float>(row_ptr[k]);
      total_p += pk;
      if (pk > 0.0f) {
        last_nz = k;
      }
    }
  }
  const float thresh = u * total_p;
  float cum = 0.0f;
  uint32_t chosen = last_nz;
  if (p.from_logits != 0u) {
    for (uint32_t k = 0u; k < K; ++k) {
      cum += metal::exp(static_cast<float>(row_ptr[k]) - max_v);
      if (cum > thresh) {
        chosen = k;
        break;
      }
    }
  } else {
    for (uint32_t k = 0u; k < K; ++k) {
      cum += static_cast<float>(row_ptr[k]);
      if (cum > thresh) {
        chosen = k;
        break;
      }
    }
  }
  out[idx] = static_cast<int64_t>(chosen);
}

#define REGISTER_CATEGORICAL_SAMPLE(DTYPE)                                     \
  template [[host_name("categorical_sample_" #DTYPE)]] kernel void             \
  categorical_sample_kernel<DTYPE>(                                            \
      device const DTYPE* param [[buffer(0)]],                                 \
      device const float* uniforms [[buffer(1)]],                              \
      device int64_t* out [[buffer(2)]],                                       \
      constant CategoricalSampleParams& p [[buffer(3)]],                       \
      uint idx [[thread_position_in_grid]]);

REGISTER_CATEGORICAL_SAMPLE(float)
REGISTER_CATEGORICAL_SAMPLE(half)
REGISTER_CATEGORICAL_SAMPLE(bfloat)

// ---------------------------------------------------------------------------
// Extended fused optimizers: Adagrad, RMSprop, Adadelta, Adamax, ASGD, Rprop,
// NAdam, RAdam, Adafactor (unfactored & factored)
// ---------------------------------------------------------------------------

struct OptAdagradParams {
  uint64_t numel;
  float lr;
  float lr_decay;
  float weight_decay;
  float eps;
  float host_step;
  uint32_t flags;  // bit 0: maximize, bit 1: use_dev_step, bit 2: use_dev_lr
  uint32_t pad0;
};

template <typename T>
kernel void fused_adagrad_step_kernel(
    device T* param [[buffer(0)]],
    device T* grad [[buffer(1)]],
    device T* state_sum [[buffer(2)]],
    device const float* dev_step [[buffer(3)]],
    device const float* dev_lr [[buffer(4)]],
    device const float* grad_scale [[buffer(5)]],
    device const float* found_inf [[buffer(6)]],
    constant OptAdagradParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.numel) {
    return;
  }
  if (found_inf && *found_inf == 1.0f) {
    return;
  }
  float g = static_cast<float>(grad[tid]);
  if (grad_scale) {
    g /= *grad_scale;
    grad[tid] = static_cast<T>(g);
  }
  if ((p.flags & 1u) != 0u) {
    g = -g;
  }
  float pv = static_cast<float>(param[tid]);
  if (p.weight_decay != 0.0f) {
    g += p.weight_decay * pv;
  }
  const float step = ((p.flags & 2u) != 0u && dev_step) ? *dev_step : p.host_step;
  const float lr = ((p.flags & 4u) != 0u && dev_lr) ? *dev_lr : p.lr;
  const float clr = lr / (1.0f + (step - 1.0f) * p.lr_decay);
  const float ss = static_cast<float>(state_sum[tid]) + g * g;
  state_sum[tid] = static_cast<T>(ss);
  const float denom = metal::precise::sqrt(ss) + p.eps;
  param[tid] = static_cast<T>(pv - clr * g / denom);
}

// Unified single-pass kernel for RMSprop (0), Adadelta (1), Adamax (2),
// ASGD (3), Rprop (4), NAdam (5), and RAdam (6).
struct OptElemParams {
  uint64_t numel;
  uint32_t op_id;
  uint32_t flags;
  float c0;
  float c1;
  float c2;
  float c3;
  float c4;
  float c5;
  float c6;
  float c7;
};

template <typename T>
kernel void fused_elem_opt_step_kernel(
    device T* param [[buffer(0)]],
    device const T* grad [[buffer(1)]],
    device T* s0 [[buffer(2)]],
    device T* s1 [[buffer(3)]],
    device T* s2 [[buffer(4)]],
    constant OptElemParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.numel) {
    return;
  }
  const bool maximize = (p.flags & 1u) != 0u;
  float pv = static_cast<float>(param[tid]);
  float gv = static_cast<float>(grad[tid]);

  switch (p.op_id) {
    case 0u: {  // RMSprop: s0=sq_avg, s1=grad_avg, s2=mom_buf
      // c0=lr, c1=alpha, c2=eps, c3=wd, c4=momentum
      // flags: bit1=centered, bit2=has_momentum
      if (maximize) gv = -gv;
      if (p.c3 != 0.0f) gv += p.c3 * pv;
      const float sq = p.c1 * static_cast<float>(s0[tid]) + (1.0f - p.c1) * (gv * gv);
      s0[tid] = static_cast<T>(sq);
      float avg = sq;
      if ((p.flags & 2u) != 0u) {
        const float ga = p.c1 * static_cast<float>(s1[tid]) + (1.0f - p.c1) * gv;
        s1[tid] = static_cast<T>(ga);
        avg = sq - ga * ga;
      }
      avg = metal::precise::sqrt(avg) + p.c2;
      if ((p.flags & 4u) != 0u) {
        const float buf = p.c4 * static_cast<float>(s2[tid]) + gv / avg;
        s2[tid] = static_cast<T>(buf);
        pv -= p.c0 * buf;
      } else {
        pv -= p.c0 * (gv / avg);
      }
      param[tid] = static_cast<T>(pv);
      break;
    }
    case 1u: {  // Adadelta: s0=sq_avg, s1=acc_delta
      // c0=lr, c1=rho, c2=eps, c3=wd
      if (maximize) gv = -gv;
      if (p.c3 != 0.0f) gv += p.c3 * pv;
      const float sq = p.c1 * static_cast<float>(s0[tid]) + (1.0f - p.c1) * (gv * gv);
      s0[tid] = static_cast<T>(sq);
      const float std_v = metal::precise::sqrt(sq + p.c2);
      const float old_acc = static_cast<float>(s1[tid]);
      const float delta = (metal::precise::sqrt(old_acc + p.c2) / std_v) * gv;
      const float next_acc = p.c1 * old_acc + (1.0f - p.c1) * (delta * delta);
      s1[tid] = static_cast<T>(next_acc);
      param[tid] = static_cast<T>(pv - p.c0 * delta);
      break;
    }
    case 2u: {  // Adamax: s0=exp_avg, s1=exp_inf
      // c0=clr (-lr/(1-b1^step)), c1=beta1, c2=beta2, c3=eps, c4=wd
      if (maximize) gv = -gv;
      if (p.c4 != 0.0f) gv += p.c4 * pv;
      const float ea = p.c1 * static_cast<float>(s0[tid]) + (1.0f - p.c1) * gv;
      s0[tid] = static_cast<T>(ea);
      const float ei = metal::max(p.c2 * static_cast<float>(s1[tid]),
                                  metal::abs(gv) + p.c3);
      s1[tid] = static_cast<T>(ei);
      param[tid] = static_cast<T>(pv + p.c0 * (ea / ei));
      break;
    }
    case 3u: {  // ASGD: s0=ax
      // c0=eta, c1=mu, c2=lambd, c3=wd
      if (maximize) gv = -gv;
      if (p.c3 != 0.0f) gv += p.c3 * pv;
      pv = pv * (1.0f - p.c2 * p.c0) - p.c0 * gv;
      param[tid] = static_cast<T>(pv);
      const float old_ax = static_cast<float>(s0[tid]);
      const float next_ax = (p.c1 == 1.0f) ? pv : (old_ax + (pv - old_ax) * p.c1);
      s0[tid] = static_cast<T>(next_ax);
      break;
    }
    case 4u: {  // Rprop: s0=prev, s1=step_size
      // c0=step_min, c1=step_max, c2=etaminus, c3=etaplus
      const float prev_v = static_cast<float>(s0[tid]);
      float prod = gv * prev_v;
      if (maximize) prod = -prod;
      const float eta = (prod > 0.0f) ? p.c3 : ((prod < 0.0f) ? p.c2 : 1.0f);
      const float next_ss =
          metal::clamp(static_cast<float>(s1[tid]) * eta, p.c0, p.c1);
      s1[tid] = static_cast<T>(next_ss);
      const float stored_g = maximize ? -gv : gv;
      const float masked_g = (prod < 0.0f) ? 0.0f : stored_g;
      s0[tid] = static_cast<T>(masked_g);
      const float gsgn = (masked_g > 0.0f) ? 1.0f : ((masked_g < 0.0f) ? -1.0f : 0.0f);
      param[tid] = static_cast<T>(pv - gsgn * next_ss);
      break;
    }
    case 5u: {  // NAdam: s0=exp_avg, s1=exp_avg_sq
      // c0=lr, c1=beta1, c2=beta2, c3=eps, c4=wd, c5=c_g, c6=c_m, c7=bc2_sqrt
      // flags: bit1=decoupled_wd
      if (maximize) gv = -gv;
      if (p.c4 != 0.0f) {
        if ((p.flags & 2u) != 0u) {
          pv *= (1.0f - p.c0 * p.c4);
        } else {
          gv += p.c4 * pv;
        }
      }
      const float m = p.c1 * static_cast<float>(s0[tid]) + (1.0f - p.c1) * gv;
      s0[tid] = static_cast<T>(m);
      const float v = p.c2 * static_cast<float>(s1[tid]) + (1.0f - p.c2) * (gv * gv);
      s1[tid] = static_cast<T>(v);
      const float denom = metal::precise::sqrt(v) / p.c7 + p.c3;
      pv = pv + p.c5 * (gv / denom) + p.c6 * (m / denom);
      param[tid] = static_cast<T>(pv);
      break;
    }
    case 6u: {  // RAdam: s0=exp_avg, s1=exp_avg_sq
      // c0=lr, c1=beta1, c2=beta2, c3=eps, c4=wd, c5=unrect, c6=rect
      // flags: bit1=decoupled_wd
      if (maximize) gv = -gv;
      if (p.c4 != 0.0f) {
        if ((p.flags & 2u) != 0u) {
          pv *= (1.0f - p.c0 * p.c4);
        } else {
          gv += p.c4 * pv;
        }
      }
      const float m = p.c1 * static_cast<float>(s0[tid]) + (1.0f - p.c1) * gv;
      s0[tid] = static_cast<T>(m);
      const float v = p.c2 * static_cast<float>(s1[tid]) + (1.0f - p.c2) * (gv * gv);
      s1[tid] = static_cast<T>(v);
      if (p.c6 != 0.0f) {
        const float denom = metal::precise::sqrt(v) + p.c3;
        pv += m * (p.c6 / denom);
      } else {
        pv += m * p.c5;
      }
      param[tid] = static_cast<T>(pv);
      break;
    }
    default:
      break;
  }
}

// Adafactor unfactored & factored GPU kernels (zero host sync).
struct AdafactorParams {
  uint64_t numel;
  uint32_t outer;
  uint32_t rows;
  uint32_t cols;
  uint32_t num_tgs;
  uint32_t flags;  // bit 0: maximize, bit 1: has_wd
  float beta2_w;
  float rho;
  float eps1;
  float eps2;
  float d_val;
  float decay_scale;
};

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]]
void adafactor_vec_stats_kernel(
    device const T* param [[buffer(0)]],
    device const T* grad [[buffer(1)]],
    device T* variance [[buffer(2)]],
    device float2* partials [[buffer(3)]],
    constant AdafactorParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const bool maximize = (p.flags & 1u) != 0u;
  const float eps1_sq = p.eps1 * p.eps1;
  const uint64_t stride = static_cast<uint64_t>(p.num_tgs) * 256ul;
  float p_sum = 0.0f;
  float u_sum = 0.0f;
  for (uint64_t i = static_cast<uint64_t>(tgid) * 256ul + tid;
       i < p.numel; i += stride) {
    const float pv = static_cast<float>(param[i]);
    float gv = static_cast<float>(grad[i]);
    if (maximize) gv = -gv;
    const float old_v = static_cast<float>(variance[i]);
    const float next_v = old_v + p.beta2_w * (gv * gv - old_v);
    variance[i] = static_cast<T>(next_v);
    const float u = gv / metal::precise::sqrt(metal::max(next_v, eps1_sq));
    p_sum += pv * pv;
    u_sum += u * u;
  }
  p_sum = metal::simd_sum(p_sum);
  u_sum = metal::simd_sum(u_sum);
  threadgroup float s_p[8];
  threadgroup float s_u[8];
  if (lane == 0u) {
    s_p[sg] = p_sum;
    s_u[sg] = u_sum;
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fp = (lane < 8u) ? s_p[lane] : 0.0f;
    float fu = (lane < 8u) ? s_u[lane] : 0.0f;
    fp = metal::simd_sum(fp);
    fu = metal::simd_sum(fu);
    if (lane == 0u) {
      partials[tgid] = float2(fp, fu);
    }
  }
}

template <typename T>
kernel void adafactor_vec_apply_kernel(
    device T* param [[buffer(0)]],
    device const T* grad [[buffer(1)]],
    device const T* variance [[buffer(2)]],
    device const float2* partials [[buffer(3)]],
    constant AdafactorParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.numel) {
    return;
  }
  float p_sum = 0.0f;
  float u_sum = 0.0f;
  for (uint32_t k = 0u; k < p.num_tgs; ++k) {
    const float2 s = partials[k];
    p_sum += s.x;
    u_sum += s.y;
  }
  const float inv_n = 1.0f / static_cast<float>(p.numel);
  const float rms_p = metal::precise::sqrt(p_sum * inv_n);
  const float rms_u = metal::precise::sqrt(u_sum * inv_n);
  const float alpha = metal::max(p.eps2, rms_p) * p.rho;
  const float clip = metal::max(1.0f, rms_u / p.d_val);
  const float scale = alpha / clip;
  const float eps1_sq = p.eps1 * p.eps1;
  float gv = static_cast<float>(grad[tid]);
  if ((p.flags & 1u) != 0u) gv = -gv;
  const float u = gv / metal::precise::sqrt(
      metal::max(static_cast<float>(variance[tid]), eps1_sq));
  float pv = static_cast<float>(param[tid]);
  if ((p.flags & 2u) != 0u) pv *= p.decay_scale;
  param[tid] = static_cast<T>(pv - scale * u);
}

template <typename T>
kernel void adafactor_factored_rc_kernel(
    device const T* grad [[buffer(0)]],
    device T* row_var [[buffer(1)]],
    device T* col_var [[buffer(2)]],
    device float* row_denom [[buffer(3)]],
    constant AdafactorParams& p [[buffer(4)]],
    uint b [[thread_position_in_grid]]) {
  if (b >= p.outer) {
    return;
  }
  const uint64_t mat_sz = static_cast<uint64_t>(p.rows) * static_cast<uint64_t>(p.cols);
  device const T* gmat = grad + static_cast<uint64_t>(b) * mat_sz;
  device T* rv = row_var + static_cast<uint64_t>(b) * p.rows;
  device T* cv = col_var + static_cast<uint64_t>(b) * p.cols;
  float r_sum_total = 0.0f;
  for (uint32_t r = 0u; r < p.rows; ++r) {
    float s = 0.0f;
    device const T* grow = gmat + static_cast<uint64_t>(r) * p.cols;
    for (uint32_t c = 0u; c < p.cols; ++c) {
      const float x = static_cast<float>(grow[c]);
      s += x * x;
    }
    const float mean_r = s / static_cast<float>(p.cols);
    const float old_r = static_cast<float>(rv[r]);
    const float next_r = old_r + p.beta2_w * (mean_r - old_r);
    rv[r] = static_cast<T>(next_r);
    r_sum_total += static_cast<float>(rv[r]);
  }
  row_denom[b] = metal::max(r_sum_total / static_cast<float>(p.rows), p.eps1);
  for (uint32_t c = 0u; c < p.cols; ++c) {
    float s = 0.0f;
    for (uint32_t r = 0u; r < p.rows; ++r) {
      const float x = static_cast<float>(gmat[static_cast<uint64_t>(r) * p.cols + c]);
      s += x * x;
    }
    const float mean_c = s / static_cast<float>(p.rows);
    const float old_c = static_cast<float>(cv[c]);
    cv[c] = static_cast<T>(old_c + p.beta2_w * (mean_c - old_c));
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]]
void adafactor_factored_stats_kernel(
    device const T* param [[buffer(0)]],
    device const T* grad [[buffer(1)]],
    device const T* row_var [[buffer(2)]],
    device const T* col_var [[buffer(3)]],
    device const float* row_denom [[buffer(4)]],
    device float2* partials [[buffer(5)]],
    constant AdafactorParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const bool maximize = (p.flags & 1u) != 0u;
  const float eps1_sq = p.eps1 * p.eps1;
  const uint64_t mat_sz = static_cast<uint64_t>(p.rows) * static_cast<uint64_t>(p.cols);
  const uint64_t stride = static_cast<uint64_t>(p.num_tgs) * 256ul;
  float p_sum = 0.0f;
  float u_sum = 0.0f;
  for (uint64_t i = static_cast<uint64_t>(tgid) * 256ul + tid;
       i < p.numel; i += stride) {
    const uint32_t b = static_cast<uint32_t>(i / mat_sz);
    const uint32_t rem = static_cast<uint32_t>(i - static_cast<uint64_t>(b) * mat_sz);
    const uint32_t r = rem / p.cols;
    const uint32_t c = rem - r * p.cols;
    const float pv = static_cast<float>(param[i]);
    float gv = static_cast<float>(grad[i]);
    if (maximize) gv = -gv;
    const float rv = static_cast<float>(row_var[static_cast<uint64_t>(b) * p.rows + r]);
    const float cv = static_cast<float>(col_var[static_cast<uint64_t>(b) * p.cols + c]);
    const float v = metal::max(rv * cv / row_denom[b], eps1_sq);
    const float u = gv / metal::precise::sqrt(v);
    p_sum += pv * pv;
    u_sum += u * u;
  }
  p_sum = metal::simd_sum(p_sum);
  u_sum = metal::simd_sum(u_sum);
  threadgroup float s_p[8];
  threadgroup float s_u[8];
  if (lane == 0u) {
    s_p[sg] = p_sum;
    s_u[sg] = u_sum;
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fp = (lane < 8u) ? s_p[lane] : 0.0f;
    float fu = (lane < 8u) ? s_u[lane] : 0.0f;
    fp = metal::simd_sum(fp);
    fu = metal::simd_sum(fu);
    if (lane == 0u) {
      partials[tgid] = float2(fp, fu);
    }
  }
}

template <typename T>
kernel void adafactor_factored_apply_kernel(
    device T* param [[buffer(0)]],
    device const T* grad [[buffer(1)]],
    device const T* row_var [[buffer(2)]],
    device const T* col_var [[buffer(3)]],
    device const float* row_denom [[buffer(4)]],
    device const float2* partials [[buffer(5)]],
    constant AdafactorParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.numel) {
    return;
  }
  float p_sum = 0.0f;
  float u_sum = 0.0f;
  for (uint32_t k = 0u; k < p.num_tgs; ++k) {
    const float2 s = partials[k];
    p_sum += s.x;
    u_sum += s.y;
  }
  const float inv_n = 1.0f / static_cast<float>(p.numel);
  const float rms_p = metal::precise::sqrt(p_sum * inv_n);
  const float rms_u = metal::precise::sqrt(u_sum * inv_n);
  const float alpha = metal::max(p.eps2, rms_p) * p.rho;
  const float clip = metal::max(1.0f, rms_u / p.d_val);
  const float scale = alpha / clip;
  const float eps1_sq = p.eps1 * p.eps1;
  const uint64_t mat_sz = static_cast<uint64_t>(p.rows) * static_cast<uint64_t>(p.cols);
  const uint32_t b = static_cast<uint32_t>(tid / mat_sz);
  const uint32_t rem = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * mat_sz);
  const uint32_t r = rem / p.cols;
  const uint32_t c = rem - r * p.cols;
  float gv = static_cast<float>(grad[tid]);
  if ((p.flags & 1u) != 0u) gv = -gv;
  const float rv = static_cast<float>(row_var[static_cast<uint64_t>(b) * p.rows + r]);
  const float cv = static_cast<float>(col_var[static_cast<uint64_t>(b) * p.cols + c]);
  const float v = metal::max(rv * cv / row_denom[b], eps1_sq);
  const float u = gv / metal::precise::sqrt(v);
  float pv = static_cast<float>(param[tid]);
  if ((p.flags & 2u) != 0u) pv *= p.decay_scale;
  param[tid] = static_cast<T>(pv - scale * u);
}

#define REGISTER_EXT_FUSED_OPT(DTYPE)                                          \
  template [[host_name("fused_adagrad_step_" #DTYPE)]] kernel void             \
  fused_adagrad_step_kernel<DTYPE>(                                            \
      device DTYPE*, device DTYPE*, device DTYPE*, device const float*,        \
      device const float*, device const float*, device const float*,           \
      constant OptAdagradParams&, uint);                                       \
  template [[host_name("fused_elem_opt_step_" #DTYPE)]] kernel void            \
  fused_elem_opt_step_kernel<DTYPE>(                                           \
      device DTYPE*, device const DTYPE*, device DTYPE*, device DTYPE*,        \
      device DTYPE*, constant OptElemParams&, uint);                           \
  template [[host_name("adafactor_vec_stats_" #DTYPE)]] kernel void            \
  adafactor_vec_stats_kernel<DTYPE>(                                           \
      device const DTYPE*, device const DTYPE*, device DTYPE*,                 \
      device float2*, constant AdafactorParams&, uint, uint, uint, uint);      \
  template [[host_name("adafactor_vec_apply_" #DTYPE)]] kernel void            \
  adafactor_vec_apply_kernel<DTYPE>(                                           \
      device DTYPE*, device const DTYPE*, device const DTYPE*,                 \
      device const float2*, constant AdafactorParams&, uint);                  \
  template [[host_name("adafactor_factored_rc_" #DTYPE)]] kernel void          \
  adafactor_factored_rc_kernel<DTYPE>(                                         \
      device const DTYPE*, device DTYPE*, device DTYPE*, device float*,        \
      constant AdafactorParams&, uint);                                        \
  template [[host_name("adafactor_factored_stats_" #DTYPE)]] kernel void       \
  adafactor_factored_stats_kernel<DTYPE>(                                      \
      device const DTYPE*, device const DTYPE*, device const DTYPE*,           \
      device const DTYPE*, device const float*, device float2*,                \
      constant AdafactorParams&, uint, uint, uint, uint);                      \
  template [[host_name("adafactor_factored_apply_" #DTYPE)]] kernel void       \
  adafactor_factored_apply_kernel<DTYPE>(                                      \
      device DTYPE*, device const DTYPE*, device const DTYPE*,                 \
      device const DTYPE*, device const float*, device const float2*,          \
      constant AdafactorParams&, uint);

REGISTER_EXT_FUSED_OPT(float)
REGISTER_EXT_FUSED_OPT(half)
REGISTER_EXT_FUSED_OPT(bfloat)
