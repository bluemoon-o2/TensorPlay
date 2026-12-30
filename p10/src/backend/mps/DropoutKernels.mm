#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Generator.h"
#include "OperationUtils.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace mps {

// The bundled Metal shader library (Dropout.metal).
static inline MetalShaderLibrary& lib() {
  return MetalShaderLibrary::getBundledLibrary();
}

namespace {

// Per-process offset for the shader-side Philox RNG.  The seed comes from the
// framework's default generator so manual_seed stays reproducible.
std::atomic<int64_t> g_rng_offset{0};

int dropout_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    default: return -1;
  }
}

MTLComputePipelineState_t get_dropout_pso(bool is_bwd, DType dt) {
  const int slot = dropout_dtype_slot(dt);
  if (slot >= 0) {
    thread_local std::array<MTLComputePipelineState_t, 6> cache = {
        nil, nil, nil, nil, nil, nil};
    const size_t idx = static_cast<size_t>(slot + (is_bwd ? 3 : 0));
    if (cache[idx] != nil) {
      return cache[idx];
    }
    MTLComputePipelineState_t pso = lib().getPipelineStateForFunc(
        (is_bwd ? "dropout_bwd_" : "dropout_fwd_") +
        scalarToMetalTypeString(dt));
    cache[idx] = pso;
    return pso;
  }
  return lib().getPipelineStateForFunc(
      (is_bwd ? "dropout_bwd_" : "dropout_fwd_") + scalarToMetalTypeString(dt));
}

bool is_dropout_float_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

} // namespace

std::tuple<Tensor, Tensor> native_dropout_kernel(const Tensor& input, double p,
                                                  std::optional<bool> train) {
  if (input.numel() == 0 || !train.value_or(false) || p == 0) {
    return std::make_tuple(input.clone(), Tensor::ones_like(input, DType::Bool));
  }
  if (p < 0 || p > 1) {
    TP_THROW(ValueError, "native_dropout: p must be in [0, 1]");
  }
  if (!is_dropout_float_dtype(input.dtype())) {
    TP_THROW(RuntimeError,
             "native_dropout: input must be float32, float16, or bfloat16, got ",
             toString(input.dtype()));
  }

  const float p_comp = static_cast<float>(1.0 - p);
  const float scale = p_comp == 0.0f ? 0.0f : 1.0f / p_comp;

  // Materialize before entering run_serialized to avoid reentrant stream locks.
  Tensor input_c = materializeForGraph(input);
  const std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(input_c.shape());
  Tensor output = Tensor::empty(out_shape, input_c.dtype(), input_c.device());
  Tensor mask = Tensor::empty(out_shape, DType::Bool, input_c.device());
  const int64_t numel = input_c.numel();
  if (numel > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    TP_THROW(RuntimeError,
             "native_dropout: element count exceeds 32-bit Metal shader limit");
  }
  const int64_t seed = static_cast<int64_t>(default_generator().current_seed());
  const int64_t base_offset = g_rng_offset.fetch_add(numel);
  const uint32_t numel_u32 = static_cast<uint32_t>(numel);

  MTLComputePipelineState_t pso = get_dropout_pso(/*is_bwd=*/false, input_c.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, mask, input_c,
                  std::array<float, 2>{p_comp, scale},
                  std::array<long, 2>{seed, base_offset},
                  numel_u32);
      mtl_dispatch1DJob(encoder, pso, (numel_u32 + 3u) / 4u);
    }
  });
  return std::make_tuple(output, mask);
}

Tensor native_dropout_backward_kernel(const Tensor& grad_output,
                                      const Tensor& mask, double scale) {
  if (mask.dtype() != DType::Bool) {
    TP_THROW(RuntimeError,
             "native_dropout_backward: mask must be bool, got ",
             toString(mask.dtype()));
  }
  Tensor grad_promoted = is_dropout_float_dtype(grad_output.dtype())
                             ? grad_output
                             : grad_output.to(DType::Float32);
  const std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(mask.shape());
  if (grad_promoted.numel() == 0) {
    return Tensor::empty(out_shape, grad_promoted.dtype(), grad_promoted.device());
  }

  // Materialize before entering run_serialized to prevent reentrant stream locks.
  Tensor grad_c = materializeForGraph(grad_promoted);
  Tensor mask_c = materializeForGraph(mask);
  const int64_t numel = grad_c.numel();
  if (numel > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return grad_c.mul(mask_c.to(grad_c.dtype())).mul(Scalar(scale));
  }
  Tensor result = Tensor::empty(out_shape, grad_c.dtype(), grad_c.device());
  const uint32_t numel_u32 = static_cast<uint32_t>(numel);

  MTLComputePipelineState_t pso = get_dropout_pso(/*is_bwd=*/true, grad_c.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, result, grad_c, mask_c, static_cast<float>(scale),
                  numel_u32);
      mtl_dispatch1DJob(encoder, pso, (numel_u32 + 3u) / 4u);
    }
  });
  return result;
}

namespace {

constexpr double kAlphaDropoutAlpha = 1.7580993408473766;

double alpha_dropout_scale(double p) {
  return 1.0 /
         std::sqrt((kAlphaDropoutAlpha * kAlphaDropoutAlpha * p + 1.0) *
                   (1.0 - p));
}

MTLComputePipelineState_t get_bernoulli_mask_pso() {
  thread_local MTLComputePipelineState_t pso = nil;
  if (pso == nil) {
    pso = lib().getPipelineStateForFunc("dropout_bernoulli_mask_f32");
  }
  return pso;
}

MTLComputePipelineState_t get_feature_dropout_apply_pso(DType dt) {
  const int slot = dropout_dtype_slot(dt);
  if (slot >= 0) {
    thread_local std::array<MTLComputePipelineState_t, 3> cache = {nil, nil,
                                                                   nil};
    if (cache[static_cast<size_t>(slot)] != nil) {
      return cache[static_cast<size_t>(slot)];
    }
    MTLComputePipelineState_t pso = lib().getPipelineStateForFunc(
        "feature_dropout_apply_" + scalarToMetalTypeString(dt));
    cache[static_cast<size_t>(slot)] = pso;
    return pso;
  }
  return lib().getPipelineStateForFunc("feature_dropout_apply_" +
                                     scalarToMetalTypeString(dt));
}

MTLComputePipelineState_t get_alpha_dropout_pso(bool is_bwd, DType dt) {
  const int slot = dropout_dtype_slot(dt);
  if (slot >= 0) {
    thread_local std::array<MTLComputePipelineState_t, 6> cache = {
        nil, nil, nil, nil, nil, nil};
    const size_t idx = static_cast<size_t>(slot + (is_bwd ? 3 : 0));
    if (cache[idx] != nil) {
      return cache[idx];
    }
    MTLComputePipelineState_t pso = lib().getPipelineStateForFunc(
        (is_bwd ? "alpha_dropout_bwd_" : "alpha_dropout_fwd_") +
        scalarToMetalTypeString(dt));
    cache[idx] = pso;
    return pso;
  }
  return lib().getPipelineStateForFunc(
      (is_bwd ? "alpha_dropout_bwd_" : "alpha_dropout_fwd_") +
      scalarToMetalTypeString(dt));
}

} // namespace

Tensor native_dropout_double_backward_kernel(const Tensor& ggI,
                                             const Tensor& grad,
                                             const Tensor& mask,
                                             double scale) {
  (void)grad;
  return native_dropout_backward_kernel(ggI, mask, scale);
}

std::tuple<Tensor, Tensor> fused_dropout_kernel(
    const Tensor& self, double p, std::optional<Generator> generator) {
  (void)generator;
  // `_fused_dropout` accepts keep probability `p` and returns a uint8 mask.
  Tensor out;
  Tensor mask;
  std::tie(out, mask) = native_dropout_kernel(self, 1.0 - p, true);
  return std::make_tuple(out, mask.to(DType::UInt8));
}

std::tuple<Tensor, Tensor> native_feature_dropout_kernel(const Tensor& input,
                                                         double p) {
  if (p < 0.0 || p >= 1.0) {
    TP_THROW(ValueError, "feature_dropout: p must be in [0, 1)");
  }
  if (input.dim() < 2) {
    TP_THROW(RuntimeError, "feature_dropout requires at least 2D input");
  }
  if (!is_dropout_float_dtype(input.dtype())) {
    TP_THROW(RuntimeError,
             "native_feature_dropout: input must be float32, float16, or "
             "bfloat16, got ",
             toString(input.dtype()));
  }

  std::vector<int64_t> mask_shape =
      static_cast<std::vector<int64_t>>(input.shape());
  for (int64_t d = 2; d < input.dim(); ++d) {
    mask_shape[static_cast<size_t>(d)] = 1;
  }
  int64_t mask_numel = 1;
  for (int64_t s : mask_shape) {
    mask_numel *= s;
  }
  if (input.numel() == 0 || mask_numel == 0) {
    return std::make_tuple(
        input.clone(), Tensor::empty(mask_shape, DType::Float32, input.device()));
  }
  if (p == 0.0) {
    return std::make_tuple(
        input.clone(), Tensor::ones(mask_shape, DType::Float32, input.device()));
  }
  if (mask_numel > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    TP_THROW(RuntimeError,
             "native_feature_dropout: mask element count exceeds 32-bit Metal "
             "shader limit");
  }

  Tensor input_c = materializeForGraph(input);
  const std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(input_c.shape());
  Tensor output = Tensor::empty(out_shape, input_c.dtype(), input_c.device());
  Tensor mask = Tensor::empty(mask_shape, DType::Float32, input_c.device());

  const uint64_t numel = static_cast<uint64_t>(input_c.numel());
  const uint64_t inner = numel / static_cast<uint64_t>(mask_numel);
  const uint32_t mask_numel_u32 = static_cast<uint32_t>(mask_numel);
  const float keep_prob = static_cast<float>(1.0 - p);
  const float scale = static_cast<float>(1.0 / (1.0 - p));
  const int64_t seed = static_cast<int64_t>(default_generator().current_seed());
  const int64_t base_offset = g_rng_offset.fetch_add(mask_numel);

  MTLComputePipelineState_t pso_mask = get_bernoulli_mask_pso();
  MTLComputePipelineState_t pso_apply =
      get_feature_dropout_apply_pso(input_c.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso_mask];
      mtl_setArgs(encoder, mask, keep_prob,
                  std::array<long, 2>{seed, base_offset}, mask_numel_u32);
      mtl_dispatch1DJob(encoder, pso_mask, (mask_numel_u32 + 3u) / 4u);

      [encoder setComputePipelineState:pso_apply];
      mtl_setArgs(encoder, output, input_c, mask, scale,
                  std::array<uint64_t, 2>{numel, inner});
      mtl_dispatch1DJob(encoder, pso_apply,
                        static_cast<NSUInteger>((numel + 3ull) / 4ull));
    }
  });
  return std::make_tuple(output, mask);
}

Tensor feature_dropout_backward_kernel(const Tensor& grad_output,
                                       const Tensor& mask, double p) {
  if (p < 0.0 || p >= 1.0) {
    TP_THROW(ValueError, "feature_dropout_backward: p must be in [0, 1)");
  }
  const double scale = 1.0 / (1.0 - p);
  if (mask.dtype() == DType::Bool && mask.numel() == grad_output.numel()) {
    return native_dropout_backward_kernel(grad_output, mask, scale);
  }
  Tensor grad_promoted = is_dropout_float_dtype(grad_output.dtype())
                             ? grad_output
                             : grad_output.to(DType::Float32);
  const std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(grad_promoted.shape());
  if (grad_promoted.numel() == 0) {
    return Tensor::empty(out_shape, grad_promoted.dtype(),
                         grad_promoted.device());
  }
  const int64_t mask_numel = mask.numel();
  if (mask_numel <= 0 || (grad_promoted.numel() % mask_numel) != 0) {
    return grad_promoted.mul(mask.to(grad_promoted.dtype())).mul(Scalar(scale));
  }

  Tensor grad_c = materializeForGraph(grad_promoted);
  Tensor mask_f32 =
      materializeForGraph(mask.dtype() == DType::Float32 ? mask
                                                         : mask.to(DType::Float32));
  Tensor output = Tensor::empty(out_shape, grad_c.dtype(), grad_c.device());
  const uint64_t numel = static_cast<uint64_t>(grad_c.numel());
  const uint64_t inner = numel / static_cast<uint64_t>(mask_numel);
  const float scale_f = static_cast<float>(scale);

  MTLComputePipelineState_t pso_apply =
      get_feature_dropout_apply_pso(grad_c.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso_apply];
      mtl_setArgs(encoder, output, grad_c, mask_f32, scale_f,
                  std::array<uint64_t, 2>{numel, inner});
      mtl_dispatch1DJob(encoder, pso_apply,
                        static_cast<NSUInteger>((numel + 3ull) / 4ull));
    }
  });
  return output;
}

std::tuple<Tensor, Tensor> native_alpha_dropout_kernel(const Tensor& input,
                                                       double p) {
  if (p < 0.0 || p >= 1.0) {
    TP_THROW(ValueError, "alpha_dropout: p must be in [0, 1)");
  }
  if (!is_dropout_float_dtype(input.dtype())) {
    TP_THROW(RuntimeError,
             "native_alpha_dropout: input must be float32, float16, or "
             "bfloat16, got ",
             toString(input.dtype()));
  }
  const std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(input.shape());
  if (input.numel() == 0) {
    return std::make_tuple(
        input.clone(), Tensor::empty(out_shape, DType::Float32, input.device()));
  }
  if (p == 0.0) {
    return std::make_tuple(
        input.clone(), Tensor::ones(out_shape, DType::Float32, input.device()));
  }
  const int64_t numel = input.numel();
  if (numel > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    TP_THROW(RuntimeError,
             "native_alpha_dropout: element count exceeds 32-bit Metal shader "
             "limit");
  }

  Tensor input_c = materializeForGraph(input);
  Tensor output = Tensor::empty(out_shape, input_c.dtype(), input_c.device());
  Tensor mask = Tensor::empty(out_shape, DType::Float32, input_c.device());

  const double a = alpha_dropout_scale(p);
  const float keep_prob = static_cast<float>(1.0 - p);
  const float a_f = static_cast<float>(a);
  const float alpha_a_f = static_cast<float>(kAlphaDropoutAlpha * a);
  const float drop_bias_f =
      static_cast<float>(kAlphaDropoutAlpha * a * (p - 1.0));
  const int64_t seed = static_cast<int64_t>(default_generator().current_seed());
  const int64_t base_offset = g_rng_offset.fetch_add(numel);
  const uint32_t numel_u32 = static_cast<uint32_t>(numel);

  MTLComputePipelineState_t pso =
      get_alpha_dropout_pso(/*is_bwd=*/false, input_c.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, mask, input_c,
                  std::array<float, 4>{keep_prob, a_f, alpha_a_f, drop_bias_f},
                  std::array<long, 2>{seed, base_offset}, numel_u32);
      mtl_dispatch1DJob(encoder, pso, (numel_u32 + 3u) / 4u);
    }
  });
  return std::make_tuple(output, mask);
}

Tensor alpha_dropout_backward_kernel(const Tensor& grad_output,
                                     const Tensor& mask, double p) {
  if (p < 0.0 || p >= 1.0) {
    TP_THROW(ValueError, "alpha_dropout_backward: p must be in [0, 1)");
  }
  const double a = alpha_dropout_scale(p);
  Tensor grad_promoted = is_dropout_float_dtype(grad_output.dtype())
                             ? grad_output
                             : grad_output.to(DType::Float32);
  const std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(grad_promoted.shape());
  if (grad_promoted.numel() == 0) {
    return Tensor::empty(out_shape, grad_promoted.dtype(),
                         grad_promoted.device());
  }
  const int64_t numel = grad_promoted.numel();
  if (numel != mask.numel() ||
      numel > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return grad_promoted.mul(mask.to(grad_promoted.dtype())).mul(Scalar(a));
  }
  Tensor grad_c = materializeForGraph(grad_promoted);
  Tensor mask_f32 =
      materializeForGraph(mask.dtype() == DType::Float32 ? mask
                                                         : mask.to(DType::Float32));
  Tensor result = Tensor::empty(out_shape, grad_c.dtype(), grad_c.device());
  const uint32_t numel_u32 = static_cast<uint32_t>(numel);
  const float a_f = static_cast<float>(a);

  MTLComputePipelineState_t pso =
      get_alpha_dropout_pso(/*is_bwd=*/true, grad_c.dtype());
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, result, grad_c, mask_f32, a_f, numel_u32);
      mtl_dispatch1DJob(encoder, pso, (numel_u32 + 3u) / 4u);
    }
  });
  return result;
}

TENSORPLAY_LIBRARY_IMPL(MPS, DropoutKernels) {
  m.impl("native_dropout", native_dropout_kernel);
  m.impl("native_dropout_backward", native_dropout_backward_kernel);
  m.impl("native_dropout_double_backward",
         native_dropout_double_backward_kernel);
  m.impl("_fused_dropout", fused_dropout_kernel);
  m.impl("native_feature_dropout", native_feature_dropout_kernel);
  m.impl("_feature_dropout_backward", feature_dropout_backward_kernel);
  m.impl("native_alpha_dropout", native_alpha_dropout_kernel);
  m.impl("_alpha_dropout_backward", alpha_dropout_backward_kernel);
}

} // namespace mps
} // namespace tensorplay
