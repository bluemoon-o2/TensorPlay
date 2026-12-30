#include "Tensor.h"
#include "Dispatcher.h"
#include "GradMode.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "OperationUtils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include "backend/composite/AttentionComposite.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/kernels/Normalization.h"
#include "backend/mps/kernels/common.h"

#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace mps {

// Defined in FactoryKernels.mm.
Tensor& fill_kernel(Tensor& self, const Scalar& value);

// Defined in ReductionKernels.mm.
Tensor sum_kernel(const Tensor& self, DType dtype);
Tensor mean_kernel(const Tensor& self, DType dtype);
Tensor linalg_vector_norm_kernel(
    const Tensor& self, const Scalar& ord,
    const std::optional<std::vector<int64_t>>& dims, bool keepdim,
    std::optional<DType> dtype);

namespace {

namespace ops = tensorplay::tpx::ops;

bool is_metal_loss_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

uint32_t choose_loss_tptg(id<MTLComputePipelineState> pso, uint64_t work_items,
                          uint32_t reads_per_thread = 1) {
  const uint64_t blocks =
      (work_items + static_cast<uint64_t>(reads_per_thread) - 1) /
      static_cast<uint64_t>(reads_per_thread);
  uint32_t max_tptg =
      static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
  max_tptg = std::max<uint32_t>(32u, (max_tptg / 32u) * 32u);
  const uint64_t rounded = 32ull * ((blocks + 31ull) / 32ull);
  uint32_t tptg = static_cast<uint32_t>(
      std::min<uint64_t>(rounded, static_cast<uint64_t>(max_tptg)));
  return std::max<uint32_t>(tptg, 32u);
}

// Binds a contiguous tensor in-place (preserving storage_offset without copying).
void bind_inplace_loss_buffer(id<MTLComputeCommandEncoder> encoder,
                              const Tensor& t, unsigned idx) {
  if (!t.is_contiguous()) {
    TP_THROW(RuntimeError,
             "MPS in-place buffer binding requires a contiguous tensor");
  }
  const size_t byte_offset =
      static_cast<size_t>(t.storage_offset()) * t.itemsize();
  const auto* data_bytes = static_cast<const uint8_t*>(t.data_ptr());
  const void* base_ptr = (data_bytes != nullptr)
      ? static_cast<const void*>(data_bytes - byte_offset)
      : nullptr;
  void* raw_buf = getMTLBufferFromPointer(base_ptr);
  if (!raw_buf && byte_offset == 0) {
    raw_buf = getMTLBufferFromPointer(t.data_ptr());
  }
  if (!raw_buf) {
    TP_THROW(RuntimeError,
             "MPS tensor storage is not managed by the MPS allocator");
  }
  [encoder setBuffer:(__bridge id<MTLBuffer>)raw_buf
              offset:static_cast<NSUInteger>(byte_offset)
             atIndex:idx];
}

Tensor scalarToTensor(const Scalar& s, DType dtype, const Device& device) {
  Tensor t = Tensor({1}, dtype, device);
  fill_kernel(t, s);
  return t;
}

MPSBinaryOpBlock subBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                             MPSGraphTensor* b) {
  return [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock mulBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                             MPSGraphTensor* b) {
  return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock divBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                             MPSGraphTensor* b) {
  return [g divisionWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock leBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                            MPSGraphTensor* b) {
  return [g lessThanOrEqualToWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSUnaryOpBlock absBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g absoluteWithTensor:x name:nil];
};

MPSUnaryOpBlock squareBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g squareWithTensor:x name:nil];
};

MPSUnaryOpBlock signBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g signWithTensor:x name:nil];
};

// reduction: 0=none, 1=mean, 2=sum.
Tensor loss_reduce(const Tensor& x, int64_t reduction) {
  if (reduction == 0) return x;
  if (reduction == 1) return mean_kernel(x, DType::Undefined);
  if (reduction == 2) return sum_kernel(x, DType::Undefined);
  TP_THROW(ValueError, "Invalid reduction mode");
}

// Scales a gradient by 1/numel for mean reduction (reduction == 1).
Tensor scale_grad(const Tensor& g, int64_t reduction, int64_t numel) {
  if (reduction == 1) {
    Tensor inv_numel =
        scalarToTensor(1.0 / static_cast<double>(numel), g.dtype(),
                       g.device());
    return binaryOp("mul", g, inv_numel, mulBlock);
  }
  return g;
}

// Matches LossElemParams in UnaryElementwise.metal.
struct HostLossElemParams {
  uint32_t numel;
  uint32_t flags;
  float p0;
  float p1;
};

id<MTLComputePipelineState> get_cached_loss_pso(const std::string& name) {
  thread_local std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso =
      lib.hasFunction(name) ? lib.getPipelineStateForFunc(name) : nil;
  cache.emplace(name, pso);
  return pso;
}

std::optional<Tensor> dispatch_loss_elem_fwd2(const std::string& op,
                                              const Tensor& input,
                                              const Tensor& target,
                                              float p0 = 0.0f) {
  if (!input.device().is_mps() || !target.device().is_mps() ||
      !is_metal_loss_float(input.dtype())) {
    return std::nullopt;
  }
  const DType dt = input.dtype();
  Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(input.shape()),
      static_cast<std::vector<int64_t>>(tgt.shape()));
  Tensor inp_c = (static_cast<std::vector<int64_t>>(input.shape()) == out_shape)
                     ? materializeForGraph(input)
                     : materializeForGraph(input.expand(out_shape));
  Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == out_shape)
                     ? materializeForGraph(tgt)
                     : materializeForGraph(tgt.expand(out_shape));
  const int64_t numel = inp_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, dt, input.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso(op + "_" + scalarToMetalTypeString(dt));
  if (!pso) {
    return std::nullopt;
  }
  Tensor out = emptyMPS(out_shape, dt, input.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
  HostLossElemParams params{static_cast<uint32_t>(numel), 0u, p0, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:inp_buf offset:0 atIndex:1];
      [encoder setBuffer:tgt_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

std::optional<Tensor> dispatch_loss_elem_bwd3(const std::string& op,
                                              const Tensor& grad_output,
                                              const Tensor& input,
                                              const Tensor& target,
                                              float p0,
                                              float p1) {
  if (!grad_output.device().is_mps() || !input.device().is_mps() ||
      !target.device().is_mps() || !is_metal_loss_float(input.dtype())) {
    return std::nullopt;
  }
  const DType dt = input.dtype();
  const auto in_shape = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t numel = input.numel();
  if (numel == 0) {
    return emptyMPS(in_shape, dt, input.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso(op + "_" + scalarToMetalTypeString(dt));
  if (!pso) {
    return std::nullopt;
  }
  Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
  Tensor go = (grad_output.dtype() == dt) ? grad_output : grad_output.to(dt);
  const bool scalar_g = (go.numel() == 1);
  Tensor inp_c = materializeForGraph(input);
  Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == in_shape)
                     ? materializeForGraph(tgt)
                     : materializeForGraph(tgt.expand(in_shape));
  Tensor go_c = scalar_g
                    ? materializeForGraph(go)
                    : ((static_cast<std::vector<int64_t>>(go.shape()) == in_shape)
                           ? materializeForGraph(go)
                           : materializeForGraph(go.expand(in_shape)));
  Tensor out = emptyMPS(in_shape, dt, input.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> go_buf = mtlBufferOf(go_c);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
  HostLossElemParams params{static_cast<uint32_t>(numel),
                            scalar_g ? 1u : 0u, p0, p1};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:go_buf offset:0 atIndex:1];
      [encoder setBuffer:inp_buf offset:0 atIndex:2];
      [encoder setBuffer:tgt_buf offset:0 atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// MSE loss: L = (x - y)^2
// ---------------------------------------------------------------------------

Tensor mse_loss_kernel(const Tensor& input, const Tensor& target,
                       int64_t reduction) {
  if ((reduction == 1 || reduction == 2) &&
      input.device().is_mps() && target.device().is_mps() &&
      is_metal_loss_float(input.dtype())) {
    const DType dt = input.dtype();
    Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
    const std::vector<int64_t> bshape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(input.shape()),
        static_cast<std::vector<int64_t>>(tgt.shape()));
    int64_t numel = 1;
    for (int64_t d : bshape) numel *= d;
    if (numel > 0 && numel <= 65536) {
      id<MTLComputePipelineState> pso =
          get_cached_loss_pso("mse_reduce_fwd_" + scalarToMetalTypeString(dt));
      if (pso) {
        Tensor inp_c =
            (static_cast<std::vector<int64_t>>(input.shape()) == bshape)
                ? materializeForGraph(input)
                : materializeForGraph(input.expand(bshape));
        Tensor tgt_c =
            (static_cast<std::vector<int64_t>>(tgt.shape()) == bshape)
                ? materializeForGraph(tgt)
                : materializeForGraph(tgt.expand(bshape));
        Tensor out = emptyMPS({}, dt, input.device());
        id<MTLBuffer> out_buf = mtlBufferOf(out);
        id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
        id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
        const float scale = (reduction == 1)
            ? (1.0f / static_cast<float>(numel))
            : 1.0f;
        HostLossElemParams params{static_cast<uint32_t>(numel), 0u, scale, 0.0f};
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:pso];
            [encoder setBuffer:out_buf offset:0 atIndex:0];
            [encoder setBuffer:inp_buf offset:0 atIndex:1];
            [encoder setBuffer:tgt_buf offset:0 atIndex:2];
            [encoder setBytes:&params length:sizeof(params) atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        });
        return out;
      }
    }
  }
  if (auto sq = dispatch_loss_elem_fwd2("mse_elem_fwd", input, target)) {
    return loss_reduce(*sq, reduction);
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor sq = unaryOp("square", diff, squareBlock);
  return loss_reduce(sq, reduction);
}

Tensor mse_loss_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& target, int64_t reduction) {
  const double norm = (reduction == 1)
      ? 2.0 / static_cast<double>(std::max<int64_t>(input.numel(), 1))
      : 2.0;
  if (auto g = dispatch_loss_elem_bwd3("mse_elem_bwd", grad_output, input,
                                       target, static_cast<float>(norm),
                                       0.0f)) {
    return *g;
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor norm_t = scalarToTensor(norm, diff.dtype(), diff.device());
  Tensor scaled = binaryOp("mul", diff, norm_t, mulBlock);
  return binaryOp("mul", scaled, grad_output, mulBlock);
}

// ---------------------------------------------------------------------------
// L1 loss: |x - y| with reduction (0=none, 1=mean, 2=sum)
// ---------------------------------------------------------------------------

Tensor l1_loss_kernel(const Tensor& input, const Tensor& target,
                      int64_t reduction) {
  if (reduction != 0 && reduction != 1 && reduction != 2) {
    TP_THROW(ValueError, "Invalid reduction mode");
  }
  if (auto absd = dispatch_loss_elem_fwd2("l1_elem_fwd", input, target)) {
    return loss_reduce(*absd, reduction);
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor absd = unaryOp("abs", diff, absBlock);
  return loss_reduce(absd, reduction);
}

// ---------------------------------------------------------------------------
// Smooth L1 loss: z = |x-y|; z < beta ? 0.5 z^2 / beta : z - 0.5 beta
// ---------------------------------------------------------------------------

Tensor smooth_l1_loss_kernel(const Tensor& input, const Tensor& target,
                             int64_t reduction, double beta) {
  if (beta < 0) {
    TP_THROW(ValueError,
             "smooth_l1_loss does not support negative values for beta.");
  }
  if (auto elem = dispatch_loss_elem_fwd2("smooth_l1_elem_fwd", input, target,
                                          static_cast<float>(beta))) {
    return loss_reduce(*elem, reduction);
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor absd = unaryOp("abs", diff, absBlock);
  Tensor beta_t = scalarToTensor(beta, diff.dtype(), diff.device());
  Tensor half_over_beta =
      scalarToTensor(0.5 / beta, diff.dtype(), diff.device());
  Tensor half_beta = scalarToTensor(0.5 * beta, diff.dtype(), diff.device());
  Tensor diff_sq = binaryOp("mul", diff, diff, mulBlock);
  Tensor quad = binaryOp("mul", diff_sq, half_over_beta, mulBlock);
  Tensor lin = binaryOp("sub", absd, half_beta, subBlock);
  Tensor cond = binaryOp("le", absd, beta_t, leBlock);
  return loss_reduce(whereOp(cond, quad, lin), reduction);
}

Tensor smooth_l1_loss_backward_kernel(const Tensor& grad_output,
                                      const Tensor& input,
                                      const Tensor& target, int64_t reduction,
                                      double beta) {
  const double norm = (reduction == 1)
      ? 1.0 / static_cast<double>(std::max<int64_t>(input.numel(), 1))
      : 1.0;
  if (auto g = dispatch_loss_elem_bwd3(
          "smooth_l1_elem_bwd", grad_output, input, target,
          static_cast<float>(beta), static_cast<float>(norm))) {
    return *g;
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor absd = unaryOp("abs", diff, absBlock);
  Tensor beta_t = scalarToTensor(beta, diff.dtype(), diff.device());
  Tensor cond = binaryOp("le", absd, beta_t, leBlock);
  Tensor scaled_diff = binaryOp("div", diff, beta_t, divBlock);
  Tensor g_sign = unaryOp("sign", diff, signBlock);
  Tensor g_inner = whereOp(cond, scaled_diff, g_sign);
  Tensor g = binaryOp("mul", g_inner, grad_output, mulBlock);
  return scale_grad(g, reduction, input.numel());
}

// ---------------------------------------------------------------------------
// Huber loss: z = |x-y|; z < delta ? 0.5 z^2 : delta (z - 0.5 delta)
// ---------------------------------------------------------------------------

Tensor huber_loss_kernel(const Tensor& input, const Tensor& target,
                         int64_t reduction, double delta) {
  if (delta <= 0) {
    TP_THROW(ValueError,
             "huber_loss does not support non-positive values for delta.");
  }
  if (auto elem = dispatch_loss_elem_fwd2("huber_elem_fwd", input, target,
                                          static_cast<float>(delta))) {
    return loss_reduce(*elem, reduction);
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor absd = unaryOp("abs", diff, absBlock);
  Tensor delta_t = scalarToTensor(delta, diff.dtype(), diff.device());
  Tensor half_delta = scalarToTensor(0.5 * delta, diff.dtype(), diff.device());
  Tensor diff_sq = binaryOp("mul", diff, diff, mulBlock);
  Tensor quad = binaryOp("mul", diff_sq,
                         scalarToTensor(0.5, diff.dtype(), diff.device()),
                         mulBlock);
  Tensor abs_minus_half = binaryOp("sub", absd, half_delta, subBlock);
  Tensor lin = binaryOp("mul", delta_t, abs_minus_half, mulBlock);
  Tensor cond = binaryOp("le", absd, delta_t, leBlock);
  return loss_reduce(whereOp(cond, quad, lin), reduction);
}

Tensor huber_loss_backward_kernel(const Tensor& grad_output,
                                  const Tensor& input, const Tensor& target,
                                  int64_t reduction, double delta) {
  const double norm = (reduction == 1)
      ? 1.0 / static_cast<double>(std::max<int64_t>(input.numel(), 1))
      : 1.0;
  if (auto g = dispatch_loss_elem_bwd3(
          "huber_elem_bwd", grad_output, input, target,
          static_cast<float>(delta), static_cast<float>(norm))) {
    return *g;
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor absd = unaryOp("abs", diff, absBlock);
  Tensor delta_t = scalarToTensor(delta, diff.dtype(), diff.device());
  Tensor cond = binaryOp("le", absd, delta_t, leBlock);
  Tensor g_sign = unaryOp("sign", diff, signBlock);
  Tensor scaled_sign = binaryOp("mul", delta_t, g_sign, mulBlock);
  Tensor g_inner = whereOp(cond, diff, scaled_sign);
  Tensor g = binaryOp("mul", g_inner, grad_output, mulBlock);
  return scale_grad(g, reduction, input.numel());
}

// ---------------------------------------------------------------------------
// Binary cross entropy with logits (numerically stable single-dispatch Metal)
// ---------------------------------------------------------------------------

Tensor binary_cross_entropy_with_logits_kernel(
    const Tensor& input, const Tensor& target,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& pos_weight, int64_t reduction) {
  if (!input.device().is_mps() || !target.device().is_mps()) {
    TP_THROW(RuntimeError,
             "binary_cross_entropy_with_logits: inputs must be on MPS");
  }
  const DType dt = input.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "binary_cross_entropy_with_logits MPS supports Float32/Float16/BFloat16");
  }
  Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(input.shape()),
      static_cast<std::vector<int64_t>>(tgt.shape()));
  Tensor inp_c = (static_cast<std::vector<int64_t>>(input.shape()) == out_shape)
                     ? materializeForGraph(input)
                     : materializeForGraph(input.expand(out_shape));
  Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == out_shape)
                     ? materializeForGraph(tgt)
                     : materializeForGraph(tgt.expand(out_shape));
  const int64_t numel = inp_c.numel();
  if (numel == 0) {
    return loss_reduce(emptyMPS(out_shape, dt, input.device()), reduction);
  }
  const bool has_w = weight.has_value() && weight->defined();
  const bool has_pw = pos_weight.has_value() && pos_weight->defined();
  Tensor w_c = inp_c;
  if (has_w) {
    Tensor wt = (weight->dtype() == dt) ? *weight : weight->to(dt);
    w_c = (static_cast<std::vector<int64_t>>(wt.shape()) == out_shape)
              ? materializeForGraph(wt)
              : materializeForGraph(wt.expand(out_shape));
  }
  Tensor pw_c = inp_c;
  if (has_pw) {
    Tensor pwt = (pos_weight->dtype() == dt) ? *pos_weight : pos_weight->to(dt);
    pw_c = (static_cast<std::vector<int64_t>>(pwt.shape()) == out_shape)
               ? materializeForGraph(pwt)
               : materializeForGraph(pwt.expand(out_shape));
  }
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso("bce_logits_elem_fwd_" + scalarToMetalTypeString(dt));
  Tensor out = emptyMPS(out_shape, dt, input.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
  id<MTLBuffer> w_buf = mtlBufferOf(w_c);
  id<MTLBuffer> pw_buf = mtlBufferOf(pw_c);
  HostLossElemParams params{
      static_cast<uint32_t>(numel),
      (has_w ? 2u : 0u) | (has_pw ? 4u : 0u),
      0.0f, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:inp_buf offset:0 atIndex:1];
      [encoder setBuffer:tgt_buf offset:0 atIndex:2];
      [encoder setBuffer:w_buf offset:0 atIndex:3];
      [encoder setBuffer:pw_buf offset:0 atIndex:4];
      [encoder setBytes:&params length:sizeof(params) atIndex:5];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return loss_reduce(out, reduction);
}

Tensor binary_cross_entropy_with_logits_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& pos_weight, int64_t reduction) {
  const DType dt = input.dtype();
  const auto in_shape = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t numel = input.numel();
  if (numel == 0) {
    return emptyMPS(in_shape, dt, input.device());
  }
  Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
  Tensor go = (grad_output.dtype() == dt) ? grad_output : grad_output.to(dt);
  const bool scalar_g = (go.numel() == 1);
  Tensor inp_c = materializeForGraph(input);
  Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == in_shape)
                     ? materializeForGraph(tgt)
                     : materializeForGraph(tgt.expand(in_shape));
  Tensor go_c = scalar_g
                    ? materializeForGraph(go)
                    : ((static_cast<std::vector<int64_t>>(go.shape()) == in_shape)
                           ? materializeForGraph(go)
                           : materializeForGraph(go.expand(in_shape)));
  const bool has_w = weight.has_value() && weight->defined();
  const bool has_pw = pos_weight.has_value() && pos_weight->defined();
  Tensor w_c = inp_c;
  if (has_w) {
    Tensor wt = (weight->dtype() == dt) ? *weight : weight->to(dt);
    w_c = (static_cast<std::vector<int64_t>>(wt.shape()) == in_shape)
              ? materializeForGraph(wt)
              : materializeForGraph(wt.expand(in_shape));
  }
  Tensor pw_c = inp_c;
  if (has_pw) {
    Tensor pwt = (pos_weight->dtype() == dt) ? *pos_weight : pos_weight->to(dt);
    pw_c = (static_cast<std::vector<int64_t>>(pwt.shape()) == in_shape)
               ? materializeForGraph(pwt)
               : materializeForGraph(pwt.expand(in_shape));
  }
  const float norm = (reduction == 1)
      ? static_cast<float>(1.0 / static_cast<double>(numel))
      : 1.0f;
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso("bce_logits_elem_bwd_" + scalarToMetalTypeString(dt));
  Tensor out = emptyMPS(in_shape, dt, input.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> go_buf = mtlBufferOf(go_c);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
  id<MTLBuffer> w_buf = mtlBufferOf(w_c);
  id<MTLBuffer> pw_buf = mtlBufferOf(pw_c);
  HostLossElemParams params{
      static_cast<uint32_t>(numel),
      (scalar_g ? 1u : 0u) | (has_w ? 2u : 0u) | (has_pw ? 4u : 0u),
      norm, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:go_buf offset:0 atIndex:1];
      [encoder setBuffer:inp_buf offset:0 atIndex:2];
      [encoder setBuffer:tgt_buf offset:0 atIndex:3];
      [encoder setBuffer:w_buf offset:0 atIndex:4];
      [encoder setBuffer:pw_buf offset:0 atIndex:5];
      [encoder setBytes:&params length:sizeof(params) atIndex:6];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor binary_cross_entropy_with_logits_target_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& pos_weight, int64_t reduction) {
  (void)target;
  // dL/dy = -x + (pos_weight - 1) * softplus(-x)
  Tensor g;
  if (pos_weight.has_value() && pos_weight->defined()) {
    Tensor neg_in = input.neg();
    Tensor max_v = neg_in.clamp_min(Scalar(0.0));
    Tensor sp = max_v.add(
        max_v.neg().exp().add(neg_in.sub(max_v).exp()).log());
    g = neg_in.add(pos_weight->sub(Scalar(1.0)).mul(sp));
  } else {
    g = input.neg();
  }
  if (weight.has_value() && weight->defined()) {
    g = g.mul(*weight);
  }
  g = g.mul(grad_output);
  if (reduction == 1 && input.numel() > 0) {
    g = g.mul(Scalar(1.0 / static_cast<double>(input.numel())));
  }
  return g;
}

// ---------------------------------------------------------------------------
// Binary cross entropy: L = -w (y ln(x) + (1-y) ln(1-x))
// ---------------------------------------------------------------------------

Tensor binary_cross_entropy_kernel(const Tensor& input, const Tensor& target,
                                   const std::optional<Tensor>& weight,
                                   int64_t reduction) {
  if (!input.device().is_mps() || !target.device().is_mps()) {
    TP_THROW(RuntimeError, "binary_cross_entropy: inputs must be on MPS");
  }
  const DType dt = input.dtype();
  if (is_metal_loss_float(dt)) {
    Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(input.shape()),
        static_cast<std::vector<int64_t>>(tgt.shape()));
    Tensor inp_c = (static_cast<std::vector<int64_t>>(input.shape()) == out_shape)
                       ? materializeForGraph(input)
                       : materializeForGraph(input.expand(out_shape));
    Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == out_shape)
                       ? materializeForGraph(tgt)
                       : materializeForGraph(tgt.expand(out_shape));
    const int64_t numel = inp_c.numel();
    if (numel == 0) {
      return loss_reduce(emptyMPS(out_shape, dt, input.device()), reduction);
    }
    if (numel <= std::numeric_limits<uint32_t>::max()) {
      const bool has_w = weight.has_value() && weight->defined();
      Tensor w_c = inp_c;
      if (has_w) {
        Tensor wt = (weight->dtype() == dt) ? *weight : weight->to(dt);
        w_c = (static_cast<std::vector<int64_t>>(wt.shape()) == out_shape)
                  ? materializeForGraph(wt)
                  : materializeForGraph(wt.expand(out_shape));
      }
      id<MTLComputePipelineState> pso =
          get_cached_loss_pso("bce_elem_fwd_" + scalarToMetalTypeString(dt));
      if (pso) {
        Tensor out = emptyMPS(out_shape, dt, input.device());
        id<MTLBuffer> out_buf = mtlBufferOf(out);
        id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
        id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
        id<MTLBuffer> w_buf = mtlBufferOf(w_c);
        HostLossElemParams params{static_cast<uint32_t>(numel),
                                  has_w ? 2u : 0u, 0.0f, 0.0f};
        const uint32_t ilp = p10::metal::ILP_PER_THREAD;
        const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:pso];
            [encoder setBuffer:out_buf offset:0 atIndex:0];
            [encoder setBuffer:inp_buf offset:0 atIndex:1];
            [encoder setBuffer:tgt_buf offset:0 atIndex:2];
            [encoder setBuffer:w_buf offset:0 atIndex:3];
            [encoder setBytes:&params length:sizeof(params) atIndex:4];
            mtl_dispatch1DJob(encoder, pso, threads);
          }
        });
        return loss_reduce(out, reduction);
      }
    }
  }
  TP_THROW(NotImplementedError,
           "binary_cross_entropy on MPS requires Float32/Float16/BFloat16");
}

Tensor binary_cross_entropy_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    const std::optional<Tensor>& weight, int64_t reduction) {
  const DType dt = input.dtype();
  const auto in_shape = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t numel = input.numel();
  if (numel == 0) {
    return emptyMPS(in_shape, dt, input.device());
  }
  if (is_metal_loss_float(dt) && numel <= std::numeric_limits<uint32_t>::max()) {
    Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
    Tensor go = (grad_output.dtype() == dt) ? grad_output : grad_output.to(dt);
    const bool scalar_g = (go.numel() == 1);
    Tensor inp_c = materializeForGraph(input);
    Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == in_shape)
                       ? materializeForGraph(tgt)
                       : materializeForGraph(tgt.expand(in_shape));
    Tensor go_c = scalar_g
                      ? materializeForGraph(go)
                      : ((static_cast<std::vector<int64_t>>(go.shape()) == in_shape)
                             ? materializeForGraph(go)
                             : materializeForGraph(go.expand(in_shape)));
    const bool has_w = weight.has_value() && weight->defined();
    Tensor w_c = inp_c;
    if (has_w) {
      Tensor wt = (weight->dtype() == dt) ? *weight : weight->to(dt);
      w_c = (static_cast<std::vector<int64_t>>(wt.shape()) == in_shape)
                ? materializeForGraph(wt)
                : materializeForGraph(wt.expand(in_shape));
    }
    const float norm = (reduction == 1)
        ? static_cast<float>(1.0 / static_cast<double>(numel))
        : 1.0f;
    id<MTLComputePipelineState> pso =
        get_cached_loss_pso("bce_elem_bwd_" + scalarToMetalTypeString(dt));
    if (pso) {
      Tensor out = emptyMPS(in_shape, dt, input.device());
      id<MTLBuffer> out_buf = mtlBufferOf(out);
      id<MTLBuffer> go_buf = mtlBufferOf(go_c);
      id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
      id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
      id<MTLBuffer> w_buf = mtlBufferOf(w_c);
      HostLossElemParams params{
          static_cast<uint32_t>(numel),
          (scalar_g ? 1u : 0u) | (has_w ? 2u : 0u),
          norm, 0.0f};
      const uint32_t ilp = p10::metal::ILP_PER_THREAD;
      const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          auto encoder = stream->commandEncoder();
          [encoder setComputePipelineState:pso];
          [encoder setBuffer:out_buf offset:0 atIndex:0];
          [encoder setBuffer:go_buf offset:0 atIndex:1];
          [encoder setBuffer:inp_buf offset:0 atIndex:2];
          [encoder setBuffer:tgt_buf offset:0 atIndex:3];
          [encoder setBuffer:w_buf offset:0 atIndex:4];
          [encoder setBytes:&params length:sizeof(params) atIndex:5];
          mtl_dispatch1DJob(encoder, pso, threads);
        }
      });
      return out;
    }
  }
  TP_THROW(NotImplementedError,
           "binary_cross_entropy_backward on MPS requires Float32/Float16/BFloat16");
}

// ---------------------------------------------------------------------------
// Zero-sync native Metal NLL loss forward & backward (1D/2D and 4D spatial)
//
// All computation runs asynchronously on MPS with FP32 accumulation.
// Out-of-range targets are reported via MPSStream::errorBuffer() without
// stalling the hot path.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> nll_loss_dispatch_fwd(
    const Tensor& input_c, const Tensor& target_i64,
    const std::optional<Tensor>& weight_arg, int64_t rows, int64_t num_classes,
    int64_t spatial, const std::vector<int64_t>& none_out_shape, bool no_batch,
    int64_t reduction, int64_t ignore_index) {
  if (reduction != 0 && reduction != 1 && reduction != 2) {
    TP_THROW(ValueError, "Invalid reduction mode");
  }
  const DType dt = input_c.dtype();
  const bool has_w = weight_arg.has_value() && weight_arg->defined();
  Tensor weight_f32;
  if (has_w) {
    if (!weight_arg->device().is_mps()) {
      TP_THROW(RuntimeError, "nll_loss: weight must be on MPS");
    }
    if (weight_arg->numel() != num_classes) {
      TP_THROW(RuntimeError, "weight tensor should be defined either for all ",
               num_classes, " classes or no classes");
    }
    weight_f32 = materializeForGraph(
        weight_arg->dtype() == DType::Float32
            ? *weight_arg
            : weight_arg->to(DType::Float32));
  }

  Tensor dummy_w = has_w ? weight_f32
                         : Tensor::empty({1}, DType::Float32, input_c.device());
  const std::string dt_str = scalarToMetalTypeString(dt);
  MPSStream* mpsStream = getCurrentMPSStream();

  if (reduction == 0) {
    Tensor per_sample = Tensor::empty(none_out_shape, dt, input_c.device());
    Tensor tw = Tensor::empty({}, dt, input_c.device());
    if (rows == 0) {
      fill_kernel(tw, 0.0);
      return std::make_tuple(per_sample, tw);
    }
    NLLLossParams params{static_cast<uint32_t>(rows),
                         static_cast<uint32_t>(num_classes),
                         static_cast<uint32_t>(spatial),
                         0u,
                         ignore_index,
                         (has_w ? 1u : 0u) | (no_batch ? 2u : 0u),
                         1u};
    id<MTLComputePipelineState> pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
            "nll_loss_fwd_none_" + dt_str);
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso];
        mtl_setArgs(encoder, per_sample, tw, input_c, target_i64, dummy_w,
                    params, mpsStream->errorBuffer());
        mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(rows));
      }
    });
    return std::make_tuple(per_sample, tw);
  }

  // Mean (reduction == 1) or Sum (reduction == 2).
  Tensor out = Tensor::empty({}, dt, input_c.device());
  Tensor tw = Tensor::empty({}, dt, input_c.device());
  if (rows == 0) {
    fill_kernel(tw, 0.0);
    fill_kernel(out, reduction == 1 ? std::numeric_limits<double>::quiet_NaN()
                                    : 0.0);
    return std::make_tuple(out, tw);
  }

  constexpr int64_t kTwoStageThreshold = 4096;
  if (rows <= kTwoStageThreshold) {
    NLLLossParams params{static_cast<uint32_t>(rows),
                         static_cast<uint32_t>(num_classes),
                         static_cast<uint32_t>(spatial),
                         static_cast<uint32_t>(reduction),
                         ignore_index,
                         has_w ? 1u : 0u,
                         1u};
    id<MTLComputePipelineState> pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
            "nll_loss_fwd_reduce_single_" + dt_str);
    const uint32_t tptg = choose_loss_tptg(pso, static_cast<uint64_t>(rows));
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso];
        mtl_setArgs(encoder, out, tw, input_c, target_i64, dummy_w, params,
                    mpsStream->errorBuffer());
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
      }
    });
  } else {
    const uint32_t num_groups = static_cast<uint32_t>(
        std::min<int64_t>(256, (rows + 1023) / 1024));
    Tensor part_loss = Tensor::empty({static_cast<int64_t>(num_groups)},
                                     DType::Float32, input_c.device());
    Tensor part_weight = Tensor::empty({static_cast<int64_t>(num_groups)},
                                       DType::Float32, input_c.device());
    NLLLossParams params{static_cast<uint32_t>(rows),
                         static_cast<uint32_t>(num_classes),
                         static_cast<uint32_t>(spatial),
                         static_cast<uint32_t>(reduction),
                         ignore_index,
                         has_w ? 1u : 0u,
                         num_groups};
    id<MTLComputePipelineState> pso_part =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
            "nll_loss_fwd_reduce_part_" + dt_str);
    id<MTLComputePipelineState> pso_fin =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
            "nll_loss_fwd_reduce_final_" + dt_str);
    const uint32_t fin_tptg =
        choose_loss_tptg(pso_fin, static_cast<uint64_t>(num_groups));
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso_part];
        mtl_setArgs(encoder, part_loss, part_weight, input_c, target_i64,
                    dummy_w, params, mpsStream->errorBuffer());
        [encoder dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [encoder setComputePipelineState:pso_fin];
        mtl_setArgs(encoder, out, tw, part_loss, part_weight, params);
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(fin_tptg, 1, 1)];
      }
    });
  }

  return std::make_tuple(out, tw);
}

Tensor nll_loss_dispatch_bwd(
    const Tensor& grad_output, const Tensor& input, const Tensor& target_i64,
    const std::optional<Tensor>& weight_arg, int64_t rows, int64_t num_classes,
    int64_t spatial, int64_t reduction, int64_t ignore_index,
    const Tensor& total_weight) {
  if (reduction != 0 && reduction != 1 && reduction != 2) {
    TP_THROW(ValueError, "Invalid reduction mode");
  }
  const DType dt = input.dtype();
  Tensor grad_input = Tensor::zeros(
      static_cast<std::vector<int64_t>>(input.shape()), dt, input.device());
  if (rows == 0) {
    return grad_input;
  }

  const bool has_w = weight_arg.has_value() && weight_arg->defined();
  Tensor weight_f32;
  if (has_w) {
    if (!weight_arg->device().is_mps()) {
      TP_THROW(RuntimeError, "nll_loss_backward: weight must be on MPS");
    }
    if (weight_arg->numel() != num_classes) {
      TP_THROW(RuntimeError, "weight tensor should be defined either for all ",
               num_classes, " classes or no classes");
    }
    weight_f32 = materializeForGraph(
        weight_arg->dtype() == DType::Float32
            ? *weight_arg
            : weight_arg->to(DType::Float32));
  }
  Tensor dummy_w = has_w ? weight_f32
                         : Tensor::empty({1}, DType::Float32, input.device());

  Tensor grad_out_c = materializeForGraph(
      grad_output.dtype() == dt ? grad_output : grad_output.to(dt));

  NLLLossParams params{static_cast<uint32_t>(rows),
                       static_cast<uint32_t>(num_classes),
                       static_cast<uint32_t>(spatial),
                       static_cast<uint32_t>(reduction),
                       ignore_index,
                       has_w ? 1u : 0u,
                       1u};

  MPSStream* mpsStream = getCurrentMPSStream();

  // Keep total_weight entirely on device as an FP32 buffer (zero host sync).
  Tensor tw_f32;
  if (total_weight.defined()) {
    tw_f32 = materializeForGraph(
        total_weight.dtype() == DType::Float32
            ? total_weight
            : total_weight.to(DType::Float32));
  } else if (reduction == 1) {
    tw_f32 = Tensor::empty({}, DType::Float32, input.device());
    id<MTLComputePipelineState> pso_tw =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
            "nll_loss_compute_total_weight");
    const uint32_t tw_tptg =
        choose_loss_tptg(pso_tw, static_cast<uint64_t>(rows));
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso_tw];
        mtl_setArgs(encoder, tw_f32, target_i64, dummy_w, params,
                    mpsStream->errorBuffer());
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tw_tptg, 1, 1)];
      }
    });
  } else {
    tw_f32 = dummy_w;
  }

  id<MTLComputePipelineState> pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          "nll_loss_bwd_" + scalarToMetalTypeString(dt));
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, grad_input, grad_out_c, target_i64, dummy_w, tw_f32,
                  params, mpsStream->errorBuffer());
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(rows));
    }
  });

  return grad_input;
}

std::tuple<Tensor, Tensor> nll_loss_kernel(
    const Tensor& input_arg, const Tensor& target_arg,
    const std::optional<Tensor>& weight_arg, int64_t reduction,
    int64_t ignore_index) {
  if (!input_arg.device().is_mps() || !target_arg.device().is_mps()) {
    TP_THROW(RuntimeError, "nll_loss: input and target must be on MPS");
  }
  if (!is_metal_loss_float(input_arg.dtype())) {
    TP_THROW(NotImplementedError,
             "nll_loss MPS supports Float32, Float16, and BFloat16 only");
  }
  if (input_arg.dim() != 1 && input_arg.dim() != 2) {
    TP_THROW(RuntimeError, "nll_loss: expected 1D or 2D input");
  }
  const bool no_batch = (input_arg.dim() == 1);
  const int64_t n_batch = no_batch ? 1 : input_arg.size(0);
  const int64_t n_classes = no_batch ? input_arg.size(0) : input_arg.size(1);
  if (target_arg.numel() != n_batch) {
    TP_THROW(ValueError, "nll_loss: expected target of ", n_batch,
             " elements, got ", target_arg.numel());
  }

  Tensor input_c = materializeForGraph(input_arg);
  Tensor target_i64 = materializeForGraph(
      target_arg.dtype() == DType::Int64 ? target_arg
                                         : target_arg.to(DType::Int64));
  std::vector<int64_t> none_shape =
      no_batch ? std::vector<int64_t>{} : std::vector<int64_t>{n_batch};
  return nll_loss_dispatch_fwd(input_c, target_i64, weight_arg, n_batch,
                               n_classes, /*spatial=*/1, none_shape, no_batch,
                               reduction, ignore_index);
}

Tensor nll_loss_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    const std::optional<Tensor>& weight, int64_t reduction,
    int64_t ignore_index, const Tensor& total_weight) {
  if (!input.device().is_mps() || !target.device().is_mps() ||
      !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "nll_loss_backward: inputs must be on MPS");
  }
  if (!is_metal_loss_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "nll_loss backward MPS supports Float32, Float16, and BFloat16 "
             "only");
  }
  if (input.dim() != 1 && input.dim() != 2) {
    TP_THROW(RuntimeError, "nll_loss_backward: expected 1D or 2D input");
  }
  const bool no_batch = (input.dim() == 1);
  const int64_t n_batch = no_batch ? 1 : input.size(0);
  const int64_t n_classes = no_batch ? input.size(0) : input.size(1);
  if (target.numel() != n_batch) {
    TP_THROW(ValueError, "nll_loss_backward: expected target of ", n_batch,
             " elements, got ", target.numel());
  }

  Tensor target_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  return nll_loss_dispatch_bwd(grad_output, input, target_i64, weight, n_batch,
                               n_classes, /*spatial=*/1, reduction,
                               ignore_index, total_weight);
}

std::tuple<Tensor, Tensor> nll_loss2d_kernel(
    const Tensor& input, const Tensor& target,
    const std::optional<Tensor>& weight, int64_t reduction,
    int64_t ignore_index) {
  if (!input.device().is_mps() || !target.device().is_mps()) {
    TP_THROW(RuntimeError, "nll_loss2d: input and target must be on MPS");
  }
  if (!is_metal_loss_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "nll_loss2d MPS supports Float32, Float16, and BFloat16 only");
  }
  if (input.dim() != 4) {
    TP_THROW(RuntimeError, "nll_loss2d: Expected 4D input");
  }
  if (target.dim() != 3) {
    TP_THROW(RuntimeError, "nll_loss2d: Expected 3D target");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);
  if (target.size(0) != N || target.size(1) != H || target.size(2) != W) {
    TP_THROW(RuntimeError,
             "nll_loss2d: target shape must match input spatial dims");
  }
  const int64_t spatial = H * W;
  const int64_t rows = N * spatial;

  Tensor input_c = materializeForGraph(input);
  Tensor target_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  return nll_loss_dispatch_fwd(input_c, target_i64, weight, rows, C, spatial,
                               {N, H, W}, /*no_batch=*/false, reduction,
                               ignore_index);
}

Tensor nll_loss2d_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    const std::optional<Tensor>& weight, int64_t reduction,
    int64_t ignore_index, const Tensor& total_weight) {
  if (!input.device().is_mps() || !target.device().is_mps() ||
      !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError, "nll_loss2d_backward: inputs must be on MPS");
  }
  if (!is_metal_loss_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "nll_loss2d backward MPS supports Float32, Float16, and BFloat16 "
             "only");
  }
  if (input.dim() != 4) {
    TP_THROW(RuntimeError, "nll_loss2d_backward: Expected 4D input");
  }
  if (target.dim() != 3) {
    TP_THROW(RuntimeError, "nll_loss2d_backward: Expected 3D target");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);
  if (target.size(0) != N || target.size(1) != H || target.size(2) != W) {
    TP_THROW(RuntimeError,
             "nll_loss2d_backward: target shape must match input spatial dims");
  }
  const int64_t spatial = H * W;
  const int64_t rows = N * spatial;

  Tensor target_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  return nll_loss_dispatch_bwd(grad_output, input, target_i64, weight, rows, C,
                               spatial, reduction, ignore_index, total_weight);
}

// ---------------------------------------------------------------------------
// Native Metal Fused Cross-Entropy Forward & In-Place Backward
// ---------------------------------------------------------------------------

struct FusedCEPsoSet {
  id<MTLComputePipelineState> fwd_vec8 = nil;
  id<MTLComputePipelineState> fwd_split_vec8 = nil;
  id<MTLComputePipelineState> fwd_split_combine = nil;
  id<MTLComputePipelineState> fwd_scalar = nil;
  id<MTLComputePipelineState> bwd_vec8 = nil;
  id<MTLComputePipelineState> bwd_scalar = nil;
  id<MTLComputePipelineState> reduce_loss = nil;
  id<MTLComputePipelineState> bwd_out_vec8 = nil;
  id<MTLComputePipelineState> bwd_out_scalar = nil;
  uint32_t max_tptg_vec8 = 512;
  uint32_t max_tptg_split_vec8 = 512;
  uint32_t max_tptg_scalar = 512;
  uint32_t max_tptg_bwd_out_vec8 = 512;
  uint32_t max_tptg_bwd_out_scalar = 512;
};

struct HostFusedCEReduceParams {
  uint32_t rows;
  uint32_t is_mean;  // bit 0: mean vs sum, bit 1: skip writing inv_valid_out
  int64_t ignore_index;
};

int loss_float_dtype_slot(DType dt) {
  switch (dt) {
    case DType::Float32: return 0;
    case DType::Float16: return 1;
    case DType::BFloat16: return 2;
    default: return -1;
  }
}

const FusedCEPsoSet& get_fused_ce_psos(DType dt) {
  static std::mutex mu;
  static FusedCEPsoSet cache[3];
  static std::atomic<bool> ready[3]{};
  const int slot = loss_float_dtype_slot(dt);
  if (ready[slot].load(std::memory_order_acquire)) {
    return cache[slot];
  }
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[slot].load(std::memory_order_relaxed)) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    auto& lib = MetalShaderLibrary::getBundledLibrary();
    FusedCEPsoSet s;
    s.fwd_vec8 = lib.getPipelineStateForFunc("fused_ce_fwd_vec8_" + dt_str);
    s.fwd_split_vec8 =
        lib.getPipelineStateForFunc("fused_ce_fwd_split_vec8_" + dt_str);
    s.fwd_split_combine =
        lib.getPipelineStateForFunc("fused_ce_fwd_split_combine_" + dt_str);
    s.fwd_scalar = lib.getPipelineStateForFunc("fused_ce_fwd_" + dt_str);
    s.bwd_vec8 =
        lib.getPipelineStateForFunc("fused_ce_bwd_inplace_vec8_" + dt_str);
    s.bwd_scalar =
        lib.getPipelineStateForFunc("fused_ce_bwd_inplace_" + dt_str);
    mpsRegisterPsoAccessMask((__bridge void*)s.fwd_vec8, 0x18u, 0x07u);
    mpsRegisterPsoAccessMask((__bridge void*)s.fwd_split_vec8, 0x0Cu, 0x03u);
    mpsRegisterPsoAccessMask((__bridge void*)s.fwd_split_combine, 0x78u, 0x07u);
    mpsRegisterPsoAccessMask((__bridge void*)s.fwd_scalar, 0x18u, 0x07u);
    mpsRegisterPsoAccessMask((__bridge void*)s.bwd_vec8, 0x1Fu, 0x01u);
    mpsRegisterPsoAccessMask((__bridge void*)s.bwd_scalar, 0x1Fu, 0x01u);
    if (lib.hasFunction("fused_ce_reduce_loss")) {
      s.reduce_loss = lib.getPipelineStateForFunc("fused_ce_reduce_loss");
      mpsRegisterPsoAccessMask((__bridge void*)s.reduce_loss, 0x0Cu, 0x03u);
    }
    if (lib.hasFunction("fused_ce_bwd_out_vec8_" + dt_str)) {
      s.bwd_out_vec8 =
          lib.getPipelineStateForFunc("fused_ce_bwd_out_vec8_" + dt_str);
      mpsRegisterPsoAccessMask((__bridge void*)s.bwd_out_vec8, 0x7Eu, 0x01u);
    }
    if (lib.hasFunction("fused_ce_bwd_out_" + dt_str)) {
      s.bwd_out_scalar =
          lib.getPipelineStateForFunc("fused_ce_bwd_out_" + dt_str);
      mpsRegisterPsoAccessMask((__bridge void*)s.bwd_out_scalar, 0x7Eu, 0x01u);
    }
    auto round_max = [](id<MTLComputePipelineState> p) -> uint32_t {
      if (!p) return 512u;
      return std::max<uint32_t>(
          32u,
          (static_cast<uint32_t>([p maxTotalThreadsPerThreadgroup]) / 32u) * 32u);
    };
    s.max_tptg_vec8 = round_max(s.fwd_vec8);
    s.max_tptg_split_vec8 = round_max(s.fwd_split_vec8);
    s.max_tptg_scalar = round_max(s.fwd_scalar);
    s.max_tptg_bwd_out_vec8 = round_max(s.bwd_out_vec8);
    s.max_tptg_bwd_out_scalar = round_max(s.bwd_out_scalar);
    cache[slot] = s;
    ready[slot].store(true, std::memory_order_release);
  }
  return cache[slot];
}

uint32_t choose_fused_ce_fwd_tptg(DType dt, int64_t V, bool vec8_ok,
                                  const FusedCEPsoSet& psos) {
  if (vec8_ok) {
    uint32_t tptg = 256u;
    if (dt == DType::Float32) {
      const uint64_t num_vec4 = static_cast<uint64_t>(V >> 2);
      if (num_vec4 <= 2048ull) {
        const uint64_t pairs = (num_vec4 + 1ull) >> 1;
        tptg = static_cast<uint32_t>(std::clamp<uint64_t>(
            32ull * ((pairs + 31ull) / 32ull), 32ull, 1024ull));
      } else {
        tptg = 1024u;
      }
    } else {
      const uint64_t num_vec8 = static_cast<uint64_t>(V >> 3);
      if (num_vec8 <= 128ull) {
        tptg = static_cast<uint32_t>(
            std::max<uint64_t>(32ull, ((num_vec8 + 31ull) / 32ull) * 32ull));
      } else if (num_vec8 <= 2048ull) {
        tptg = 128u;
      } else {
        tptg = 1024u;
      }
    }
    return std::min<uint32_t>(tptg, psos.max_tptg_vec8);
  }
  const uint64_t rounded =
      32ull * ((static_cast<uint64_t>(V) + 127ull) / 128ull);
  return static_cast<uint32_t>(std::clamp<uint64_t>(
      rounded, 32ull, std::min<uint32_t>(512u, psos.max_tptg_scalar)));
}

enum class FusedCEStatsMode : uint8_t {
  None = 0,     // Inference: skip maxes/sums/inv_valid writes & allocations.
  MaxSum = 1,   // Full (maxes, sums, scalar inv_valid) for legacy callers.
  LseOnly = 2,  // Compact (-lse * log2e, [inv_v, log2(inv_v)]) without sums.
};

// Unified native fused CE forward encoder: optionally fuses the scalar mean/sum
// reduction in the same command encoder and saves either nothing, (maxes, sums),
// or compact (-lse * log2e) + [inv_v, log2(inv_v)].
void launch_fused_ce_fwd_encoded(
    const Tensor& logits, const Tensor& target, int64_t ignore_index,
    int64_t reduction, FusedCEStatsMode stats_mode,
    Tensor& out_loss, Tensor& maxes, Tensor& sums, Tensor& inv_valid) {
  if (!logits.device().is_mps() || !target.device().is_mps()) {
    TP_THROW(RuntimeError, "_fused_ce_fwd: logits and target must be on MPS");
  }
  if (logits.dim() != 2 || target.dim() != 1 ||
      logits.size(0) != target.size(0)) {
    TP_THROW(RuntimeError,
             "_fused_ce_fwd: expected 2-D logits [R,V] and 1-D target [R]");
  }
  const DType dt = logits.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "_fused_ce_fwd MPS supports Float32, Float16, and BFloat16 only");
  }

  const bool need_stats = (stats_mode != FusedCEStatsMode::None);
  const bool lse_only = (stats_mode == FusedCEStatsMode::LseOnly);
  const bool need_sums = (stats_mode == FusedCEStatsMode::MaxSum);
  const int64_t R = logits.size(0);
  const int64_t V = logits.size(1);
  if (R == 0 || V == 0) {
    Tensor tok_loss = Tensor::zeros({R}, DType::Float32, logits.device());
    if (need_stats) {
      maxes = Tensor::zeros({R}, DType::Float32, logits.device());
      if (need_sums) {
        sums = Tensor::ones({R}, DType::Float32, logits.device());
      }
    }
    if (reduction == 0) {
      out_loss = tok_loss;
      if (need_stats) {
        inv_valid = maxes;
      }
    } else {
      out_loss = Tensor::zeros({}, DType::Float32, logits.device());
      if (need_stats) {
        inv_valid = lse_only
                        ? Tensor::zeros({2}, DType::Float32, logits.device())
                        : Tensor::ones({}, DType::Float32, logits.device());
      }
    }
    return;
  }

  const std::vector<int64_t> row_shape{R};
  Tensor tok_loss(row_shape, DType::Float32, logits.device());
  if (need_stats) {
    maxes = Tensor(row_shape, DType::Float32, logits.device());
    if (need_sums) {
      sums = Tensor(row_shape, DType::Float32, logits.device());
    }
  }

  Tensor logits_tmp;
  const Tensor* logits_p = &logits;
  if (!logits.is_contiguous() || logits.storage_offset() != 0) {
    logits_tmp = materializeForGraph(logits);
    logits_p = &logits_tmp;
  }
  Tensor target_tmp;
  const Tensor* target_p = &target;
  if (target.dtype() != DType::Int64 || !target.is_contiguous() ||
      target.storage_offset() != 0) {
    target_tmp = materializeForGraph(target.dtype() == DType::Int64
                                         ? target
                                         : target.to(DType::Int64));
    target_p = &target_tmp;
  }

  const FusedCEPsoSet& psos = get_fused_ce_psos(dt);
  const bool vec8_ok =
      (V % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(logits_p->data_ptr()) % 16 == 0);
  const bool do_reduce = (reduction != 0);
  if (do_reduce && psos.reduce_loss == nil) {
    TP_THROW(RuntimeError,
             "_fused_ce_fwd: fused_ce_reduce_loss shader pipeline unavailable");
  }

  if (do_reduce) {
    const std::vector<int64_t> scalar_shape{};
    out_loss = Tensor(scalar_shape, DType::Float32, logits.device());
    if (need_stats) {
      if (lse_only) {
        const std::vector<int64_t> inv2_shape{2};
        inv_valid = Tensor(inv2_shape, DType::Float32, logits.device());
      } else {
        inv_valid = Tensor(scalar_shape, DType::Float32, logits.device());
      }
    }
  } else {
    out_loss = tok_loss;
    if (need_stats) {
      inv_valid = maxes;
    }
  }

  void* tok_buf = getMTLBufferFromPointer(tok_loss.data_ptr());
  void* max_buf = need_stats ? getMTLBufferFromPointer(maxes.data_ptr()) : tok_buf;
  void* sum_buf = need_sums ? getMTLBufferFromPointer(sums.data_ptr()) : max_buf;
  void* log_buf = getMTLBufferFromPointer(logits_p->data_ptr());
  void* tgt_buf = getMTLBufferFromPointer(target_p->data_ptr());
  void* loss_buf = do_reduce ? getMTLBufferFromPointer(out_loss.data_ptr()) : tok_buf;
  void* inv_buf = (do_reduce && need_stats)
                      ? getMTLBufferFromPointer(inv_valid.data_ptr())
                      : loss_buf;
  if (!tok_buf || !max_buf || !sum_buf || !log_buf || !tgt_buf || !loss_buf ||
      !inv_buf) {
    TP_THROW(RuntimeError,
             "_fused_ce_fwd: MPS tensor storage is not managed by MPS allocator");
  }

  const uint32_t fwd_flags = lse_only ? 2u : (need_stats ? 0u : 1u);
  const uint32_t red_flags = (reduction == 1 ? 1u : 0u) |
                             (need_stats ? (lse_only ? 4u : 0u) : 2u);
  const HostFusedCEReduceParams red_params{
      static_cast<uint32_t>(R), red_flags, ignore_index};
  id<MTLComputePipelineState> pso_red = psos.reduce_loss;
  MPSStream* mpsStream = getCurrentMPSStream();

  if (vec8_ok && R < 64 && V >= 16384) {
    const uint32_t num_splits = static_cast<uint32_t>(
        std::min<int64_t>(32, std::max<int64_t>(2, V / 4096)));
    const std::vector<int64_t> part_shape{R, static_cast<int64_t>(num_splits)};
    Tensor part_max(part_shape, DType::Float32, logits.device());
    Tensor part_sum(part_shape, DType::Float32, logits.device());
    void* pmax_buf = getMTLBufferFromPointer(part_max.data_ptr());
    void* psum_buf = getMTLBufferFromPointer(part_sum.data_ptr());
    FusedCEParams params{static_cast<uint32_t>(R), static_cast<uint32_t>(V),
                         ignore_index, fwd_flags, num_splits};
    const uint32_t split_tptg =
        std::min<uint32_t>(256u, psos.max_tptg_split_vec8);
    id<MTLComputePipelineState> pso_split = psos.fwd_split_vec8;
    id<MTLComputePipelineState> pso_comb = psos.fwd_split_combine;
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
        [encoder setComputePipelineState:pso_split];
        [encoder setBuffer:(__bridge id<MTLBuffer>)pmax_buf offset:0 atIndex:0];
        [encoder setBuffer:(__bridge id<MTLBuffer>)psum_buf offset:0 atIndex:1];
        [encoder setBuffer:(__bridge id<MTLBuffer>)log_buf offset:0 atIndex:2];
        [encoder setBuffer:(__bridge id<MTLBuffer>)tgt_buf offset:0 atIndex:3];
        [encoder setBytes:&params length:sizeof(params) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake(num_splits,
                                                  static_cast<NSUInteger>(R), 1)
                threadsPerThreadgroup:MTLSizeMake(split_tptg, 1, 1)];

        [encoder setComputePipelineState:pso_comb];
        [encoder setBuffer:(__bridge id<MTLBuffer>)tok_buf offset:0 atIndex:0];
        [encoder setBuffer:(__bridge id<MTLBuffer>)max_buf offset:0 atIndex:1];
        [encoder setBuffer:(__bridge id<MTLBuffer>)sum_buf offset:0 atIndex:2];
        [encoder setBuffer:(__bridge id<MTLBuffer>)pmax_buf offset:0 atIndex:3];
        [encoder setBuffer:(__bridge id<MTLBuffer>)psum_buf offset:0 atIndex:4];
        [encoder setBuffer:(__bridge id<MTLBuffer>)log_buf offset:0 atIndex:5];
        [encoder setBuffer:(__bridge id<MTLBuffer>)tgt_buf offset:0 atIndex:6];
        [encoder setBytes:&params length:sizeof(params) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(R), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (do_reduce) {
          [encoder setComputePipelineState:pso_red];
          [encoder setBuffer:(__bridge id<MTLBuffer>)loss_buf offset:0 atIndex:0];
          [encoder setBuffer:(__bridge id<MTLBuffer>)inv_buf offset:0 atIndex:1];
          [encoder setBuffer:(__bridge id<MTLBuffer>)tok_buf offset:0 atIndex:2];
          [encoder setBuffer:(__bridge id<MTLBuffer>)tgt_buf offset:0 atIndex:3];
          [encoder setBytes:&red_params length:sizeof(red_params) atIndex:4];
          [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
    });
    return;
  }

  FusedCEParams params{static_cast<uint32_t>(R), static_cast<uint32_t>(V),
                       ignore_index, fwd_flags, 1u};
  id<MTLComputePipelineState> pso = vec8_ok ? psos.fwd_vec8 : psos.fwd_scalar;
  const uint32_t tptg = choose_fused_ce_fwd_tptg(dt, V, vec8_ok, psos);

  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:(__bridge id<MTLBuffer>)tok_buf offset:0 atIndex:0];
      [encoder setBuffer:(__bridge id<MTLBuffer>)max_buf offset:0 atIndex:1];
      [encoder setBuffer:(__bridge id<MTLBuffer>)sum_buf offset:0 atIndex:2];
      [encoder setBuffer:(__bridge id<MTLBuffer>)log_buf offset:0 atIndex:3];
      [encoder setBuffer:(__bridge id<MTLBuffer>)tgt_buf offset:0 atIndex:4];
      [encoder setBytes:&params length:sizeof(params) atIndex:5];
      [encoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(R), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];

      if (do_reduce) {
        [encoder setComputePipelineState:pso_red];
        [encoder setBuffer:(__bridge id<MTLBuffer>)loss_buf offset:0 atIndex:0];
        [encoder setBuffer:(__bridge id<MTLBuffer>)inv_buf offset:0 atIndex:1];
        [encoder setBuffer:(__bridge id<MTLBuffer>)tok_buf offset:0 atIndex:2];
        [encoder setBuffer:(__bridge id<MTLBuffer>)tgt_buf offset:0 atIndex:3];
        [encoder setBytes:&red_params length:sizeof(red_params) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }
  });
}

std::tuple<Tensor, Tensor, Tensor> fused_ce_fwd_kernel(
    const Tensor& logits, const Tensor& target, int64_t ignore_index) {
  Tensor tok_loss, maxes, sums, inv_valid;
  launch_fused_ce_fwd_encoded(logits, target, ignore_index, /*reduction=*/0,
                              FusedCEStatsMode::MaxSum, tok_loss, maxes, sums,
                              inv_valid);
  return std::make_tuple(tok_loss, maxes, sums);
}

Tensor fused_ce_bwd_inplace_kernel(
    const Tensor& logits, const Tensor& target, const Tensor& maxes,
    const Tensor& sums, const Tensor& grad_out, int64_t ignore_index) {
  if (!logits.device().is_mps() || !target.device().is_mps() ||
      !maxes.device().is_mps() || !sums.device().is_mps() ||
      !grad_out.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_fused_ce_bwd_inplace: all inputs must be on MPS");
  }
  if (!logits.is_contiguous()) {
    TP_THROW(RuntimeError,
             "_fused_ce_bwd_inplace: logits must be contiguous");
  }
  if (logits.dim() != 2) {
    TP_THROW(RuntimeError,
             "_fused_ce_bwd_inplace: expected 2-D logits [R,V]");
  }
  const DType dt = logits.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "_fused_ce_bwd_inplace MPS supports Float32, Float16, and "
             "BFloat16 only");
  }

  const int64_t R = logits.size(0);
  const int64_t V = logits.size(1);
  if (R == 0 || V == 0) {
    return logits;
  }

  Tensor target_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  Tensor maxes_f32 = materializeForGraph(
      maxes.dtype() == DType::Float32 ? maxes : maxes.to(DType::Float32));
  Tensor sums_f32 = materializeForGraph(
      sums.dtype() == DType::Float32 ? sums : sums.to(DType::Float32));
  Tensor grad_f32 = materializeForGraph(
      grad_out.dtype() == DType::Float32 ? grad_out
                                         : grad_out.to(DType::Float32));
  const bool scalar_grad = (grad_out.dim() == 0);

  FusedCEParams params{static_cast<uint32_t>(R), static_cast<uint32_t>(V),
                       ignore_index, scalar_grad ? 1u : 0u, 1u};
  const FusedCEPsoSet& psos = get_fused_ce_psos(dt);
  const bool vec8_ok =
      (V % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0);
  id<MTLComputePipelineState> pso = vec8_ok ? psos.bwd_vec8 : psos.bwd_scalar;
  const uint32_t tptg = vec8_ok
      ? std::min<uint32_t>(256u, choose_loss_tptg(pso, static_cast<uint64_t>(V >> 3), 1))
      : std::min<uint32_t>(256u, choose_loss_tptg(pso, static_cast<uint64_t>(V), 4));
  const uint64_t units = vec8_ok ? static_cast<uint64_t>(V >> 3)
                                 : static_cast<uint64_t>(V);
  const uint64_t elems_per_tg =
      static_cast<uint64_t>(tptg) * (vec8_ok ? 1ull : 4ull);
  const uint32_t grid_x =
      static_cast<uint32_t>((units + elems_per_tg - 1ull) / elems_per_tg);

  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      bind_inplace_loss_buffer(encoder, logits, 0);
      set_shader_arg(encoder, target_i64, 1);
      set_shader_arg(encoder, maxes_f32, 2);
      set_shader_arg(encoder, sums_f32, 3);
      set_shader_arg(encoder, grad_f32, 4);
      set_shader_arg(encoder, params, 5);
      [encoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(grid_x),
                                           static_cast<NSUInteger>(R), 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });

  return logits;
}

// ---------------------------------------------------------------------------
// Extended MPS losses: kl_div, l1_loss_backward, pairwise_distance,
// triplet_margin_loss, multi_margin_loss, multilabel_margin_loss,
// multilabel_soft_margin_loss, and native GPU CTC loss + backward
// ---------------------------------------------------------------------------

struct LossNoGradGuard {
  bool prev;
  LossNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~LossNoGradGuard() { GradMode::set_enabled(prev); }
};

struct HostRowLossElemParams {
  uint32_t numel;
  uint32_t flags;
  float p0;
  float p1;
};

struct HostMultiMarginParams {
  uint32_t nframe;
  uint32_t dim;
  uint32_t p_order;
  uint32_t flags;
  float margin;
  float scale;
};

struct HostMultiLabelMarginParams {
  uint32_t nframe;
  uint32_t dim;
  uint32_t flags;
  float scale;
};

struct HostCtcLossParams {
  uint32_t max_input_len;
  uint32_t batch_size;
  uint32_t num_labels;
  uint32_t max_target_len;
  uint32_t blank;
  uint32_t target_stride;
  uint32_t grad_stride;
  uint32_t flags;
};

void check_loss_reduction(int64_t reduction) {
  if (reduction != 0 && reduction != 1 && reduction != 2) {
    TP_THROW(ValueError, "Invalid reduction mode");
  }
}

// KL Divergence forward & backward
Tensor kl_div_kernel_mps(const Tensor& input, const Tensor& target,
                         int64_t reduction, bool log_target) {
  check_loss_reduction(reduction);
  const DType dt = input.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "kl_div on MPS requires Float32/Float16/BFloat16");
  }
  LossNoGradGuard ng;
  Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(input.shape()),
      static_cast<std::vector<int64_t>>(tgt.shape()));
  Tensor inp_c = (static_cast<std::vector<int64_t>>(input.shape()) == out_shape)
                     ? materializeForGraph(input)
                     : materializeForGraph(input.expand(out_shape));
  Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == out_shape)
                     ? materializeForGraph(tgt)
                     : materializeForGraph(tgt.expand(out_shape));
  const int64_t numel = inp_c.numel();
  if (numel == 0) {
    return loss_reduce(emptyMPS(out_shape, dt, input.device()), reduction);
  }
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso("kl_div_elem_fwd_" + scalarToMetalTypeString(dt));
  Tensor out = emptyMPS(out_shape, dt, input.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
  HostRowLossElemParams params{static_cast<uint32_t>(numel),
                               log_target ? 1u : 0u, 0.0f, 0.0f};
  const uint32_t threads = static_cast<uint32_t>((numel + 3) / 4);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:inp_buf offset:0 atIndex:1];
      [encoder setBuffer:tgt_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return loss_reduce(out, reduction);
}

Tensor kl_div_backward_kernel_mps(const Tensor& grad_output,
                                  const Tensor& input, const Tensor& target,
                                  int64_t reduction, bool log_target) {
  check_loss_reduction(reduction);
  const DType dt = input.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "kl_div_backward on MPS requires Float32/Float16/BFloat16");
  }
  const auto in_shape = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t numel = input.numel();
  if (numel == 0) {
    return emptyMPS(in_shape, dt, input.device());
  }
  LossNoGradGuard ng;
  Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
  Tensor go = (grad_output.dtype() == dt) ? grad_output : grad_output.to(dt);
  const bool scalar_g = (go.numel() == 1);
  Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == in_shape)
                     ? materializeForGraph(tgt)
                     : materializeForGraph(tgt.expand(in_shape));
  Tensor go_c = scalar_g
                    ? materializeForGraph(go)
                    : ((static_cast<std::vector<int64_t>>(go.shape()) == in_shape)
                           ? materializeForGraph(go)
                           : materializeForGraph(go.expand(in_shape)));
  const float norm = (reduction == 1)
                         ? static_cast<float>(1.0 / static_cast<double>(numel))
                         : 1.0f;
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso("kl_div_elem_bwd_" + scalarToMetalTypeString(dt));
  Tensor out = emptyMPS(in_shape, dt, input.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> go_buf = mtlBufferOf(go_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
  HostRowLossElemParams params{
      static_cast<uint32_t>(numel),
      (scalar_g ? 1u : 0u) | (log_target ? 2u : 0u),
      norm, 0.0f};
  const uint32_t threads = static_cast<uint32_t>((numel + 3) / 4);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:go_buf offset:0 atIndex:1];
      [encoder setBuffer:tgt_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

// L1 loss backward
Tensor l1_loss_backward_kernel_mps(const Tensor& grad_output,
                                   const Tensor& input, const Tensor& target,
                                   int64_t reduction) {
  check_loss_reduction(reduction);
  const DType dt = input.dtype();
  const auto in_shape = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t numel = input.numel();
  if (numel == 0) {
    return emptyMPS(in_shape, dt, input.device());
  }
  LossNoGradGuard ng;
  if (is_metal_loss_float(dt)) {
    Tensor tgt = (target.dtype() == dt) ? target : target.to(dt);
    Tensor go = (grad_output.dtype() == dt) ? grad_output : grad_output.to(dt);
    const bool scalar_g = (go.numel() == 1);
    Tensor inp_c = materializeForGraph(input);
    Tensor tgt_c = (static_cast<std::vector<int64_t>>(tgt.shape()) == in_shape)
                       ? materializeForGraph(tgt)
                       : materializeForGraph(tgt.expand(in_shape));
    Tensor go_c = scalar_g
                      ? materializeForGraph(go)
                      : ((static_cast<std::vector<int64_t>>(go.shape()) == in_shape)
                             ? materializeForGraph(go)
                             : materializeForGraph(go.expand(in_shape)));
    const float norm =
        (reduction == 1)
            ? static_cast<float>(1.0 / static_cast<double>(numel))
            : 1.0f;
    id<MTLComputePipelineState> pso =
        get_cached_loss_pso("l1_elem_bwd_" + scalarToMetalTypeString(dt));
    if (pso) {
      Tensor out = emptyMPS(in_shape, dt, input.device());
      id<MTLBuffer> out_buf = mtlBufferOf(out);
      id<MTLBuffer> go_buf = mtlBufferOf(go_c);
      id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
      id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_c);
      HostRowLossElemParams params{static_cast<uint32_t>(numel),
                                   scalar_g ? 1u : 0u, norm, 0.0f};
      const uint32_t threads = static_cast<uint32_t>((numel + 3) / 4);
      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          auto encoder = stream->commandEncoder();
          [encoder setComputePipelineState:pso];
          [encoder setBuffer:out_buf offset:0 atIndex:0];
          [encoder setBuffer:go_buf offset:0 atIndex:1];
          [encoder setBuffer:inp_buf offset:0 atIndex:2];
          [encoder setBuffer:tgt_buf offset:0 atIndex:3];
          [encoder setBytes:&params length:sizeof(params) atIndex:4];
          mtl_dispatch1DJob(encoder, pso, threads);
        }
      });
      return out;
    }
  }
  Tensor diff = binaryOp("sub", input, target, subBlock);
  Tensor sgn = unaryOp("sign", diff, signBlock);
  Tensor g = binaryOp("mul", sgn, grad_output, mulBlock);
  return scale_grad(g, reduction, numel);
}

// Pairwise distance & Triplet margin loss
Tensor pairwise_distance_kernel_mps(const Tensor& x1, const Tensor& x2,
                                    double p, double eps, bool keepdim) {
  Tensor diff = x1.sub(x2).add(Scalar(eps));
  if (diff.dim() == 0) {
    TP_THROW(RuntimeError,
             "pairwise_distance: inputs must be at least 1-dimensional");
  }
  const int64_t dim = diff.dim() - 1;
  return linalg_vector_norm_kernel(diff, Scalar(p), std::vector<int64_t>{dim},
                                   keepdim, std::nullopt);
}

Tensor triplet_margin_loss_kernel_mps(const Tensor& anchor,
                                      const Tensor& positive,
                                      const Tensor& negative, double margin,
                                      double p, double eps, bool swap,
                                      int64_t reduction) {
  check_loss_reduction(reduction);
  const int64_t a_dim = anchor.dim();
  const int64_t p_dim = positive.dim();
  const int64_t n_dim = negative.dim();
  if (a_dim != p_dim || p_dim != n_dim) {
    TP_THROW(RuntimeError,
             "The anchor, positive, and negative tensors are expected to "
             "have the same number of dimensions, but got: anchor ",
             a_dim, "D, positive ", p_dim, "D, and negative ", n_dim,
             "D inputs");
  }
  Tensor dist_pos =
      pairwise_distance_kernel_mps(anchor, positive, p, eps, false);
  Tensor dist_neg =
      pairwise_distance_kernel_mps(anchor, negative, p, eps, false);
  if (swap) {
    dist_neg = ops::minimum(
        dist_neg,
        pairwise_distance_kernel_mps(positive, negative, p, eps, false));
  }
  Tensor raw = dist_pos.sub(dist_neg).add(Scalar(margin));
  Tensor zero_t = Tensor::zeros_like(raw);
  Tensor loss = ops::where(raw.lt(Scalar(0.0)), zero_t, raw);
  if (loss.dtype() != DType::Float32) {
    loss = loss.to(DType::Float32);
  }
  return loss_reduce(loss, reduction);
}

// Multi-margin loss forward & backward
void multi_margin_shape_check_mps(int64_t& nframe, int64_t& dim,
                                  const Tensor& input, const Tensor& target,
                                  const std::optional<Tensor>& weight) {
  const int64_t ndims = input.dim();
  if (!((ndims == 2 && input.size(1) != 0) ||
        (ndims == 1 && input.size(0) != 0) || ndims == 0)) {
    TP_THROW(RuntimeError,
             "multi_margin_loss: Expected non-empty vector or matrix with "
             "optional 0-dim batch size");
  }
  if (ndims <= 1) {
    nframe = 1;
    dim = (ndims == 0) ? 1 : input.size(0);
  } else {
    nframe = input.size(0);
    dim = input.size(1);
  }
  if (!(target.dim() <= 1 && target.numel() == nframe)) {
    TP_THROW(RuntimeError,
             "multi_margin_loss: target tensor should be 1-D with size equal "
             "to batch size");
  }
  if (weight.has_value() && weight->defined()) {
    if (!(weight->dim() <= 1 && weight->numel() == dim)) {
      TP_THROW(RuntimeError,
               "multi_margin_loss: inconsistent weight size, expected ", dim);
    }
  }
}

void check_target_bounds_mps(const Tensor& target_i64, int64_t lo, int64_t hi,
                             const char* msg) {
  if (target_i64.numel() == 0) {
    return;
  }
  synchronizeHostAccess();
  const int64_t* ptr = target_i64.data_ptr<int64_t>();
  const int64_t n = target_i64.numel();
  for (int64_t i = 0; i < n; ++i) {
    if (ptr[i] < lo || ptr[i] >= hi) {
      TP_THROW(RuntimeError, msg);
    }
  }
}

Tensor multi_margin_loss_kernel_mps(const Tensor& self, const Tensor& target,
                                    const Scalar& p_scalar,
                                    const Scalar& margin_scalar,
                                    const std::optional<Tensor>& weight,
                                    int64_t reduction) {
  check_loss_reduction(reduction);
  const int64_t p_val = p_scalar.to<int64_t>();
  if (p_val != 1 && p_val != 2) {
    TP_THROW(ValueError, "multi_margin_loss: only p == 1 and p == 2 supported");
  }
  const DType dt = self.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "multi_margin_loss on MPS requires Float32/Float16/BFloat16");
  }
  int64_t nframe = 0;
  int64_t dim = 0;
  multi_margin_shape_check_mps(nframe, dim, self, target, weight);
  const bool per_row = (reduction == 0 && target.dim() > 0);
  if (self.numel() == 0) {
    if (per_row) {
      return emptyMPS({nframe}, dt, self.device());
    }
    return scalarToTensor(Scalar(0.0), dt, self.device()).reshape({});
  }
  LossNoGradGuard ng;
  Tensor inp_c = materializeForGraph(self);
  Tensor tgt_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  check_target_bounds_mps(tgt_i64, 0, dim,
                          "multi_margin_loss: target out of range");
  const bool has_w = weight.has_value() && weight->defined();
  Tensor w_c = has_w
                   ? materializeForGraph(weight->dtype() == dt
                                             ? *weight
                                             : weight->to(dt))
                   : inp_c;
  Tensor out_rows = emptyMPS({nframe}, dt, self.device());
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso("multi_margin_fwd_" + scalarToMetalTypeString(dt));
  id<MTLBuffer> out_buf = mtlBufferOf(out_rows);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_i64);
  id<MTLBuffer> w_buf = mtlBufferOf(w_c);
  HostMultiMarginParams params{
      static_cast<uint32_t>(nframe),
      static_cast<uint32_t>(dim),
      static_cast<uint32_t>(p_val),
      has_w ? 1u : 0u,
      static_cast<float>(margin_scalar.toDouble()),
      1.0f};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:inp_buf offset:0 atIndex:1];
      [encoder setBuffer:tgt_buf offset:0 atIndex:2];
      [encoder setBuffer:w_buf offset:0 atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(nframe));
    }
  });
  if (per_row) {
    return out_rows;
  }
  if (reduction == 0) {
    return out_rows.reshape({});
  }
  return loss_reduce(out_rows, reduction);
}

Tensor multi_margin_loss_backward_kernel_mps(
    const Tensor& grad_output, const Tensor& self, const Tensor& target,
    const Scalar& p_scalar, const Scalar& margin_scalar,
    const std::optional<Tensor>& weight, int64_t reduction) {
  check_loss_reduction(reduction);
  const int64_t p_val = p_scalar.to<int64_t>();
  if (p_val != 1 && p_val != 2) {
    TP_THROW(ValueError,
             "multi_margin_loss_backward: only p == 1 and p == 2 supported");
  }
  const DType dt = self.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "multi_margin_loss_backward on MPS requires Float32/Float16/BFloat16");
  }
  int64_t nframe = 0;
  int64_t dim = 0;
  multi_margin_shape_check_mps(nframe, dim, self, target, weight);
  Tensor grad_in =
      emptyMPS(static_cast<std::vector<int64_t>>(self.shape()), dt,
               self.device());
  if (self.numel() == 0) {
    return grad_in;
  }
  LossNoGradGuard ng;
  Tensor inp_c = materializeForGraph(self);
  Tensor tgt_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  check_target_bounds_mps(tgt_i64, 0, dim,
                          "multi_margin_loss: target out of range");
  Tensor go_c = materializeForGraph(
      grad_output.dtype() == dt ? grad_output : grad_output.to(dt));
  const bool has_w = weight.has_value() && weight->defined();
  Tensor w_c = has_w
                   ? materializeForGraph(weight->dtype() == dt
                                             ? *weight
                                             : weight->to(dt))
                   : inp_c;
  const bool scalar_g = (reduction != 0 || go_c.dim() == 0 || go_c.numel() == 1);
  const float scale =
      (reduction == 1)
          ? static_cast<float>(1.0 / (static_cast<double>(nframe) * dim))
          : static_cast<float>(1.0 / static_cast<double>(dim));
  id<MTLComputePipelineState> pso =
      get_cached_loss_pso("multi_margin_bwd_" + scalarToMetalTypeString(dt));
  id<MTLBuffer> gi_buf = mtlBufferOf(grad_in);
  id<MTLBuffer> go_buf = mtlBufferOf(go_c);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_i64);
  id<MTLBuffer> w_buf = mtlBufferOf(w_c);
  HostMultiMarginParams params{
      static_cast<uint32_t>(nframe),
      static_cast<uint32_t>(dim),
      static_cast<uint32_t>(p_val),
      (has_w ? 1u : 0u) | (scalar_g ? 2u : 0u),
      static_cast<float>(margin_scalar.toDouble()),
      scale};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:gi_buf offset:0 atIndex:0];
      [encoder setBuffer:go_buf offset:0 atIndex:1];
      [encoder setBuffer:inp_buf offset:0 atIndex:2];
      [encoder setBuffer:tgt_buf offset:0 atIndex:3];
      [encoder setBuffer:w_buf offset:0 atIndex:4];
      [encoder setBytes:&params length:sizeof(params) atIndex:5];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(nframe));
    }
  });
  return grad_in;
}

// Multi-label margin loss forward & backward
void multilabel_shape_check_mps(int64_t& nframe, int64_t& dim,
                                const Tensor& input, const Tensor& target) {
  const int64_t ndims = input.dim();
  if (!((ndims == 2 && input.size(1) != 0) ||
        (ndims == 1 && input.size(0) != 0) || ndims == 0)) {
    TP_THROW(RuntimeError,
             "multilabel_margin_loss: Expected non-empty vector or matrix with "
             "optional 0-dim batch size");
  }
  if (ndims <= 1) {
    nframe = 1;
    dim = (ndims == 0) ? 1 : input.size(0);
    if (!(target.dim() <= 1 && target.numel() == dim)) {
      TP_THROW(RuntimeError,
               "multilabel_margin_loss: inconsistent target size");
    }
  } else {
    nframe = input.size(0);
    dim = input.size(1);
    if (!(target.dim() == 2 && target.size(0) == nframe &&
          target.size(1) == dim)) {
      TP_THROW(RuntimeError,
               "multilabel_margin_loss: inconsistent target size");
    }
  }
}

std::tuple<Tensor, Tensor> multilabel_margin_loss_forward_kernel_mps(
    const Tensor& self, const Tensor& target, int64_t reduction) {
  check_loss_reduction(reduction);
  const DType dt = self.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "multilabel_margin_loss_forward on MPS requires Float32/Float16/BFloat16");
  }
  int64_t nframe = 0;
  int64_t dim = 0;
  multilabel_shape_check_mps(nframe, dim, self, target);
  const bool scalar_out = (reduction != 0 || target.dim() <= 1);
  Tensor is_target = Tensor::zeros(
      static_cast<std::vector<int64_t>>(target.shape()), dt, self.device());
  if (self.numel() == 0) {
    Tensor out = scalar_out
                     ? scalarToTensor(Scalar(0.0), dt, self.device()).reshape({})
                     : emptyMPS({nframe}, dt, self.device());
    return std::make_tuple(out, is_target);
  }
  LossNoGradGuard ng;
  Tensor inp_c = materializeForGraph(self);
  Tensor tgt_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  check_target_bounds_mps(tgt_i64, -1, dim,
                          "multilabel_margin_loss: target is out of range");
  Tensor out_rows = emptyMPS({nframe}, dt, self.device());
  id<MTLComputePipelineState> pso = get_cached_loss_pso(
      "multilabel_margin_fwd_" + scalarToMetalTypeString(dt));
  id<MTLBuffer> out_buf = mtlBufferOf(out_rows);
  id<MTLBuffer> is_buf = mtlBufferOf(is_target);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_i64);
  HostMultiLabelMarginParams params{static_cast<uint32_t>(nframe),
                                    static_cast<uint32_t>(dim), 0u, 1.0f};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:is_buf offset:0 atIndex:1];
      [encoder setBuffer:inp_buf offset:0 atIndex:2];
      [encoder setBuffer:tgt_buf offset:0 atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(nframe));
    }
  });
  if (reduction == 0) {
    return std::make_tuple(scalar_out ? out_rows.reshape({}) : out_rows,
                           is_target);
  }
  return std::make_tuple(loss_reduce(out_rows, reduction), is_target);
}

Tensor multilabel_margin_loss_backward_kernel_mps(
    const Tensor& grad_output, const Tensor& self, const Tensor& target,
    int64_t reduction, const Tensor& is_target) {
  check_loss_reduction(reduction);
  const DType dt = self.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "multilabel_margin_loss_backward on MPS requires Float32/Float16/BFloat16");
  }
  int64_t nframe = 0;
  int64_t dim = 0;
  multilabel_shape_check_mps(nframe, dim, self, target);
  Tensor grad_in =
      emptyMPS(static_cast<std::vector<int64_t>>(self.shape()), dt,
               self.device());
  if (self.numel() == 0) {
    return grad_in;
  }
  LossNoGradGuard ng;
  Tensor inp_c = materializeForGraph(self);
  Tensor tgt_i64 = materializeForGraph(
      target.dtype() == DType::Int64 ? target : target.to(DType::Int64));
  check_target_bounds_mps(tgt_i64, -1, dim,
                          "multilabel_margin_loss_backward: target is out of range");
  Tensor is_c = materializeForGraph(
      is_target.dtype() == dt ? is_target : is_target.to(dt));
  Tensor go_c = materializeForGraph(
      grad_output.dtype() == dt ? grad_output : grad_output.to(dt));
  const bool scalar_g = (reduction != 0 || go_c.dim() == 0 || go_c.numel() == 1);
  const float scale =
      (reduction == 1)
          ? static_cast<float>(1.0 / (static_cast<double>(nframe) * dim))
          : static_cast<float>(1.0 / static_cast<double>(dim));
  id<MTLComputePipelineState> pso = get_cached_loss_pso(
      "multilabel_margin_bwd_" + scalarToMetalTypeString(dt));
  id<MTLBuffer> gi_buf = mtlBufferOf(grad_in);
  id<MTLBuffer> go_buf = mtlBufferOf(go_c);
  id<MTLBuffer> inp_buf = mtlBufferOf(inp_c);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_i64);
  id<MTLBuffer> is_buf = mtlBufferOf(is_c);
  HostMultiLabelMarginParams params{static_cast<uint32_t>(nframe),
                                    static_cast<uint32_t>(dim),
                                    scalar_g ? 1u : 0u, scale};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:gi_buf offset:0 atIndex:0];
      [encoder setBuffer:go_buf offset:0 atIndex:1];
      [encoder setBuffer:inp_buf offset:0 atIndex:2];
      [encoder setBuffer:tgt_buf offset:0 atIndex:3];
      [encoder setBuffer:is_buf offset:0 atIndex:4];
      [encoder setBytes:&params length:sizeof(params) atIndex:5];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(nframe));
    }
  });
  return grad_in;
}

// Multi-label soft margin loss forward & backwards
Tensor multilabel_soft_margin_loss_kernel_mps(const Tensor& input,
                                              const Tensor& target,
                                              int64_t reduction) {
  check_loss_reduction(reduction);
  LossNoGradGuard ng;
  Tensor x = (input.dtype() == DType::Float32) ? input : input.to(DType::Float32);
  Tensor t = (target.dtype() == DType::Float32) ? target : target.to(DType::Float32);
  Tensor one_t = scalarToTensor(Scalar(1.0), DType::Float32, x.device());
  Tensor positive = t.mul(ops::log_sigmoid(x).neg());
  Tensor negative = one_t.sub(t).mul(ops::log_sigmoid(x.neg()).neg());
  const int64_t class_dim = x.dim() - 1;
  Tensor row_loss = ops::mean(positive.add(negative), {class_dim}, false);
  if (reduction == 0) {
    return row_loss;
  }
  return (reduction == 1) ? mean_kernel(row_loss, DType::Undefined)
                          : sum_kernel(row_loss, DType::Undefined);
}

Tensor multilabel_soft_margin_loss_backward_kernel_mps(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    int64_t reduction) {
  check_loss_reduction(reduction);
  LossNoGradGuard ng;
  const int64_t C = input.dim() > 0 ? input.size(-1) : 0;
  const int64_t rows = C > 0 ? input.numel() / C : 0;
  if (C <= 0) {
    return Tensor::zeros_like(input);
  }
  Tensor g = ops::sigmoid(input.to(DType::Float32))
                 .sub(target.to(DType::Float32))
                 .div(Scalar(static_cast<double>(C)));
  Tensor grad = grad_output.to(DType::Float32);
  if (reduction == 0) {
    auto shape = static_cast<std::vector<int64_t>>(grad.shape());
    shape.push_back(1);
    g = g.mul(grad.reshape(shape));
  } else {
    g = g.mul(grad);
    if (reduction == 1 && rows > 0) {
      g = g.div(Scalar(static_cast<double>(rows)));
    }
  }
  return (g.dtype() == input.dtype()) ? g : g.to(input.dtype());
}

Tensor multilabel_soft_margin_loss_target_backward_kernel_mps(
    const Tensor& grad_output, const Tensor& input, const Tensor& target,
    int64_t reduction) {
  check_loss_reduction(reduction);
  LossNoGradGuard ng;
  const int64_t C = input.dim() > 0 ? input.size(-1) : 0;
  const int64_t rows = C > 0 ? input.numel() / C : 0;
  if (C <= 0) {
    return Tensor::zeros_like(target);
  }
  Tensor x = input.to(DType::Float32);
  Tensor g = ops::log_sigmoid(x.neg())
                 .sub(ops::log_sigmoid(x))
                 .div(Scalar(static_cast<double>(C)));
  Tensor grad = grad_output.to(DType::Float32);
  if (reduction == 0) {
    auto shape = static_cast<std::vector<int64_t>>(grad.shape());
    shape.push_back(1);
    g = g.mul(grad.reshape(shape));
  } else {
    g = g.mul(grad);
    if (reduction == 1 && rows > 0) {
      g = g.div(Scalar(static_cast<double>(rows)));
    }
  }
  return (g.dtype() == target.dtype()) ? g : g.to(target.dtype());
}

// ---------------------------------------------------------------------------
// Native GPU CTC loss & backward (unified memory length reads, no host copy)
// ---------------------------------------------------------------------------

std::vector<int64_t> read_ctc_lengths_unified(const Tensor& lengths,
                                              int64_t batch_size,
                                              const char* name) {
  if (!lengths.defined() || lengths.numel() != batch_size) {
    TP_THROW(ValueError, name, " must have one value per batch item");
  }
  Tensor c = lengths.is_contiguous() ? lengths : lengths.contiguous();
  if (c.device().is_mps()) {
    c = materializeForGraph(c);
    synchronizeHostAccess();
  }
  std::vector<int64_t> host(static_cast<size_t>(batch_size));
  if (c.dtype() == DType::Int64) {
    const int64_t* p = c.data_ptr<int64_t>();
    std::copy(p, p + batch_size, host.begin());
  } else if (c.dtype() == DType::Int32) {
    const int32_t* p = c.data_ptr<int32_t>();
    for (int64_t i = 0; i < batch_size; ++i) {
      host[static_cast<size_t>(i)] = static_cast<int64_t>(p[i]);
    }
  } else {
    TP_THROW(TypeError, name, " must have Int32 or Int64 dtype");
  }
  return host;
}

Tensor upload_i64_vec_mps(const std::vector<int64_t>& vals,
                          const Device& device) {
  Tensor out = emptyMPS({static_cast<int64_t>(vals.size())}, DType::Int64,
                        device);
  if (!vals.empty()) {
    synchronizeHostAccess();
    std::memcpy(out.data_ptr<int64_t>(), vals.data(),
                vals.size() * sizeof(int64_t));
  }
  return out;
}

struct CtcPreparedMPS {
  Tensor log_probs;
  Tensor targets_i64;
  Tensor target_offsets;
  Tensor input_lengths;
  Tensor target_lengths;
  int64_t max_target_length = 0;
  int64_t target_stride = 1;
};

CtcPreparedMPS prepare_ctc_mps(const Tensor& log_probs, const Tensor& targets,
                               const Tensor& input_lengths,
                               const Tensor& target_lengths, int64_t blank) {
  if (log_probs.dim() != 3) {
    TP_THROW(ValueError, "_ctc_loss: log_probs must be 3-dimensional");
  }
  if (log_probs.numel() == 0) {
    TP_THROW(ValueError, "_ctc_loss: log_probs tensor must not be empty");
  }
  if (targets.dim() != 1 && targets.dim() != 2) {
    TP_THROW(ValueError,
             "_ctc_loss: targets must be a 1-dimensional concatenated "
             "tensor or a 2-dimensional padded tensor");
  }
  if (targets.dim() == 2 && targets.size(0) != log_probs.size(1)) {
    TP_THROW(ValueError,
             "_ctc_loss: targets batch dimension must match log_probs");
  }
  if (targets.dtype() != DType::Int64 && targets.dtype() != DType::Int32) {
    TP_THROW(TypeError, "_ctc_loss: targets must have Int32 or Int64 dtype");
  }
  if (blank < 0 || blank >= log_probs.size(2)) {
    TP_THROW(ValueError, "_ctc_loss: blank must be in the label range");
  }
  if (!is_metal_loss_float(log_probs.dtype())) {
    TP_THROW(NotImplementedError,
             "_ctc_loss MPS supports Float32, Float16, and BFloat16 only");
  }

  const int64_t batch_size = log_probs.size(1);
  auto il_host = read_ctc_lengths_unified(input_lengths, batch_size,
                                          "input_lengths");
  auto tl_host = read_ctc_lengths_unified(target_lengths, batch_size,
                                          "target_lengths");
  int64_t max_target_length = 0;
  for (int64_t b = 0; b < batch_size; ++b) {
    if (il_host[static_cast<size_t>(b)] < 0 ||
        il_host[static_cast<size_t>(b)] > log_probs.size(0)) {
      TP_THROW(ValueError, "_ctc_loss: input_lengths out of range");
    }
    const int64_t cap =
        (targets.dim() == 1) ? targets.numel() : targets.size(1);
    if (tl_host[static_cast<size_t>(b)] < 0 ||
        tl_host[static_cast<size_t>(b)] > cap) {
      TP_THROW(ValueError, "_ctc_loss: target_lengths out of range");
    }
    max_target_length =
        std::max(max_target_length, tl_host[static_cast<size_t>(b)]);
  }

  const Device dev = log_probs.device();
  LossNoGradGuard ng;
  Tensor tgt_mps = targets.device().is_mps() ? targets : targets.to(dev);
  Tensor tgt_i64 = (tgt_mps.dtype() == DType::Int64)
                       ? tgt_mps.contiguous()
                       : tgt_mps.to(DType::Int64).contiguous();
  if (tgt_i64.numel() > 0) {
    tgt_i64 = materializeForGraph(tgt_i64);
  }
  const int64_t tgt_stride =
      (tgt_i64.dim() == 1) ? tgt_i64.stride(0) : tgt_i64.stride(1);

  std::vector<int64_t> offsets_host(static_cast<size_t>(batch_size), 0);
  if (tgt_i64.dim() == 1) {
    int64_t offset = 0;
    for (int64_t b = 0; b < batch_size; ++b) {
      offsets_host[static_cast<size_t>(b)] = offset;
      offset += tl_host[static_cast<size_t>(b)];
    }
    if (offset != tgt_i64.numel()) {
      TP_THROW(ValueError,
               "_ctc_loss: concatenated targets size must equal the "
               "sum of target_lengths");
    }
  } else {
    for (int64_t b = 0; b < batch_size; ++b) {
      offsets_host[static_cast<size_t>(b)] = b * tgt_i64.stride(0);
    }
  }

  Tensor tgt_offsets = upload_i64_vec_mps(offsets_host, dev);
  Tensor il_mps = upload_i64_vec_mps(il_host, dev);
  Tensor tl_mps = upload_i64_vec_mps(tl_host, dev);
  Tensor lp_c = materializeForGraph(log_probs);

  return CtcPreparedMPS{std::move(lp_c),  std::move(tgt_i64),
                        std::move(tgt_offsets), std::move(il_mps),
                        std::move(tl_mps), max_target_length, tgt_stride};
}

uint32_t choose_ctc_state_tptg(id<MTLComputePipelineState> pso,
                               int64_t states) {
  uint32_t max_t = static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
  max_t = std::min<uint32_t>(256u, std::max<uint32_t>(32u, (max_t / 32u) * 32u));
  uint32_t want = static_cast<uint32_t>(((states + 31) / 32) * 32);
  return std::clamp<uint32_t>(want, 32u, max_t);
}

std::tuple<Tensor, Tensor> ctc_loss_fwd_kernel_mps(
    const Tensor& log_probs, const Tensor& targets,
    const Tensor& input_lengths, const Tensor& target_lengths, int64_t blank,
    bool zero_infinity) {
  (void)zero_infinity;
  CtcPreparedMPS prep =
      prepare_ctc_mps(log_probs, targets, input_lengths, target_lengths, blank);
  const DType dt = prep.log_probs.dtype();
  const Device dev = prep.log_probs.device();
  const int64_t T = prep.log_probs.size(0);
  const int64_t B = prep.log_probs.size(1);
  const int64_t C = prep.log_probs.size(2);
  const int64_t S = 2 * prep.max_target_length + 1;

  Tensor log_alpha_f32 = emptyMPS({B, T, S}, DType::Float32, dev);
  Tensor nll_out = emptyMPS({B}, dt, dev);
  Tensor nll_acc = emptyMPS({B}, DType::Float32, dev);
  Tensor tgt_bind = (prep.targets_i64.numel() > 0)
                        ? prep.targets_i64
                        : emptyMPS({1}, DType::Int64, dev);

  id<MTLComputePipelineState> pso =
      get_cached_loss_pso("ctc_loss_alpha_" + scalarToMetalTypeString(dt));
  const uint32_t tptg = choose_ctc_state_tptg(pso, S);
  HostCtcLossParams params{
      static_cast<uint32_t>(T),
      static_cast<uint32_t>(B),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(prep.max_target_length),
      static_cast<uint32_t>(blank),
      static_cast<uint32_t>(prep.target_stride),
      0u,
      0u};
  id<MTLBuffer> alpha_buf = mtlBufferOf(log_alpha_f32);
  id<MTLBuffer> nll_buf = mtlBufferOf(nll_out);
  id<MTLBuffer> nll_acc_buf = mtlBufferOf(nll_acc);
  id<MTLBuffer> lp_buf = mtlBufferOf(prep.log_probs);
  id<MTLBuffer> il_buf = mtlBufferOf(prep.input_lengths);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_bind);
  id<MTLBuffer> off_buf = mtlBufferOf(prep.target_offsets);
  id<MTLBuffer> tl_buf = mtlBufferOf(prep.target_lengths);

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:alpha_buf offset:0 atIndex:0];
      [encoder setBuffer:nll_buf offset:0 atIndex:1];
      [encoder setBuffer:nll_acc_buf offset:0 atIndex:2];
      [encoder setBuffer:lp_buf offset:0 atIndex:3];
      [encoder setBuffer:il_buf offset:0 atIndex:4];
      [encoder setBuffer:tgt_buf offset:0 atIndex:5];
      [encoder setBuffer:off_buf offset:0 atIndex:6];
      [encoder setBuffer:tl_buf offset:0 atIndex:7];
      [encoder setBytes:&params length:sizeof(params) atIndex:8];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
  if (dt == DType::Float32) {
    return std::make_tuple(nll_out, log_alpha_f32);
  }
  LossNoGradGuard ng;
  return std::make_tuple(nll_out, log_alpha_f32.to(dt));
}

Tensor ctc_loss_bwd_kernel_mps(const Tensor& grad_output,
                               const Tensor& log_probs, const Tensor& targets,
                               const Tensor& input_lengths,
                               const Tensor& target_lengths,
                               const Tensor& neg_log_likelihood,
                               const Tensor& log_alpha, int64_t blank,
                               bool zero_infinity) {
  CtcPreparedMPS prep =
      prepare_ctc_mps(log_probs, targets, input_lengths, target_lengths, blank);
  const DType dt = prep.log_probs.dtype();
  const Device dev = prep.log_probs.device();
  const int64_t T = prep.log_probs.size(0);
  const int64_t B = prep.log_probs.size(1);
  const int64_t C = prep.log_probs.size(2);
  const int64_t S = 2 * prep.max_target_length + 1;

  if (log_alpha.dim() != 3 || log_alpha.size(0) != B ||
      log_alpha.size(1) != T || log_alpha.size(2) != S) {
    TP_THROW(ValueError, "_ctc_loss_backward: invalid log_alpha shape");
  }
  if (grad_output.numel() != 1 && grad_output.numel() != B) {
    TP_THROW(RuntimeError,
             "_ctc_loss_backward: grad_output must hold one entry per sequence");
  }
  if (neg_log_likelihood.numel() != B) {
    TP_THROW(ValueError,
             "_ctc_loss_backward: nll must match the batch size");
  }

  LossNoGradGuard ng;
  Tensor grad_c = materializeForGraph(
      grad_output.dtype() == dt ? grad_output : grad_output.to(dt));
  Tensor nll_orig_c = materializeForGraph(
      neg_log_likelihood.dtype() == dt ? neg_log_likelihood
                                       : neg_log_likelihood.to(dt));
  Tensor tgt_bind = (prep.targets_i64.numel() > 0)
                        ? prep.targets_i64
                        : emptyMPS({1}, DType::Int64, dev);
  const uint32_t grad_stride = (grad_c.numel() == 1) ? 0u : 1u;

  HostCtcLossParams params{
      static_cast<uint32_t>(T),
      static_cast<uint32_t>(B),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(prep.max_target_length),
      static_cast<uint32_t>(blank),
      static_cast<uint32_t>(prep.target_stride),
      grad_stride,
      zero_infinity ? 1u : 0u};

  const std::string dt_str = scalarToMetalTypeString(dt);
  id<MTLComputePipelineState> pso_alpha =
      get_cached_loss_pso("ctc_loss_alpha_" + dt_str);
  id<MTLComputePipelineState> pso_beta =
      get_cached_loss_pso("ctc_loss_beta_" + dt_str);
  id<MTLComputePipelineState> pso_collect =
      get_cached_loss_pso("ctc_loss_collect_" + dt_str);

  Tensor alpha_acc;
  Tensor nll_acc;
  Tensor nll_dummy = emptyMPS({B}, dt, dev);
  const bool need_recompute = (dt != DType::Float32);
  if (need_recompute) {
    alpha_acc = emptyMPS({B, T, S}, DType::Float32, dev);
    nll_acc = emptyMPS({B}, DType::Float32, dev);
  } else {
    alpha_acc = materializeForGraph(log_alpha);
    nll_acc = nll_orig_c;
  }
  Tensor log_beta = emptyMPS({B, T, S}, DType::Float32, dev);
  Tensor grad_out_buf = emptyMPS({T, B, C}, dt, dev);
  Tensor grad_ws = emptyMPS({T, B, C}, DType::Float32, dev);

  const uint32_t tptg_alpha = choose_ctc_state_tptg(pso_alpha, S);
  const uint32_t tptg_beta = choose_ctc_state_tptg(pso_beta, S);
  const uint32_t max_collect_t =
      static_cast<uint32_t>([pso_collect maxTotalThreadsPerThreadgroup]);
  const uint32_t tg_x = static_cast<uint32_t>(std::min<int64_t>(T, 32));
  const uint32_t tg_y = static_cast<uint32_t>(
      std::min<int64_t>(B, std::max<uint32_t>(1u, max_collect_t / tg_x)));

  id<MTLBuffer> alpha_buf = mtlBufferOf(alpha_acc);
  id<MTLBuffer> nll_acc_buf = mtlBufferOf(nll_acc);
  id<MTLBuffer> nll_orig_buf = mtlBufferOf(nll_orig_c);
  id<MTLBuffer> nll_dummy_buf = mtlBufferOf(nll_dummy);
  id<MTLBuffer> beta_buf = mtlBufferOf(log_beta);
  id<MTLBuffer> lp_buf = mtlBufferOf(prep.log_probs);
  id<MTLBuffer> il_buf = mtlBufferOf(prep.input_lengths);
  id<MTLBuffer> tgt_buf = mtlBufferOf(tgt_bind);
  id<MTLBuffer> off_buf = mtlBufferOf(prep.target_offsets);
  id<MTLBuffer> tl_buf = mtlBufferOf(prep.target_lengths);
  id<MTLBuffer> go_buf = mtlBufferOf(grad_out_buf);
  id<MTLBuffer> ws_buf = mtlBufferOf(grad_ws);
  id<MTLBuffer> gi_buf = mtlBufferOf(grad_c);

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      if (need_recompute) {
        [encoder setComputePipelineState:pso_alpha];
        [encoder setBuffer:alpha_buf offset:0 atIndex:0];
        [encoder setBuffer:nll_dummy_buf offset:0 atIndex:1];
        [encoder setBuffer:nll_acc_buf offset:0 atIndex:2];
        [encoder setBuffer:lp_buf offset:0 atIndex:3];
        [encoder setBuffer:il_buf offset:0 atIndex:4];
        [encoder setBuffer:tgt_buf offset:0 atIndex:5];
        [encoder setBuffer:off_buf offset:0 atIndex:6];
        [encoder setBuffer:tl_buf offset:0 atIndex:7];
        [encoder setBytes:&params length:sizeof(params) atIndex:8];
        [encoder
            dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tptg_alpha, 1, 1)];
      }

      [encoder setComputePipelineState:pso_beta];
      [encoder setBuffer:beta_buf offset:0 atIndex:0];
      [encoder setBuffer:lp_buf offset:0 atIndex:1];
      [encoder setBuffer:il_buf offset:0 atIndex:2];
      [encoder setBuffer:tgt_buf offset:0 atIndex:3];
      [encoder setBuffer:off_buf offset:0 atIndex:4];
      [encoder setBuffer:tl_buf offset:0 atIndex:5];
      [encoder setBytes:&params length:sizeof(params) atIndex:6];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(tptg_beta, 1, 1)];

      [encoder setComputePipelineState:pso_collect];
      [encoder setBuffer:go_buf offset:0 atIndex:0];
      [encoder setBuffer:ws_buf offset:0 atIndex:1];
      [encoder setBuffer:gi_buf offset:0 atIndex:2];
      [encoder setBuffer:alpha_buf offset:0 atIndex:3];
      [encoder setBuffer:beta_buf offset:0 atIndex:4];
      [encoder setBuffer:lp_buf offset:0 atIndex:5];
      [encoder setBuffer:il_buf offset:0 atIndex:6];
      [encoder setBuffer:tgt_buf offset:0 atIndex:7];
      [encoder setBuffer:off_buf offset:0 atIndex:8];
      [encoder setBuffer:tl_buf offset:0 atIndex:9];
      [encoder setBuffer:nll_acc_buf offset:0 atIndex:10];
      [encoder setBuffer:nll_orig_buf offset:0 atIndex:11];
      [encoder setBytes:&params length:sizeof(params) atIndex:12];
      [encoder dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(T),
                                           static_cast<NSUInteger>(B), 1)
          threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
    }
  });
  return grad_out_buf;
}

Tensor ctc_loss_intlist_kernel_mps(const Tensor& log_probs,
                                   const Tensor& targets,
                                   const std::vector<int64_t>& input_lengths,
                                   const std::vector<int64_t>& target_lengths,
                                   int64_t blank, int64_t reduction,
                                   bool zero_infinity) {
  const Device dev = log_probs.device();
  Tensor il = upload_i64_vec_mps(input_lengths, dev);
  Tensor tl = upload_i64_vec_mps(target_lengths, dev);
  return composite::ctc_loss_compose(log_probs, targets, il, tl, blank,
                                     reduction, zero_infinity);
}

Tensor ctc_loss_tensor_kernel_mps(const Tensor& log_probs,
                                  const Tensor& targets,
                                  const Tensor& input_lengths,
                                  const Tensor& target_lengths, int64_t blank,
                                  int64_t reduction, bool zero_infinity) {
  const Device dev = log_probs.device();
  Tensor il = input_lengths.device().is_mps()
                  ? input_lengths
                  : upload_i64_vec_mps(
                        read_ctc_lengths_unified(
                            input_lengths, input_lengths.numel(),
                            "input_lengths"),
                        dev);
  Tensor tl = target_lengths.device().is_mps()
                  ? target_lengths
                  : upload_i64_vec_mps(
                        read_ctc_lengths_unified(
                            target_lengths, target_lengths.numel(),
                            "target_lengths"),
                        dev);
  return composite::ctc_loss_compose(log_probs, targets, il, tl, blank,
                                     reduction, zero_infinity);
}

}  // namespace

P10_API Tensor mps_fused_ce_fwd_infer(
    const Tensor& logits, const Tensor& target, int64_t ignore_index,
    int64_t reduction) {
  if (reduction != 0 && reduction != 1 && reduction != 2) {
    TP_THROW(ValueError, "Invalid reduction mode");
  }
  Tensor out_loss, maxes, sums, inv_valid;
  launch_fused_ce_fwd_encoded(logits, target, ignore_index, reduction,
                              FusedCEStatsMode::None, out_loss, maxes, sums,
                              inv_valid);
  return out_loss;
}

P10_API std::tuple<Tensor, Tensor, Tensor, Tensor> mps_fused_ce_fwd_train(
    const Tensor& logits, const Tensor& target, int64_t ignore_index,
    int64_t reduction) {
  if (reduction != 0 && reduction != 1 && reduction != 2) {
    TP_THROW(ValueError, "Invalid reduction mode");
  }
  Tensor out_loss, maxes, sums, inv_valid;
  launch_fused_ce_fwd_encoded(logits, target, ignore_index, reduction,
                              FusedCEStatsMode::MaxSum, out_loss, maxes, sums,
                              inv_valid);
  return std::make_tuple(out_loss, maxes, sums, inv_valid);
}

P10_API std::tuple<Tensor, Tensor, Tensor> mps_fused_ce_fwd_train_lse(
    const Tensor& logits, const Tensor& target, int64_t ignore_index,
    int64_t reduction) {
  if (reduction != 0 && reduction != 1 && reduction != 2) {
    TP_THROW(ValueError, "Invalid reduction mode");
  }
  Tensor out_loss, neg_lse_l2e, sums_unused, inv_valid;
  launch_fused_ce_fwd_encoded(logits, target, ignore_index, reduction,
                              FusedCEStatsMode::LseOnly, out_loss, neg_lse_l2e,
                              sums_unused, inv_valid);
  return std::make_tuple(out_loss, neg_lse_l2e, inv_valid);
}

P10_API Tensor mps_fused_ce_bwd_out_ex(
    const Tensor& logits, const Tensor& target, const Tensor& maxes,
    const Tensor& sums, const Tensor& grad_out, const Tensor& inv_valid,
    int64_t ignore_index, bool scalar_grad, bool implicit_unit_grad,
    bool lse_mode) {
  const bool use_unit = implicit_unit_grad && scalar_grad;
  if (!logits.device().is_mps() || !target.device().is_mps() ||
      !maxes.device().is_mps() || (!lse_mode && !sums.device().is_mps()) ||
      (!use_unit && !grad_out.device().is_mps()) || !inv_valid.device().is_mps()) {
    TP_THROW(RuntimeError,
             "_mps_fused_ce_bwd_out: all inputs must be on MPS");
  }
  if (logits.dim() != 2 || target.dim() != 1 ||
      logits.size(0) != target.size(0)) {
    TP_THROW(RuntimeError,
             "_mps_fused_ce_bwd_out: expected 2-D logits [R,V] and 1-D target [R]");
  }
  const DType dt = logits.dtype();
  if (!is_metal_loss_float(dt)) {
    TP_THROW(NotImplementedError,
             "_mps_fused_ce_bwd_out MPS supports Float32, Float16, and BFloat16 only");
  }
  const int64_t R = logits.size(0);
  const int64_t V = logits.size(1);
  const std::vector<int64_t> out_shape{R, V};
  Tensor dlogits(out_shape, dt, logits.device());
  if (R == 0 || V == 0) {
    return dlogits;
  }

  Tensor logits_tmp, target_tmp, maxes_tmp, sums_tmp, inv_tmp, grad_tmp;
  const Tensor* logits_p = &logits;
  if (!logits.is_contiguous() || logits.storage_offset() != 0) {
    logits_tmp = materializeForGraph(logits);
    logits_p = &logits_tmp;
  }
  const Tensor* target_p = &target;
  if (target.dtype() != DType::Int64 || !target.is_contiguous() ||
      target.storage_offset() != 0) {
    target_tmp = materializeForGraph(target.dtype() == DType::Int64
                                         ? target
                                         : target.to(DType::Int64));
    target_p = &target_tmp;
  }
  const Tensor* maxes_p = &maxes;
  if (maxes.dtype() != DType::Float32 || !maxes.is_contiguous() ||
      maxes.storage_offset() != 0) {
    maxes_tmp = materializeForGraph(maxes.dtype() == DType::Float32
                                        ? maxes
                                        : maxes.to(DType::Float32));
    maxes_p = &maxes_tmp;
  }
  const Tensor* sums_p = nullptr;
  if (!lse_mode) {
    sums_p = &sums;
    if (sums.dtype() != DType::Float32 || !sums.is_contiguous() ||
        sums.storage_offset() != 0) {
      sums_tmp = materializeForGraph(sums.dtype() == DType::Float32
                                         ? sums
                                         : sums.to(DType::Float32));
      sums_p = &sums_tmp;
    }
  }
  const Tensor* inv_p = &inv_valid;
  if (inv_valid.dtype() != DType::Float32 || !inv_valid.is_contiguous() ||
      inv_valid.storage_offset() != 0) {
    inv_tmp = materializeForGraph(inv_valid.dtype() == DType::Float32
                                      ? inv_valid
                                      : inv_valid.to(DType::Float32));
    inv_p = &inv_tmp;
  }
  const Tensor* grad_p = nullptr;
  if (!use_unit) {
    grad_p = &grad_out;
    if (grad_out.dtype() != DType::Float32 || !grad_out.is_contiguous() ||
        grad_out.storage_offset() != 0) {
      grad_tmp = materializeForGraph(grad_out.dtype() == DType::Float32
                                         ? grad_out
                                         : grad_out.to(DType::Float32));
      grad_p = &grad_tmp;
    }
  }

  const FusedCEPsoSet& psos = get_fused_ce_psos(dt);
  const bool vec8_ok =
      (V % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(logits_p->data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(dlogits.data_ptr()) % 16 == 0) &&
      (psos.bwd_out_vec8 != nil);
  id<MTLComputePipelineState> pso =
      vec8_ok ? psos.bwd_out_vec8 : psos.bwd_out_scalar;
  if (!pso) {
    TP_THROW(RuntimeError, "_mps_fused_ce_bwd_out: shader pipeline unavailable");
  }

  void* dst_buf = getMTLBufferFromPointer(dlogits.data_ptr());
  void* src_buf = getMTLBufferFromPointer(logits_p->data_ptr());
  void* tgt_buf = getMTLBufferFromPointer(target_p->data_ptr());
  void* max_buf = getMTLBufferFromPointer(maxes_p->data_ptr());
  void* sum_buf = lse_mode ? max_buf : getMTLBufferFromPointer(sums_p->data_ptr());
  void* inv_buf = getMTLBufferFromPointer(inv_p->data_ptr());
  void* go_buf = use_unit ? inv_buf : getMTLBufferFromPointer(grad_p->data_ptr());
  if (!dst_buf || !src_buf || !tgt_buf || !max_buf || !sum_buf || !go_buf ||
      !inv_buf) {
    TP_THROW(RuntimeError,
             "_mps_fused_ce_bwd_out: MPS tensor storage is not managed by MPS allocator");
  }

  uint32_t tptg = 512u;
  if (vec8_ok) {
    const uint64_t num_vec8 = static_cast<uint64_t>(V >> 3);
    if (num_vec8 <= 256ull) {
      tptg = static_cast<uint32_t>(
          std::max<uint64_t>(32ull, ((num_vec8 + 31ull) / 32ull) * 32ull));
    } else {
      tptg = 512u;
    }
    tptg = std::min<uint32_t>(tptg, psos.max_tptg_bwd_out_vec8);
  } else {
    const uint64_t rounded =
        32ull * ((static_cast<uint64_t>(V) + 127ull) / 128ull);
    tptg = static_cast<uint32_t>(std::clamp<uint64_t>(
        rounded, 32ull, std::min<uint32_t>(512u, psos.max_tptg_bwd_out_scalar)));
  }

  const uint32_t grad_flags =
      (use_unit ? 3u : (scalar_grad ? 1u : 0u)) | (lse_mode ? 4u : 0u);
  FusedCEParams params{static_cast<uint32_t>(R), static_cast<uint32_t>(V),
                       ignore_index, grad_flags, 1u};
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = mpsStream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:(__bridge id<MTLBuffer>)dst_buf offset:0 atIndex:0];
      [encoder setBuffer:(__bridge id<MTLBuffer>)src_buf offset:0 atIndex:1];
      [encoder setBuffer:(__bridge id<MTLBuffer>)tgt_buf offset:0 atIndex:2];
      [encoder setBuffer:(__bridge id<MTLBuffer>)max_buf offset:0 atIndex:3];
      [encoder setBuffer:(__bridge id<MTLBuffer>)sum_buf offset:0 atIndex:4];
      [encoder setBuffer:(__bridge id<MTLBuffer>)go_buf offset:0 atIndex:5];
      [encoder setBuffer:(__bridge id<MTLBuffer>)inv_buf offset:0 atIndex:6];
      [encoder setBytes:&params length:sizeof(params) atIndex:7];
      [encoder
          dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(R), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
    }
  });
  return dlogits;
}

P10_API Tensor mps_fused_ce_bwd_out(
    const Tensor& logits, const Tensor& target, const Tensor& maxes,
    const Tensor& sums, const Tensor& grad_out, const Tensor& inv_valid,
    int64_t ignore_index, bool scalar_grad) {
  return mps_fused_ce_bwd_out_ex(logits, target, maxes, sums, grad_out,
                                 inv_valid, ignore_index, scalar_grad,
                                 /*implicit_unit_grad=*/false,
                                 /*lse_mode=*/false);
}

TENSORPLAY_LIBRARY_IMPL(MPS, LossKernels) {
  m.impl("mse_loss", mse_loss_kernel);
  m.impl("mse_loss_backward", mse_loss_backward_kernel);
  m.impl("l1_loss", l1_loss_kernel);
  m.impl("l1_loss_backward", l1_loss_backward_kernel_mps);
  m.impl("smooth_l1_loss", smooth_l1_loss_kernel);
  m.impl("smooth_l1_loss_backward", smooth_l1_loss_backward_kernel);
  m.impl("huber_loss", huber_loss_kernel);
  m.impl("huber_loss_backward", huber_loss_backward_kernel);
  m.impl("kl_div", kl_div_kernel_mps);
  m.impl("kl_div_backward", kl_div_backward_kernel_mps);
  m.impl("pairwise_distance", pairwise_distance_kernel_mps);
  m.impl("triplet_margin_loss", triplet_margin_loss_kernel_mps);
  m.impl("multi_margin_loss", multi_margin_loss_kernel_mps);
  m.impl("multi_margin_loss_backward", multi_margin_loss_backward_kernel_mps);
  m.impl("multilabel_margin_loss_forward",
         multilabel_margin_loss_forward_kernel_mps);
  m.impl("multilabel_margin_loss_backward",
         multilabel_margin_loss_backward_kernel_mps);
  m.impl("multilabel_soft_margin_loss",
         multilabel_soft_margin_loss_kernel_mps);
  m.impl("multilabel_soft_margin_loss_backward",
         multilabel_soft_margin_loss_backward_kernel_mps);
  m.impl("multilabel_soft_margin_loss_target_backward",
         multilabel_soft_margin_loss_target_backward_kernel_mps);
  m.impl("_ctc_loss", ctc_loss_fwd_kernel_mps);
  m.impl("_ctc_loss_backward", ctc_loss_bwd_kernel_mps);
  m.impl("ctc_loss.IntList", ctc_loss_intlist_kernel_mps);
  m.impl("ctc_loss.Tensor", ctc_loss_tensor_kernel_mps);
  m.impl("binary_cross_entropy", binary_cross_entropy_kernel);
  m.impl("binary_cross_entropy_backward", binary_cross_entropy_backward_kernel);
  m.impl("binary_cross_entropy_with_logits",
         binary_cross_entropy_with_logits_kernel);
  m.impl("binary_cross_entropy_with_logits_backward",
         binary_cross_entropy_with_logits_backward_kernel);
  m.impl("binary_cross_entropy_with_logits_target_backward",
         binary_cross_entropy_with_logits_target_backward_kernel);
  m.impl("nll_loss_forward", nll_loss_kernel);
  m.impl("nll_loss_backward", nll_loss_backward_kernel);
  m.impl("nll_loss2d_forward", nll_loss2d_kernel);
  m.impl("nll_loss2d_backward", nll_loss2d_backward_kernel);
  m.impl("_fused_ce_fwd", fused_ce_fwd_kernel);
  m.impl("_fused_ce_bwd_inplace", fused_ce_bwd_inplace_kernel);
}

}  // namespace mps
}  // namespace tensorplay
