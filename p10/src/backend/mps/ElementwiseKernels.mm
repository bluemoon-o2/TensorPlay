#include "Tensor.h"
#include "TensorImpl.h"
#include "Dispatcher.h"
#include "GradMode.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "TypeProperties.h"
#include "OperationUtils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/kernels/common.h"

#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <unordered_map>

namespace tensorplay {
namespace mps {

// Defined in FactoryKernels.mm.
Tensor& fill_kernel(Tensor& self, const Scalar& value);

namespace {

Tensor scalarToTensor(const Scalar& s, DType dtype, const Device& device) {
  Tensor t = Tensor({1}, dtype, device);
  fill_kernel(t, s);
  return t;
}

MPSUnaryOpBlock absBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g absoluteWithTensor:x name:nil];
};

MPSUnaryOpBlock negBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g negativeWithTensor:x name:nil];
};

MPSUnaryOpBlock squareBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g squareWithTensor:x name:nil];
};

MPSUnaryOpBlock signBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g signWithTensor:x name:nil];
};

MPSUnaryOpBlock expBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g exponentWithTensor:x name:nil];
};

MPSUnaryOpBlock logBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g logarithmWithTensor:x name:nil];
};

MPSUnaryOpBlock sqrtBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g squareRootWithTensor:x name:nil];
};

MPSUnaryOpBlock rsqrtBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g reciprocalSquareRootWithTensor:x name:nil];
};

MPSUnaryOpBlock reciprocalBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g reciprocalWithTensor:x name:nil];
};

MPSUnaryOpBlock sinBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g sinWithTensor:x name:nil];
};

MPSUnaryOpBlock cosBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g cosWithTensor:x name:nil];
};

MPSUnaryOpBlock tanBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g tanWithTensor:x name:nil];
};

MPSUnaryOpBlock asinBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g asinWithTensor:x name:nil];
};

MPSUnaryOpBlock acosBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g acosWithTensor:x name:nil];
};

MPSUnaryOpBlock atanBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g atanWithTensor:x name:nil];
};

MPSUnaryOpBlock sinhBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g sinhWithTensor:x name:nil];
};

MPSUnaryOpBlock coshBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g coshWithTensor:x name:nil];
};

MPSUnaryOpBlock tanhBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g tanhWithTensor:x name:nil];
};

MPSUnaryOpBlock asinhBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g asinhWithTensor:x name:nil];
};

MPSUnaryOpBlock acoshBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g acoshWithTensor:x name:nil];
};

MPSUnaryOpBlock atanhBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g atanhWithTensor:x name:nil];
};

MPSUnaryOpBlock erfBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g erfWithTensor:x name:nil];
};

MPSUnaryOpBlock erfcBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  // erfc(x) = 1 - erf(x)
  MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
  return [g subtractionWithPrimaryTensor:one
                          secondaryTensor:[g erfWithTensor:x name:nil]
                                     name:nil];
};

MPSUnaryOpBlock floorBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g floorWithTensor:x name:nil];
};

MPSUnaryOpBlock ceilBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g ceilWithTensor:x name:nil];
};

MPSUnaryOpBlock roundBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g roundWithTensor:x name:nil];
};

MPSUnaryOpBlock truncBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g truncateWithTensor:x name:nil];
};

MPSUnaryOpBlock sigmoidBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  // sigmoid(x) = 1 / (1 + exp(-x))
  MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
  MPSGraphTensor* negX = [g negativeWithTensor:x name:nil];
  MPSGraphTensor* expNeg = [g exponentWithTensor:negX name:nil];
  MPSGraphTensor* denom = [g additionWithPrimaryTensor:one
                                      secondaryTensor:expNeg
                                                 name:nil];
  return [g divisionWithPrimaryTensor:one secondaryTensor:denom name:nil];
};

MPSUnaryOpBlock reluBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g reLUWithTensor:x name:nil];
};

MPSUnaryOpBlock siluBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g multiplicationWithPrimaryTensor:x
                              secondaryTensor:sigmoidBlock(g, x)
                                         name:nil];
};

MPSUnaryOpBlock hardswishBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  // hardswish(x) = x * clamp(x/6 + 0.5, 0, 1)
  MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:x.dataType];
  MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
  MPSGraphTensor* sixth = [g constantWithScalar:1.0 / 6.0 dataType:x.dataType];
  MPSGraphTensor* half = [g constantWithScalar:0.5 dataType:x.dataType];
  MPSGraphTensor* scaled = [g multiplicationWithPrimaryTensor:x
                                              secondaryTensor:sixth
                                                         name:nil];
  MPSGraphTensor* shifted =
      [g additionWithPrimaryTensor:scaled secondaryTensor:half name:nil];
  MPSGraphTensor* hs = [g clampWithTensor:shifted
                           minValueTensor:zero
                           maxValueTensor:one
                                     name:nil];
  return [g multiplicationWithPrimaryTensor:x secondaryTensor:hs name:nil];
};

MPSUnaryOpBlock mishBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  // mish(x) = x * tanh(softplus(x)) = x * tanh(log(1+exp(x)))
  MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
  MPSGraphTensor* exp = [g exponentWithTensor:x name:nil];
  MPSGraphTensor* exp1 = [g additionWithPrimaryTensor:exp
                                     secondaryTensor:one
                                                name:nil];
  MPSGraphTensor* softplus = [g logarithmWithTensor:exp1 name:nil];
  MPSGraphTensor* tanh = [g tanhWithTensor:softplus name:nil];
  return [g multiplicationWithPrimaryTensor:x secondaryTensor:tanh name:nil];
};

MPSUnaryOpBlock tanhshrinkBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g subtractionWithPrimaryTensor:x
                           secondaryTensor:[g tanhWithTensor:x name:nil]
                                      name:nil];
};

MPSUnaryOpBlock expm1Block = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
  return [g subtractionWithPrimaryTensor:[g exponentWithTensor:x name:nil]
                         secondaryTensor:one
                                    name:nil];
};

// log(x) / log(base)
MPSGraphTensor* logWithBaseBlock(MPSGraph* g, MPSGraphTensor* x, double base) {
  MPSGraphTensor* logx = [g logarithmWithTensor:x name:nil];
  MPSGraphTensor* logbase =
      [g constantWithScalar:std::log(base) dataType:x.dataType];
  return [g divisionWithPrimaryTensor:logx secondaryTensor:logbase name:nil];
}

MPSUnaryOpBlock log1pBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
  MPSGraphTensor* added =
      [g additionWithPrimaryTensor:x secondaryTensor:one name:nil];
  return [g logarithmWithTensor:added name:nil];
};

MPSUnaryOpBlock fracBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  MPSGraphTensor* trunc = [g truncateWithTensor:x name:nil];
  return [g subtractionWithPrimaryTensor:x secondaryTensor:trunc name:nil];
};

MPSUnaryOpBlock bitwiseNotBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  // ~x == -1 - x for two's-complement integer types.
  MPSGraphTensor* minusOne = [g constantWithScalar:-1.0 dataType:x.dataType];
  return [g subtractionWithPrimaryTensor:minusOne secondaryTensor:x name:nil];
};

MPSUnaryOpBlock isfiniteBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
  return [g isFiniteWithTensor:x name:nil];
};

// --- comparison blocks ---

MPSBinaryOpBlock eqBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                           MPSGraphTensor* b) {
  return [g equalWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock neBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                           MPSGraphTensor* b) {
  return [g notEqualWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock ltBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                           MPSGraphTensor* b) {
  return [g lessThanWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock leBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                           MPSGraphTensor* b) {
  return [g lessThanOrEqualToWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock gtBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                           MPSGraphTensor* b) {
  return [g greaterThanWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock geBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                           MPSGraphTensor* b) {
  return [g greaterThanOrEqualToWithPrimaryTensor:a secondaryTensor:b name:nil];
};

// Matches ActParam4 in UnaryElementwise.metal.
struct HostActParam4 {
  uint32_t numel;
  uint32_t flag;
  float p0;
  float p1;
  float p2;
  float pad0;
};

bool is_metal_elem_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

id<MTLComputePipelineState> get_cached_elem_pso(const std::string& name) {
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

std::optional<Tensor> dispatch_act_fwd_param(const std::string& op,
                                             const Tensor& self,
                                             uint32_t flag,
                                             float p0,
                                             float p1,
                                             float p2) {
  if (!self.device().is_mps() || !is_metal_elem_float(self.dtype())) {
    return std::nullopt;
  }
  const int64_t numel = self.numel();
  if (numel == 0) {
    return emptyMPS(static_cast<std::vector<int64_t>>(self.shape()),
                    self.dtype(), self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  id<MTLComputePipelineState> pso =
      get_cached_elem_pso(op + "_" + scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    return std::nullopt;
  }
  Tensor src_c = materializeForGraph(self);
  Tensor out = emptyMPS(static_cast<std::vector<int64_t>>(self.shape()),
                        self.dtype(), self.device());
  id<MTLBuffer> src_buf = mtlBufferOf(src_c);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  HostActParam4 params{static_cast<uint32_t>(numel), flag, p0, p1, p2, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:src_buf offset:0 atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

std::optional<Tensor> dispatch_act_bwd_param(const std::string& op,
                                             const Tensor& grad_output,
                                             const Tensor& self,
                                             uint32_t flag,
                                             float p0,
                                             float p1,
                                             float p2) {
  if (!grad_output.device().is_mps() || !self.device().is_mps() ||
      !is_metal_elem_float(self.dtype())) {
    return std::nullopt;
  }
  Tensor dy = (grad_output.dtype() == self.dtype())
                  ? grad_output
                  : grad_output.to(self.dtype());
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(dy.shape()),
      static_cast<std::vector<int64_t>>(self.shape()));
  Tensor dy_c = (static_cast<std::vector<int64_t>>(dy.shape()) == out_shape)
                    ? materializeForGraph(dy)
                    : materializeForGraph(dy.expand(out_shape));
  Tensor x_c = (static_cast<std::vector<int64_t>>(self.shape()) == out_shape)
                   ? materializeForGraph(self)
                   : materializeForGraph(self.expand(out_shape));
  const int64_t numel = x_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, self.dtype(), self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  id<MTLComputePipelineState> pso =
      get_cached_elem_pso(op + "_" + scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    return std::nullopt;
  }
  Tensor out = emptyMPS(out_shape, self.dtype(), self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> dy_buf = mtlBufferOf(dy_c);
  id<MTLBuffer> x_buf = mtlBufferOf(x_c);
  HostActParam4 params{static_cast<uint32_t>(numel), flag, p0, p1, p2, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:dy_buf offset:0 atIndex:1];
      [encoder setBuffer:x_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

// The bundled shader when the operand suits it, the graph when it does not. A
// call for an operation the metallib has no function for, or for an operand the
// shader cannot address, is answered by the graph without a second check here:
// `unaryShader` reports that it took nothing.
// For non-contiguous or offset views of floating tensors (e.g. RoPE's
// `rotate_half` slicing `-x2`), materialize first and stay on the coalesced
// Metal compute encoder instead of falling back to MPSGraph + COMMIT_ADAPTIVE.
Tensor unaryShaderOrOp(const std::string& op, const Tensor& self,
                       MPSUnaryOpBlock block) {
  if (auto result = unaryShader(op, self)) {
    return *result;
  }
  if (self.device().is_mps() && is_metal_elem_float(self.dtype()) &&
      self.numel() > 0 && self.numel() <= std::numeric_limits<uint32_t>::max() &&
      (!self.is_contiguous() || self.storage_offset() != 0)) {
    Tensor contiguous = materializeForGraph(self);
    if (auto result = unaryShader(op, contiguous)) {
      return *result;
    }
  }
  return unaryOp(op, self, block);
}

bool is_metal_bitwise_dtype(DType dt) {
  return dt == DType::Bool || dt == DType::UInt8 || dt == DType::Int8 ||
         dt == DType::Int16 || dt == DType::Int32 || dt == DType::Int64;
}

Tensor dispatch_bitwise_not_metal(const Tensor& self) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "bitwise_not: tensor must be on MPS device");
  }
  if (!is_metal_bitwise_dtype(self.dtype())) {
    TP_THROW(RuntimeError, "bitwise_not on MPS requires bool or integral dtype, got ",
             toString(self.dtype()));
  }
  const int64_t numel = self.numel();
  if (numel == 0) {
    return emptyMPS(static_cast<std::vector<int64_t>>(self.shape()),
                    self.dtype(), self.device());
  }
  if (numel <= std::numeric_limits<uint32_t>::max()) {
    id<MTLComputePipelineState> pso = get_cached_elem_pso(
        "dense_bitwise_not_" + scalarToMetalTypeString(self.dtype()));
    if (pso) {
      Tensor src_c = materializeForGraph(self);
      Tensor out = emptyMPS(static_cast<std::vector<int64_t>>(self.shape()),
                            self.dtype(), self.device());
      id<MTLBuffer> out_buf = mtlBufferOf(out);
      id<MTLBuffer> src_buf = mtlBufferOf(src_c);
      const uint32_t n = static_cast<uint32_t>(numel);
      const uint32_t ilp = p10::metal::ILP_PER_THREAD;
      const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          auto encoder = stream->commandEncoder();
          [encoder setComputePipelineState:pso];
          [encoder setBuffer:out_buf offset:0 atIndex:0];
          [encoder setBuffer:src_buf offset:0 atIndex:1];
          [encoder setBytes:&n length:sizeof(n) atIndex:2];
          mtl_dispatch1DJob(encoder, pso, threads);
        }
      });
      return out;
    }
  }
  if (self.dtype() == DType::Bool) {
    return unaryOp("logical_not", self,
                   ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
      return [g notWithTensor:x name:nil];
    }, DType::Bool);
  }
  return unaryOp("bitwise_not", self, bitwiseNotBlock);
}

struct ElemNoGradGuard {
  bool prev = GradMode::is_enabled();
  ElemNoGradGuard() { GradMode::set_enabled(false); }
  ~ElemNoGradGuard() { GradMode::set_enabled(prev); }
};

Tensor& write_elem_out(Tensor& out, const Tensor& result) {
  ElemNoGradGuard ng;
  if (static_cast<std::vector<int64_t>>(out.shape()) ==
      static_cast<std::vector<int64_t>>(result.shape())) {
    out.copy_(result);
  } else {
    Tensor casted = (out.dtype() == result.dtype()) ? result : result.to(out.dtype());
    out.unsafeGetTensorImpl()->copy_metadata_from(*casted.unsafeGetTensorImpl());
  }
  return out;
}

DType mps_clamp_scalar_dtype(DType dt) {
  return (dt == DType::Float64) ? DType::Float32 : dt;
}

struct HostPredParams {
  uint32_t numel;
  uint32_t op_id;
};

struct HostIsCloseParams {
  uint32_t numel;
  float rtol;
  float atol;
  uint32_t equal_nan;
};

struct HostElemBinaryExtParams {
  uint32_t numel;
  uint32_t op_id;
  float p0;
  float p1;
};

bool is_metal_signed_int(DType dt) {
  return dt == DType::Int8 || dt == DType::Int16 || dt == DType::Int32 ||
         dt == DType::Int64;
}

bool is_metal_any_int(DType dt) {
  return dt == DType::UInt8 || is_metal_signed_int(dt);
}

Tensor dispatch_unary_pred(uint32_t op_id, const Tensor& self) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "MPS predicate op expects an MPS tensor");
  }
  const auto shape = static_cast<std::vector<int64_t>>(self.shape());
  const int64_t numel = self.numel();
  if (numel == 0) {
    return emptyMPS(shape, DType::Bool, self.device());
  }
  if (is_metal_elem_float(self.dtype())) {
    if (numel > std::numeric_limits<uint32_t>::max()) {
      TP_THROW(RuntimeError, "predicate tensor exceeds 32-bit element limit on MPS");
    }
    id<MTLComputePipelineState> pso = get_cached_elem_pso(
        "unary_pred_dense_" + scalarToMetalTypeString(self.dtype()));
    if (!pso) {
      TP_THROW(NotImplementedError, "unary_pred_dense kernel missing for ",
               toString(self.dtype()));
    }
    Tensor src_c = materializeForGraph(self);
    Tensor out = emptyMPS(shape, DType::Bool, self.device());
    id<MTLBuffer> out_buf = mtlBufferOf(out);
    id<MTLBuffer> src_buf = mtlBufferOf(src_c);
    HostPredParams params{static_cast<uint32_t>(numel), op_id};
    const uint32_t ilp = p10::metal::ILP_PER_THREAD;
    const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:out_buf offset:0 atIndex:0];
        [encoder setBuffer:src_buf offset:0 atIndex:1];
        [encoder setBytes:&params length:sizeof(params) atIndex:2];
        mtl_dispatch1DJob(encoder, pso, threads);
      }
    });
    return out;
  }
  // signbit (op_id == 4) on signed integer tensors.
  if (op_id == 4u && is_metal_signed_int(self.dtype())) {
    if (numel > std::numeric_limits<uint32_t>::max()) {
      TP_THROW(RuntimeError, "signbit tensor exceeds 32-bit element limit on MPS");
    }
    id<MTLComputePipelineState> pso = get_cached_elem_pso(
        "int_signbit_dense_" + scalarToMetalTypeString(self.dtype()));
    if (!pso) {
      TP_THROW(NotImplementedError, "int_signbit_dense kernel missing for ",
               toString(self.dtype()));
    }
    Tensor src_c = materializeForGraph(self);
    Tensor out = emptyMPS(shape, DType::Bool, self.device());
    id<MTLBuffer> out_buf = mtlBufferOf(out);
    id<MTLBuffer> src_buf = mtlBufferOf(src_c);
    const uint32_t n = static_cast<uint32_t>(numel);
    const uint32_t ilp = p10::metal::ILP_PER_THREAD;
    const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:out_buf offset:0 atIndex:0];
        [encoder setBuffer:src_buf offset:0 atIndex:1];
        [encoder setBytes:&n length:sizeof(n) atIndex:2];
        mtl_dispatch1DJob(encoder, pso, threads);
      }
    });
    return out;
  }
  // Integral/bool never hold NaN or Inf, and unsigned/bool are never negative.
  Tensor out = emptyMPS(shape, DType::Bool, self.device());
  fill_kernel(out, Scalar(false));
  return out;
}

Tensor dispatch_unary_ext_float(uint32_t op_id, const Tensor& self,
                                float p0 = 0.0f, float p1 = 0.0f,
                                float p2 = 0.0f,
                                bool promote_int_to_f32 = true) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "MPS unary op expects an MPS tensor");
  }
  Tensor input = self;
  if (!is_metal_elem_float(input.dtype())) {
    if (!promote_int_to_f32) {
      TP_THROW(NotImplementedError, "MPS unary op requires floating dtype, got ",
               toString(input.dtype()));
    }
    input = input.to(DType::Float32);
  }
  const auto shape = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t numel = input.numel();
  if (numel == 0) {
    return emptyMPS(shape, input.dtype(), input.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "MPS unary tensor exceeds 32-bit element limit");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "unary_ext_dense_" + scalarToMetalTypeString(input.dtype()));
  if (!pso) {
    TP_THROW(NotImplementedError, "unary_ext_dense kernel missing for ",
             toString(input.dtype()));
  }
  Tensor src_c = materializeForGraph(input);
  Tensor out = emptyMPS(shape, input.dtype(), input.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> src_buf = mtlBufferOf(src_c);
  HostActParam4 params{static_cast<uint32_t>(numel), op_id, p0, p1, p2, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:src_buf offset:0 atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor dispatch_act_bwd_ext(uint32_t op_id, const Tensor& grad_output,
                            const Tensor& self, float p0 = 0.0f,
                            float p1 = 0.0f, float p2 = 0.0f) {
  if (!grad_output.device().is_mps() || !self.device().is_mps()) {
    TP_THROW(RuntimeError, "MPS activation backward expects MPS tensors");
  }
  if (!is_metal_elem_float(self.dtype())) {
    TP_THROW(NotImplementedError,
             "MPS activation backward requires floating dtype, got ",
             toString(self.dtype()));
  }
  const DType dt = self.dtype();
  Tensor dy = (grad_output.dtype() == dt) ? grad_output : grad_output.to(dt);
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(dy.shape()),
      static_cast<std::vector<int64_t>>(self.shape()));
  Tensor dy_c = (static_cast<std::vector<int64_t>>(dy.shape()) == out_shape)
                    ? materializeForGraph(dy)
                    : materializeForGraph(dy.expand(out_shape));
  Tensor x_c = (static_cast<std::vector<int64_t>>(self.shape()) == out_shape)
                   ? materializeForGraph(self)
                   : materializeForGraph(self.expand(out_shape));
  const int64_t numel = x_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, dt, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "MPS activation backward exceeds 32-bit element limit");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "act_bwd_ext_dense_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "act_bwd_ext_dense kernel missing for ",
             toString(dt));
  }
  Tensor out = emptyMPS(out_shape, dt, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> dy_buf = mtlBufferOf(dy_c);
  id<MTLBuffer> x_buf = mtlBufferOf(x_c);
  HostActParam4 params{static_cast<uint32_t>(numel), op_id, p0, p1, p2, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:dy_buf offset:0 atIndex:1];
      [encoder setBuffer:x_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor dispatch_elem_binary_ext(uint32_t float_op_id, uint32_t int_op_id,
                                const Tensor& self, const Tensor& other,
                                const char* op_name) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": tensors must be on MPS device");
  }
  const DType common = promoteTypes(self.dtype(), other.dtype());
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(self.shape()),
      static_cast<std::vector<int64_t>>(other.shape()));
  Tensor a = (self.dtype() == common) ? self : self.to(common);
  Tensor b = (other.dtype() == common) ? other : other.to(common);
  Tensor a_c = (static_cast<std::vector<int64_t>>(a.shape()) == out_shape)
                   ? materializeForGraph(a)
                   : materializeForGraph(a.expand(out_shape));
  Tensor b_c = (static_cast<std::vector<int64_t>>(b.shape()) == out_shape)
                   ? materializeForGraph(b)
                   : materializeForGraph(b.expand(out_shape));
  const int64_t numel = a_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, common, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, op_name, ": exceeds 32-bit element limit on MPS");
  }
  const bool is_flt = is_metal_elem_float(common);
  if (!is_flt && !is_metal_any_int(common)) {
    TP_THROW(TypeError, op_name, ": unsupported dtype ", toString(common));
  }
  const std::string pso_name =
      (is_flt ? "dense_binary_ext_" : "dense_int_binary_ext_") +
      scalarToMetalTypeString(common);
  id<MTLComputePipelineState> pso = get_cached_elem_pso(pso_name);
  if (!pso) {
    TP_THROW(NotImplementedError, pso_name, " kernel not found");
  }
  Tensor out = emptyMPS(out_shape, common, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  HostElemBinaryExtParams params{static_cast<uint32_t>(numel),
                                 is_flt ? float_op_id : int_op_id, 0.0f, 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:a_buf offset:0 atIndex:1];
      [encoder setBuffer:b_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor dispatch_bitwise_shift_metal(uint32_t int_op_id, const Tensor& self,
                                    const Tensor& other, const char* op_name) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": tensors must be on MPS device");
  }
  if (!is_metal_any_int(self.dtype()) && self.dtype() != DType::Bool) {
    TP_THROW(TypeError, op_name, ": only integral types are supported");
  }
  if (!is_metal_any_int(other.dtype()) && other.dtype() != DType::Bool) {
    TP_THROW(TypeError, op_name, ": only integral types are supported");
  }
  const DType common = native::result_type(self, other);
  if (!is_metal_any_int(common)) {
    TP_THROW(TypeError, op_name, ": unsupported dtype ", toString(common));
  }
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(self.shape()),
      static_cast<std::vector<int64_t>>(other.shape()));
  Tensor a = (self.dtype() == common) ? self : self.to(common);
  Tensor b = (other.dtype() == common) ? other : other.to(common);
  Tensor a_c = (static_cast<std::vector<int64_t>>(a.shape()) == out_shape)
                   ? materializeForGraph(a)
                   : materializeForGraph(a.expand(out_shape));
  Tensor b_c = (static_cast<std::vector<int64_t>>(b.shape()) == out_shape)
                   ? materializeForGraph(b)
                   : materializeForGraph(b.expand(out_shape));
  const int64_t numel = a_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, common, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, op_name, ": exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "dense_int_binary_ext_" + scalarToMetalTypeString(common));
  if (!pso) {
    TP_THROW(NotImplementedError, op_name, " kernel missing for ",
             toString(common));
  }
  Tensor out = emptyMPS(out_shape, common, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  HostElemBinaryExtParams params{static_cast<uint32_t>(numel), int_op_id, 0.0f,
                                 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:a_buf offset:0 atIndex:1];
      [encoder setBuffer:b_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor dispatch_bitwise_binary_metal(const std::string& op,
                                     const Tensor& self,
                                     const Tensor& other) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, op, ": tensors must be on MPS device");
  }
  const DType common = promoteTypes(self.dtype(), other.dtype());
  if (!is_metal_bitwise_dtype(common)) {
    TP_THROW(RuntimeError, op,
             " on MPS requires bool or integral dtypes, got ",
             toString(self.dtype()), " and ", toString(other.dtype()));
  }
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(self.shape()),
      static_cast<std::vector<int64_t>>(other.shape()));
  Tensor a = (self.dtype() == common) ? self : self.to(common);
  Tensor b = (other.dtype() == common) ? other : other.to(common);
  Tensor a_c = (static_cast<std::vector<int64_t>>(a.shape()) == out_shape)
                   ? materializeForGraph(a)
                   : materializeForGraph(a.expand(out_shape));
  Tensor b_c = (static_cast<std::vector<int64_t>>(b.shape()) == out_shape)
                   ? materializeForGraph(b)
                   : materializeForGraph(b.expand(out_shape));
  const int64_t numel = a_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, common, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, op, ": tensor exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "dense_" + op + "_" + scalarToMetalTypeString(common));
  if (!pso) {
    TP_THROW(NotImplementedError, op, " kernel not found for dtype ",
             toString(common));
  }
  Tensor out = emptyMPS(out_shape, common, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  const uint32_t n = static_cast<uint32_t>(numel);
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:a_buf offset:0 atIndex:1];
      [encoder setBuffer:b_buf offset:0 atIndex:2];
      [encoder setBytes:&n length:sizeof(n) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Unary pointwise ops
// ---------------------------------------------------------------------------

enum FastUnaryOp : uint8_t {
  kFastUnaryAbs = 0,
  kFastUnaryNeg,
  kFastUnarySquare,
  kFastUnaryExp,
  kFastUnaryLog,
  kFastUnarySqrt,
  kFastUnaryRsqrt,
  kFastUnarySin,
  kFastUnaryCos,
  kFastUnaryTanh,
  kFastUnarySigmoid,
  kFastUnaryRelu,
  kFastUnarySilu,
  kFastUnaryGeluNone,
  kFastUnaryGeluTanh,
  kFastUnaryCount,
};

struct FastUnaryPsoSlot {
  bool resolved = false;
  id<MTLComputePipelineState> plain = nil;
  id<MTLComputePipelineState> vec = nil;
};

Tensor dispatch_unary_fast(FastUnaryOp op_id, const char* op_name,
                           const Tensor& self, MPSUnaryOpBlock block) {
  if (self.device().is_mps() && is_metal_elem_float(self.dtype()) &&
      self.numel() > 0 && self.numel() <= std::numeric_limits<uint32_t>::max()) {
    Tensor src_c = (self.is_contiguous() && self.storage_offset() == 0)
                       ? self
                       : materializeForGraph(self);
    const DType dt = src_c.dtype();
    const int dt_idx =
        (dt == DType::Float32) ? 0 : (dt == DType::Float16 ? 1 : 2);
    thread_local FastUnaryPsoSlot table[kFastUnaryCount][3];
    FastUnaryPsoSlot& slot = table[op_id][dt_idx];
    if (!slot.resolved) {
      auto& lib = MetalShaderLibrary::getBundledLibrary();
      const std::string p_name =
          std::string("unary_") + op_name + "_" + scalarToMetalTypeString(dt);
      slot.plain =
          lib.hasFunction(p_name) ? lib.getPipelineStateForFunc(p_name) : nil;
      if (slot.plain != nil) {
        mpsRegisterPsoAccessMask((__bridge void*)slot.plain, 0x02u, 0x01u);
      }
      if (dt == DType::Float32) {
        const std::string v_name =
            std::string("unary_vec_") + op_name + "_float";
        slot.vec =
            lib.hasFunction(v_name) ? lib.getPipelineStateForFunc(v_name) : nil;
        if (slot.vec != nil) {
          mpsRegisterPsoAccessMask((__bridge void*)slot.vec, 0x02u, 0x01u);
        }
      }
      slot.resolved = true;
    }
    if (slot.plain != nil) {
      void* in_buf = getMTLBufferFromPointer(src_c.data_ptr());
      if (in_buf) {
        const auto s_sizes = src_c.sizes();
        std::vector<int64_t> out_shape(s_sizes.begin(), s_sizes.end());
        Tensor output(out_shape, dt, src_c.device());
        void* out_buf = getMTLBufferFromPointer(output.data_ptr());
        if (out_buf) {
          const uint32_t elements = static_cast<uint32_t>(src_c.numel());
          const bool use_vec =
              (slot.vec != nil) && ((elements & 3u) == 0u) &&
              ((reinterpret_cast<uintptr_t>(src_c.data_ptr()) & 15u) == 0u) &&
              ((reinterpret_cast<uintptr_t>(output.data_ptr()) & 15u) == 0u);
          id<MTLComputePipelineState> active_pso =
              use_vec ? slot.vec : slot.plain;
          const uint32_t span = use_vec ? (elements >> 2u) : elements;
          const uint32_t total =
              use_vec ? span
                      : static_cast<uint32_t>(
                            (span + p10::metal::ILP_PER_THREAD - 1u) /
                            p10::metal::ILP_PER_THREAD);
          // Cap threadgroup size at 256 for small/medium tensors so wave
          // scheduling spreads across all GPU cores without wave-tail stalls.
          const uint32_t max_tg =
              static_cast<uint32_t>([active_pso maxTotalThreadsPerThreadgroup]);
          const uint32_t cap = (elements <= 262144u) ? 256u : max_tg;
          const uint32_t per_group = std::min(total, std::min(cap, max_tg));

          MPSStream* stream = getCurrentMPSStream();
          run_serialized(stream->queue(), ^() {
            @autoreleasepool {
              auto encoder = stream->commandEncoder();
              [encoder setComputePipelineState:active_pso];
              [encoder setBuffer:(__bridge id<MTLBuffer>)out_buf
                          offset:0
                         atIndex:0];
              [encoder setBuffer:(__bridge id<MTLBuffer>)in_buf
                          offset:0
                         atIndex:1];
              [encoder setBytes:&span length:sizeof(span) atIndex:2];
              [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(per_group, 1, 1)];
            }
          });
          return output;
        }
      }
    }
  }
  return unaryShaderOrOp(op_name, self, block);
}

Tensor abs_kernel(const Tensor& self) {
  if (isComplexType(self.dtype())) {
    namespace ops = tensorplay::tpx::ops;
    Tensor phys = self.unsafeGetTensorImpl()->is_conj()
                      ? ops::conj_physical(self)
                      : self;
    Tensor vr = ops::view_as_real(phys);
    return ops::hypot(ops::select(vr, -1, 0), ops::select(vr, -1, 1));
  }
  return dispatch_unary_fast(kFastUnaryAbs, "abs", self, absBlock);
}
Tensor neg_kernel(const Tensor& self) {
  if (isComplexType(self.dtype())) {
    namespace ops = tensorplay::tpx::ops;
    Tensor phys = self.unsafeGetTensorImpl()->is_conj()
                      ? ops::conj_physical(self)
                      : self;
    return ops::view_as_complex(neg_kernel(ops::view_as_real(phys)).contiguous());
  }
  return dispatch_unary_fast(kFastUnaryNeg, "neg", self, negBlock);
}
Tensor square_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnarySquare, "square", self, squareBlock);
}
Tensor sign_kernel(const Tensor& self) {
  return unaryShaderOrOp("sign", self, signBlock);
}
Tensor exp_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnaryExp, "exp", self, expBlock);
}
Tensor expm1_kernel(const Tensor& self) {
  return unaryShaderOrOp("expm1", self, expm1Block);
}
Tensor log_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnaryLog, "log", self, logBlock);
}
Tensor log10_kernel(const Tensor& self) {
  return unaryOp("log10", self,
                 ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    return logWithBaseBlock(g, x, 10.0);
  });
}
Tensor log2_kernel(const Tensor& self) {
  return unaryOp("log2", self,
                 ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    return logWithBaseBlock(g, x, 2.0);
  });
}
Tensor log1p_kernel(const Tensor& self) {
  return unaryShaderOrOp("log1p", self, log1pBlock);
}
Tensor sqrt_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnarySqrt, "sqrt", self, sqrtBlock);
}
Tensor rsqrt_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnaryRsqrt, "rsqrt", self, rsqrtBlock);
}
Tensor reciprocal_kernel(const Tensor& self) {
  return unaryShaderOrOp("reciprocal", self, reciprocalBlock);
}
Tensor sin_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnarySin, "sin", self, sinBlock);
}
Tensor cos_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnaryCos, "cos", self, cosBlock);
}
Tensor tan_kernel(const Tensor& self) { return unaryOp("tan", self, tanBlock); }
Tensor asin_kernel(const Tensor& self) {
  return unaryOp("asin", self, asinBlock);
}
Tensor acos_kernel(const Tensor& self) {
  return unaryOp("acos", self, acosBlock);
}
Tensor atan_kernel(const Tensor& self) {
  return unaryOp("atan", self, atanBlock);
}
Tensor sinh_kernel(const Tensor& self) {
  return unaryOp("sinh", self, sinhBlock);
}
Tensor cosh_kernel(const Tensor& self) {
  return unaryOp("cosh", self, coshBlock);
}
Tensor tanh_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnaryTanh, "tanh", self, tanhBlock);
}
Tensor asinh_kernel(const Tensor& self) {
  return unaryOp("asinh", self, asinhBlock);
}
Tensor acosh_kernel(const Tensor& self) {
  return unaryOp("acosh", self, acoshBlock);
}
Tensor atanh_kernel(const Tensor& self) {
  return unaryOp("atanh", self, atanhBlock);
}
Tensor erf_kernel(const Tensor& self) {
  return unaryShaderOrOp("erf", self, erfBlock);
}
Tensor erfc_kernel(const Tensor& self) {
  return unaryShaderOrOp("erfc", self, erfcBlock);
}
Tensor floor_kernel(const Tensor& self) {
  return unaryShaderOrOp("floor", self, floorBlock);
}
Tensor ceil_kernel(const Tensor& self) {
  return unaryShaderOrOp("ceil", self, ceilBlock);
}
Tensor round_kernel(const Tensor& self) {
  return unaryShaderOrOp("round", self, roundBlock);
}
Tensor trunc_kernel(const Tensor& self) {
  return unaryShaderOrOp("trunc", self, truncBlock);
}
Tensor frac_kernel(const Tensor& self) {
  return unaryOp("frac", self, fracBlock);
}
Tensor bitwise_not_kernel(const Tensor& self) {
  return dispatch_bitwise_not_metal(self);
}

Tensor& bitwise_not_inplace_kernel(Tensor& self) {
  Tensor r = bitwise_not_kernel(self);
  self.copy_(r);
  return self;
}

Tensor bitwise_and_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_bitwise_binary_metal("bitwise_and", self, other);
}

Tensor bitwise_and_scalar_kernel(const Tensor& self, const Scalar& other) {
  const DType dt = result_type(other, self.dtype());
  Tensor other_t = scalarToTensor(other, dt, self.device());
  return dispatch_bitwise_binary_metal("bitwise_and", self, other_t);
}

Tensor& bitwise_and_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor r = bitwise_and_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor& bitwise_and_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
  Tensor r = bitwise_and_scalar_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor bitwise_or_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_bitwise_binary_metal("bitwise_or", self, other);
}

Tensor bitwise_or_scalar_kernel(const Tensor& self, const Scalar& other) {
  const DType dt = result_type(other, self.dtype());
  Tensor other_t = scalarToTensor(other, dt, self.device());
  return dispatch_bitwise_binary_metal("bitwise_or", self, other_t);
}

Tensor& bitwise_or_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor r = bitwise_or_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor& bitwise_or_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
  Tensor r = bitwise_or_scalar_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor bitwise_xor_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_bitwise_binary_metal("bitwise_xor", self, other);
}

Tensor bitwise_xor_scalar_kernel(const Tensor& self, const Scalar& other) {
  const DType dt = result_type(other, self.dtype());
  Tensor other_t = scalarToTensor(other, dt, self.device());
  return dispatch_bitwise_binary_metal("bitwise_xor", self, other_t);
}

Tensor& bitwise_xor_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor r = bitwise_xor_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor& bitwise_xor_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
  Tensor r = bitwise_xor_scalar_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor logical_not_kernel(const Tensor& self) {
  Tensor b = (self.dtype() == DType::Bool) ? self : self.to(DType::Bool);
  return dispatch_bitwise_not_metal(b);
}

Tensor logical_and_kernel(const Tensor& self, const Tensor& other) {
  Tensor a = (self.dtype() == DType::Bool) ? self : self.to(DType::Bool);
  Tensor b = (other.dtype() == DType::Bool) ? other : other.to(DType::Bool);
  return dispatch_bitwise_binary_metal("bitwise_and", a, b);
}

Tensor logical_or_kernel(const Tensor& self, const Tensor& other) {
  Tensor a = (self.dtype() == DType::Bool) ? self : self.to(DType::Bool);
  Tensor b = (other.dtype() == DType::Bool) ? other : other.to(DType::Bool);
  return dispatch_bitwise_binary_metal("bitwise_or", a, b);
}

Tensor logical_xor_kernel(const Tensor& self, const Tensor& other) {
  Tensor a = (self.dtype() == DType::Bool) ? self : self.to(DType::Bool);
  Tensor b = (other.dtype() == DType::Bool) ? other : other.to(DType::Bool);
  return dispatch_bitwise_binary_metal("bitwise_xor", a, b);
}

Tensor& logical_not_inplace_kernel(Tensor& self) {
  Tensor r = logical_not_kernel(self);
  self.copy_(r);
  return self;
}

Tensor& logical_and_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor r = logical_and_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor& logical_or_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor r = logical_or_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor& logical_xor_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor r = logical_xor_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor isfinite_kernel(const Tensor& self) {
  if (isComplexType(self.dtype())) {
    namespace ops = tensorplay::tpx::ops;
    Tensor phys = self.unsafeGetTensorImpl()->is_conj()
                      ? ops::conj_physical(self)
                      : self;
    Tensor vr = ops::view_as_real(phys);
    return logical_and_kernel(isfinite_kernel(ops::select(vr, -1, 0)),
                              isfinite_kernel(ops::select(vr, -1, 1)));
  }
  return unaryOp("isfinite", self, isfiniteBlock, DType::Bool);
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

Tensor sigmoid_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnarySigmoid, "sigmoid", self, sigmoidBlock);
}

Tensor relu_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnaryRelu, "relu", self, reluBlock);
}

Tensor& relu_inplace_kernel(Tensor& self) {
  if (self.device().is_mps() && self.is_contiguous() &&
      is_metal_elem_float(self.dtype()) && self.numel() > 0 &&
      self.numel() <= std::numeric_limits<uint32_t>::max()) {
    id<MTLComputePipelineState> pso = get_cached_elem_pso(
        "inplace_relu_" + scalarToMetalTypeString(self.dtype()));
    const NSUInteger byte_offset =
        static_cast<NSUInteger>(self.storage_offset()) *
        static_cast<NSUInteger>(self.itemsize());
    void* raw_buf = getMTLBufferFromPointer(self.impl()->storage().data());
    if (!raw_buf && byte_offset == 0) {
      raw_buf = getMTLBufferFromPointer(self.data_ptr());
    }
    if (pso && raw_buf) {
      id<MTLBuffer> buf = (__bridge id<MTLBuffer>)raw_buf;
      const uint32_t n = static_cast<uint32_t>(self.numel());
      const uint32_t ilp = p10::metal::ILP_PER_THREAD;
      const uint32_t threads = static_cast<uint32_t>((n + ilp - 1) / ilp);
      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          auto encoder = stream->commandEncoder();
          [encoder setComputePipelineState:pso];
          [encoder setBuffer:buf offset:byte_offset atIndex:0];
          [encoder setBytes:&n length:sizeof(n) atIndex:1];
          mtl_dispatch1DJob(encoder, pso, threads);
        }
      });
      return self;
    }
  }
  if (self.numel() == 0) {
    return self;
  }
  Tensor result = relu_kernel(self);
  self.copy_(result);
  return self;
}

Tensor clamp_backward_kernel(const Tensor& grad_output, const Tensor& self,
                             const std::optional<Scalar>& min_val,
                             const std::optional<Scalar>& max_val) {
  const uint32_t flag = (min_val.has_value() ? 1u : 0u) |
                        (max_val.has_value() ? 2u : 0u);
  const float lo =
      min_val.has_value() ? static_cast<float>(min_val->to<double>()) : 0.0f;
  const float hi =
      max_val.has_value() ? static_cast<float>(max_val->to<double>()) : 0.0f;
  if (auto result = dispatch_act_bwd_param("clamp_backward", grad_output, self,
                                           flag, lo, hi, 0.0f)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "clamp_backward on MPS requires floating point tensors");
}

Tensor threshold_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                 const Scalar& threshold) {
  if (auto result = dispatch_act_bwd_param(
          "threshold_backward", grad_output, self, 0u,
          static_cast<float>(threshold.to<double>()), 0.0f, 0.0f)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "threshold_backward on MPS requires floating point tensors");
}

Tensor tanh_backward_kernel(const Tensor& grad_output, const Tensor& output) {
  if (auto result =
          activationBackwardShader("tanh_backward", grad_output, output)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "tanh_backward on MPS requires floating point tensors");
}

Tensor sigmoid_backward_kernel(const Tensor& grad_output,
                               const Tensor& output) {
  if (auto result =
          activationBackwardShader("sigmoid_backward", grad_output, output)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "sigmoid_backward on MPS requires floating point tensors");
}

Tensor hardsigmoid_backward_kernel(const Tensor& grad_output,
                                   const Tensor& self) {
  if (auto result = activationBackwardShader("hardsigmoid_backward",
                                             grad_output, self)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "hardsigmoid_backward on MPS requires floating point tensors");
}

Tensor hardswish_backward_kernel(const Tensor& grad_output,
                                 const Tensor& self) {
  if (auto result = activationBackwardShader("hardswish_backward",
                                             grad_output, self)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "hardswish_backward on MPS requires floating point tensors");
}

Tensor mish_backward_kernel(const Tensor& grad_output, const Tensor& self) {
  if (auto result =
          activationBackwardShader("mish_backward", grad_output, self)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "mish_backward on MPS requires floating point tensors");
}

Tensor hardtanh_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Scalar& min_val, const Scalar& max_val) {
  if (auto result = dispatch_act_bwd_param(
          "hardtanh_backward", grad_output, self, 0u,
          static_cast<float>(min_val.to<double>()),
          static_cast<float>(max_val.to<double>()), 0.0f)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "hardtanh_backward on MPS requires floating point tensors");
}

Tensor leaky_relu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Scalar& negative_slope,
                                  bool self_is_result) {
  (void)self_is_result;
  if (auto result = dispatch_act_bwd_param(
          "leaky_relu_backward", grad_output, self, 0u,
          static_cast<float>(negative_slope.to<double>()), 0.0f, 0.0f)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "leaky_relu_backward on MPS requires floating point tensors");
}

Tensor elu_backward_kernel(const Tensor& grad_output, const Scalar& alpha,
                           const Scalar& scale, const Scalar& input_scale,
                           bool is_result, const Tensor& self_or_result) {
  if (auto result = dispatch_act_bwd_param(
          "elu_backward", grad_output, self_or_result, is_result ? 1u : 0u,
          static_cast<float>(alpha.to<double>()),
          static_cast<float>(scale.to<double>()),
          static_cast<float>(input_scale.to<double>()))) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "elu_backward on MPS requires floating point tensors");
}

Tensor softplus_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Scalar& beta, const Scalar& threshold) {
  if (auto result = dispatch_act_bwd_param(
          "softplus_backward", grad_output, self, 0u,
          static_cast<float>(beta.to<double>()),
          static_cast<float>(threshold.to<double>()), 0.0f)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "softplus_backward on MPS requires floating point tensors");
}

Tensor gelu_kernel(const Tensor& self, const std::string& approximate) {
  if (approximate != "none" && approximate != "tanh") {
    TP_THROW(ValueError,
             "approximate argument must be either none or tanh, but got ",
             approximate);
  }
  const bool is_tanh = (approximate == "tanh");
  return dispatch_unary_fast(
      is_tanh ? kFastUnaryGeluTanh : kFastUnaryGeluNone,
      is_tanh ? "gelu_tanh" : "gelu_none",
      self,
      ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
        if (is_tanh) {
          const double kSqrt2OverPi = 0.7978845608028654;
          MPSGraphTensor* x3 = [g multiplicationWithPrimaryTensor:[g squareWithTensor:x name:nil]
                                                 secondaryTensor:x
                                                            name:nil];
          MPSGraphTensor* cubic = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.044715
                                                                                 dataType:x.dataType]
                                                    secondaryTensor:x3
                                                               name:nil];
          MPSGraphTensor* poly =
              [g additionWithPrimaryTensor:x secondaryTensor:cubic name:nil];
          poly = [g multiplicationWithPrimaryTensor:poly
                                   secondaryTensor:[g constantWithScalar:kSqrt2OverPi
                                                                dataType:x.dataType]
                                              name:nil];
          MPSGraphTensor* tanh = [g tanhWithTensor:poly name:nil];
          MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
          MPSGraphTensor* inner =
              [g additionWithPrimaryTensor:one secondaryTensor:tanh name:nil];
          MPSGraphTensor* half = [g constantWithScalar:0.5 dataType:x.dataType];
          return [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half
                                                                        secondaryTensor:x
                                                                                   name:nil]
                                    secondaryTensor:inner
                                               name:nil];
        }
        MPSGraphTensor* half = [g constantWithScalar:0.5 dataType:x.dataType];
        MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
        MPSGraphTensor* sqrt2 = [g constantWithScalar:1.4142135623730951
                                             dataType:x.dataType];
        MPSGraphTensor* xOverSqrt2 = [g divisionWithPrimaryTensor:x
                                                      secondaryTensor:sqrt2
                                                                 name:nil];
        MPSGraphTensor* erf = [g erfWithTensor:xOverSqrt2 name:nil];
        MPSGraphTensor* inner =
            [g additionWithPrimaryTensor:one secondaryTensor:erf name:nil];
        return [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half
                                                                      secondaryTensor:x
                                                                                 name:nil]
                                  secondaryTensor:inner
                                             name:nil];
      });
}

Tensor silu_kernel(const Tensor& self) {
  return dispatch_unary_fast(kFastUnarySilu, "silu", self, siluBlock);
}

Tensor silu_backward_kernel(const Tensor& grad_output, const Tensor& self) {
  if (auto result =
          activationBackwardShader("silu_backward", grad_output, self)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "silu_backward on MPS requires floating point tensors");
}

Tensor gelu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                            const std::string& approximate) {
  if (approximate != "none" && approximate != "tanh") {
    TP_THROW(ValueError,
             "approximate argument must be either none or tanh, but got ",
             approximate);
  }
  const std::string op = (approximate == "tanh") ? "gelu_tanh_backward"
                                                 : "gelu_none_backward";
  if (auto result = activationBackwardShader(op, grad_output, self)) {
    return *result;
  }
  TP_THROW(NotImplementedError,
           "gelu_backward on MPS requires floating point tensors");
}

Tensor hardtanh_kernel_impl(const Tensor& self, const Scalar& min_val,
                            const Scalar& max_val) {
  return unaryOp(
      graphKey("hardtanh", {scalarKey(min_val), scalarKey(max_val)}),
      self, ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    MPSGraphTensor* lo = [g constantWithScalar:min_val.to<double>()
                                     dataType:x.dataType];
    MPSGraphTensor* hi = [g constantWithScalar:max_val.to<double>()
                                     dataType:x.dataType];
    return [g clampWithTensor:x minValueTensor:lo maxValueTensor:hi name:nil];
  });
}

Tensor hardsigmoid_kernel_impl(const Tensor& self) {
  return unaryShaderOrOp("hardsigmoid", self,
                 ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:x.dataType];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
    MPSGraphTensor* sixth = [g constantWithScalar:1.0 / 6.0 dataType:x.dataType];
    MPSGraphTensor* half = [g constantWithScalar:0.5 dataType:x.dataType];
    MPSGraphTensor* scaled = [g multiplicationWithPrimaryTensor:x
                                                secondaryTensor:sixth
                                                           name:nil];
    MPSGraphTensor* shifted =
        [g additionWithPrimaryTensor:scaled secondaryTensor:half name:nil];
    return [g clampWithTensor:shifted minValueTensor:zero maxValueTensor:one name:nil];
  });
}

Tensor hardswish_kernel_impl(const Tensor& self) {
  return unaryShaderOrOp("hardswish", self, hardswishBlock);
}

Tensor leaky_relu_kernel_impl(const Tensor& self,
                              const Scalar& negative_slope) {
  if (auto result = dispatch_act_fwd_param(
          "leaky_relu_fwd", self, 0u,
          static_cast<float>(negative_slope.to<double>()), 0.0f, 0.0f)) {
    return *result;
  }
  return unaryOp(
      graphKey("leaky_relu", {scalarKey(negative_slope)}), self,
      ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    // leaky_relu(x) = x > 0 ? x : alpha * x
    MPSGraphTensor* alpha = [g constantWithScalar:negative_slope.to<double>()
                                          dataType:x.dataType];
    MPSGraphTensor* scaled = [g multiplicationWithPrimaryTensor:x
                                                secondaryTensor:alpha
                                                           name:nil];
    MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:x.dataType];
    MPSGraphTensor* pred = [g greaterThanWithPrimaryTensor:x
                                          secondaryTensor:zero
                                                     name:nil];
    return [g selectWithPredicateTensor:pred
                    truePredicateTensor:x
                   falsePredicateTensor:scaled
                                   name:nil];
  });
}

Tensor elu_kernel_impl(const Tensor& self, const Scalar& alpha,
                       const Scalar& scale, const Scalar& input_scale) {
  if (auto result = dispatch_act_fwd_param(
          "elu_fwd", self, 0u, static_cast<float>(alpha.to<double>()),
          static_cast<float>(scale.to<double>()),
          static_cast<float>(input_scale.to<double>()))) {
    return *result;
  }
  return unaryOp(
      graphKey("elu", {scalarKey(alpha), scalarKey(scale),
                       scalarKey(input_scale)}), self,
      ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    // elu(x) = x>0 ? x : alpha*(exp(x)-1), with scale/input_scale folded in.
    MPSGraphTensor* alphaC = [g constantWithScalar:alpha.to<double>()
                                            dataType:x.dataType];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
    MPSGraphTensor* exp = [g exponentWithTensor:x name:nil];
    MPSGraphTensor* expm1 =
        [g subtractionWithPrimaryTensor:exp secondaryTensor:one name:nil];
    MPSGraphTensor* negPart = [g multiplicationWithPrimaryTensor:alphaC
                                      secondaryTensor:expm1
                                                 name:nil];
    MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:x.dataType];
    MPSGraphTensor* pred = [g greaterThanWithPrimaryTensor:x
                                          secondaryTensor:zero
                                                     name:nil];
    MPSGraphTensor* scaleC = [g constantWithScalar:scale.to<double>()
                                     dataType:x.dataType];
    MPSGraphTensor* inputScaleC = [g constantWithScalar:input_scale.to<double>()
                                            dataType:x.dataType];
    MPSGraphTensor* xScaled = [g multiplicationWithPrimaryTensor:x
                                                 secondaryTensor:inputScaleC
                                                            name:nil];
    MPSGraphTensor* result = [g selectWithPredicateTensor:pred
                                      truePredicateTensor:xScaled
                                     falsePredicateTensor:negPart
                                                     name:nil];
    return [g multiplicationWithPrimaryTensor:result
                              secondaryTensor:scaleC
                                         name:nil];
  });
}

Tensor mish_kernel_impl(const Tensor& self) {
  return unaryShaderOrOp("mish", self, mishBlock);
}

Tensor tanhshrink_kernel_impl(const Tensor& self) {
  return unaryShaderOrOp("tanhshrink", self, tanhshrinkBlock);
}

Tensor softplus_kernel_impl(const Tensor& self, const Scalar& beta,
                              const Scalar& threshold) {
  return unaryOp(
      graphKey("softplus", {scalarKey(beta), scalarKey(threshold)}), self,
      ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    // softplus(x) = (1/beta)*log(1+exp(beta*x)) when beta*x <= threshold,
    // else x.
    const double betaVal = beta.to<double>();
    MPSGraphTensor* betaC = [g constantWithScalar:betaVal dataType:x.dataType];
    MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:x.dataType];
    MPSGraphTensor* bx = [g multiplicationWithPrimaryTensor:x
                                            secondaryTensor:betaC
                                                       name:nil];
    MPSGraphTensor* exp = [g exponentWithTensor:bx name:nil];
    MPSGraphTensor* exp1 =
        [g additionWithPrimaryTensor:exp secondaryTensor:one name:nil];
    MPSGraphTensor* log = [g logarithmWithTensor:exp1 name:nil];
    MPSGraphTensor* invBeta = [g reciprocalWithTensor:betaC name:nil];
    MPSGraphTensor* soft = [g multiplicationWithPrimaryTensor:log
                                             secondaryTensor:invBeta
                                                        name:nil];
    MPSGraphTensor* threshC = [g constantWithScalar:threshold.to<double>()
                                          dataType:x.dataType];
    MPSGraphTensor* pred = [g greaterThanWithPrimaryTensor:bx
                                          secondaryTensor:threshC
                                                     name:nil];
    return [g selectWithPredicateTensor:pred
                    truePredicateTensor:x
                   falsePredicateTensor:soft
                                   name:nil];
  });
}

// ---------------------------------------------------------------------------
// Comparison ops
// ---------------------------------------------------------------------------

// The shader answers a call over two operands that already share a shape; the
// graph is reached by every other call, including the ones that need an
// expansion or a promotion first.
#define DEFINE_MPS_CMP_TENSOR_KERNEL(NAME, BLOCK)                        \
  Tensor NAME##_tensor_kernel(const Tensor& self, const Tensor& other) { \
    if (auto result = compareShader(#NAME, self, other)) {               \
      return *result;                                                    \
    }                                                                    \
    return binaryOp(#NAME, self, other, BLOCK, std::nullopt,             \
                    std::nullopt, DType::Bool);                          \
  }

DEFINE_MPS_CMP_TENSOR_KERNEL(eq, eqBlock)
DEFINE_MPS_CMP_TENSOR_KERNEL(ne, neBlock)
DEFINE_MPS_CMP_TENSOR_KERNEL(lt, ltBlock)
DEFINE_MPS_CMP_TENSOR_KERNEL(le, leBlock)
DEFINE_MPS_CMP_TENSOR_KERNEL(gt, gtBlock)
DEFINE_MPS_CMP_TENSOR_KERNEL(ge, geBlock)

#undef DEFINE_MPS_CMP_TENSOR_KERNEL

#define DEFINE_MPS_CMP_SCALAR_KERNEL(NAME, TENSOR_FN)                \
  Tensor NAME##_scalar_kernel(const Tensor& self, const Scalar& other) { \
    const DType common = result_type(other, self.dtype());           \
    Tensor other_t = scalarToTensor(other, common, self.device());   \
    return TENSOR_FN(self, other_t);                                 \
  }

DEFINE_MPS_CMP_SCALAR_KERNEL(eq, eq_tensor_kernel)
DEFINE_MPS_CMP_SCALAR_KERNEL(ne, ne_tensor_kernel)
DEFINE_MPS_CMP_SCALAR_KERNEL(lt, lt_tensor_kernel)
DEFINE_MPS_CMP_SCALAR_KERNEL(le, le_tensor_kernel)
DEFINE_MPS_CMP_SCALAR_KERNEL(gt, gt_tensor_kernel)
DEFINE_MPS_CMP_SCALAR_KERNEL(ge, ge_tensor_kernel)

#undef DEFINE_MPS_CMP_SCALAR_KERNEL

// ---------------------------------------------------------------------------
// where / clamp
// ---------------------------------------------------------------------------

Tensor where_kernel(const Tensor& condition, const Tensor& self,
                    const Tensor& other) {
  return whereOp(condition, self, other);
}

Tensor clamp_kernel(const Tensor& self, const std::optional<Scalar>& min,
                    const std::optional<Scalar>& max) {
  if (min.has_value() || max.has_value()) {
    if (auto result = clampShader(self, min, max)) {
      return *result;
    }
    if (self.device().is_mps() && is_metal_elem_float(self.dtype()) &&
        self.numel() > 0 &&
        self.numel() <= std::numeric_limits<uint32_t>::max() &&
        (!self.is_contiguous() || self.storage_offset() != 0)) {
      Tensor contiguous = materializeForGraph(self);
      if (auto result = clampShader(contiguous, min, max)) {
        return *result;
      }
    }
  }
  return unaryOp(
      graphKey("clamp", {min ? scalarKey(*min) : std::string("none"),
                         max ? scalarKey(*max) : std::string("none")}), self,
      ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    if (min.has_value() && max.has_value()) {
      MPSGraphTensor* lo = [g constantWithScalar:min->to<double>()
                                         dataType:x.dataType];
      MPSGraphTensor* hi = [g constantWithScalar:max->to<double>()
                                       dataType:x.dataType];
      return [g clampWithTensor:x minValueTensor:lo maxValueTensor:hi name:nil];
    }
    if (min.has_value()) {
      MPSGraphTensor* lo = [g constantWithScalar:min->to<double>()
                                     dataType:x.dataType];
      return [g maximumWithPrimaryTensor:x secondaryTensor:lo name:nil];
    }
    if (max.has_value()) {
      MPSGraphTensor* hi = [g constantWithScalar:max->to<double>()
                                     dataType:x.dataType];
      return [g minimumWithPrimaryTensor:x secondaryTensor:hi name:nil];
    }
    return x;
  });
}

Tensor clamp_min_kernel(const Tensor& self, const Scalar& min) {
  if (auto result = clampShader(self, min, std::nullopt)) {
    return *result;
  }
  if (self.device().is_mps() && is_metal_elem_float(self.dtype()) &&
      self.numel() > 0 && self.numel() <= std::numeric_limits<uint32_t>::max() &&
      (!self.is_contiguous() || self.storage_offset() != 0)) {
    Tensor contiguous = materializeForGraph(self);
    if (auto result = clampShader(contiguous, min, std::nullopt)) {
      return *result;
    }
  }
  return unaryOp(graphKey("clamp_min", {scalarKey(min)}), self,
                 ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    MPSGraphTensor* lo = [g constantWithScalar:min.to<double>()
                                 dataType:x.dataType];
    return [g maximumWithPrimaryTensor:x secondaryTensor:lo name:nil];
  });
}

Tensor clamp_max_kernel(const Tensor& self, const Scalar& max) {
  if (auto result = clampShader(self, std::nullopt, max)) {
    return *result;
  }
  if (self.device().is_mps() && is_metal_elem_float(self.dtype()) &&
      self.numel() > 0 && self.numel() <= std::numeric_limits<uint32_t>::max() &&
      (!self.is_contiguous() || self.storage_offset() != 0)) {
    Tensor contiguous = materializeForGraph(self);
    if (auto result = clampShader(contiguous, std::nullopt, max)) {
      return *result;
    }
  }
  return unaryOp(graphKey("clamp_max", {scalarKey(max)}), self,
                 ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    MPSGraphTensor* hi = [g constantWithScalar:max.to<double>()
                                     dataType:x.dataType];
    return [g minimumWithPrimaryTensor:x secondaryTensor:hi name:nil];
  });
}

Tensor& clamp_min__kernel(Tensor& self, const Scalar& min) {
  Tensor result = clamp_min_kernel(self, min);
  self.copy_(result);
  return self;
}

Tensor& clamp_max__kernel(Tensor& self, const Scalar& max) {
  Tensor result = clamp_max_kernel(self, max);
  self.copy_(result);
  return self;
}

Tensor& clamp__kernel(Tensor& self, const std::optional<Scalar>& min,
                       const std::optional<Scalar>& max) {
  Tensor result = clamp_kernel(self, min, max);
  self.copy_(result);
  return self;
}

// ---------------------------------------------------------------------------
// softmax / log_softmax
// ---------------------------------------------------------------------------

DType resolve_softmax_dtype(DType dtype, DType self_dtype) {
  DType out_dtype = (dtype != DType::Undefined) ? dtype : self_dtype;
  if (isIntegralType(out_dtype)) out_dtype = DType::Float32;
  return out_dtype;
}

Tensor softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
  const DType out_dtype = resolve_softmax_dtype(dtype, self.dtype());
  if (dim < 0) dim += self.dim();
  if (auto result = softmaxRowShader(self, dim, out_dtype)) {
    return *result;
  }
  return unaryOp(graphKey("softmax", {std::to_string(dim)}), self,
                 ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    MPSDataType dt = getMPSDataType(out_dtype);
    MPSGraphTensor* xc = ([x dataType] == dt)
        ? x
        : [g castTensor:x toType:dt name:@"cast_in"];
    return [g softMaxWithTensor:xc axis:(NSInteger)dim name:nil];
  }, out_dtype);
}

Tensor log_softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
  const DType out_dtype = resolve_softmax_dtype(dtype, self.dtype());
  if (dim < 0) dim += self.dim();
  if (auto result = logSoftmaxRowShader(self, dim, out_dtype)) {
    return *result;
  }
  return unaryOp(graphKey("log_softmax", {std::to_string(dim)}), self,
                 ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* x) {
    // log_softmax(x) = x - log(sum(exp(x), axis))
    MPSDataType dt = getMPSDataType(out_dtype);
    MPSGraphTensor* xc = ([x dataType] == dt)
        ? x
        : [g castTensor:x toType:dt name:@"cast_in"];
    MPSGraphTensor* exp = [g exponentWithTensor:xc name:nil];
    MPSGraphTensor* sum = [g reductionSumWithTensor:exp axis:(NSInteger)dim name:nil];
    NSMutableArray<NSNumber*>* keepdimShape = [[x.shape mutableCopy] autorelease];
    keepdimShape[dim] = @1;
    MPSGraphTensor* sumKeep =
        [g reshapeTensor:sum withShape:keepdimShape name:nil];
    MPSGraphTensor* logsum = [g logarithmWithTensor:sumKeep name:nil];
    return [g subtractionWithPrimaryTensor:xc secondaryTensor:logsum name:nil];
  }, out_dtype);
}

Tensor softmax_backward_data_kernel(const Tensor& grad_output,
                                    const Tensor& output, int64_t dim,
                                    DType input_dtype) {
  const DType out_dtype =
      (input_dtype != DType::Undefined) ? input_dtype : grad_output.dtype();
  if (auto result =
          softmaxBackwardRowShader(grad_output, output, dim,
                                   /*is_log_softmax=*/false)) {
    return result->dtype() == out_dtype ? *result : result->to(out_dtype);
  }
  TP_THROW(NotImplementedError,
           "_softmax_backward_data on MPS requires floating point tensors");
}

Tensor log_softmax_backward_data_kernel(const Tensor& grad_output,
                                        const Tensor& output, int64_t dim,
                                        DType input_dtype) {
  const DType out_dtype =
      (input_dtype != DType::Undefined) ? input_dtype : grad_output.dtype();
  if (auto result =
          softmaxBackwardRowShader(grad_output, output, dim,
                                   /*is_log_softmax=*/true)) {
    return result->dtype() == out_dtype ? *result : result->to(out_dtype);
  }
  TP_THROW(NotImplementedError,
           "_log_softmax_backward_data on MPS requires floating point tensors");
}

// ---------------------------------------------------------------------------
// Extended predicates, unary math, activations, bitwise shifts, where/clamp
// ---------------------------------------------------------------------------

Tensor isnan_kernel(const Tensor& self) {
  if (isComplexType(self.dtype())) {
    namespace ops = tensorplay::tpx::ops;
    Tensor phys = self.unsafeGetTensorImpl()->is_conj()
                      ? ops::conj_physical(self)
                      : self;
    Tensor vr = ops::view_as_real(phys);
    return logical_or_kernel(dispatch_unary_pred(0u, ops::select(vr, -1, 0)),
                             dispatch_unary_pred(0u, ops::select(vr, -1, 1)));
  }
  return dispatch_unary_pred(0u, self);
}
Tensor isinf_kernel(const Tensor& self) {
  if (isComplexType(self.dtype())) {
    namespace ops = tensorplay::tpx::ops;
    Tensor phys = self.unsafeGetTensorImpl()->is_conj()
                      ? ops::conj_physical(self)
                      : self;
    Tensor vr = ops::view_as_real(phys);
    return logical_or_kernel(dispatch_unary_pred(1u, ops::select(vr, -1, 0)),
                             dispatch_unary_pred(1u, ops::select(vr, -1, 1)));
  }
  return dispatch_unary_pred(1u, self);
}
Tensor isposinf_kernel(const Tensor& self) { return dispatch_unary_pred(2u, self); }
Tensor isneginf_kernel(const Tensor& self) { return dispatch_unary_pred(3u, self); }
Tensor signbit_kernel(const Tensor& self) { return dispatch_unary_pred(4u, self); }

Tensor exp2_kernel(const Tensor& self) { return dispatch_unary_ext_float(0u, self); }
Tensor sinc_kernel(const Tensor& self) { return dispatch_unary_ext_float(1u, self); }
Tensor deg2rad_kernel(const Tensor& self) { return dispatch_unary_ext_float(2u, self); }
Tensor rad2deg_kernel(const Tensor& self) { return dispatch_unary_ext_float(3u, self); }
Tensor sec_kernel(const Tensor& self) { return dispatch_unary_ext_float(4u, self); }
Tensor csc_kernel(const Tensor& self) { return dispatch_unary_ext_float(5u, self); }
Tensor cot_kernel(const Tensor& self) { return dispatch_unary_ext_float(6u, self); }
Tensor erfinv_kernel(const Tensor& self) { return dispatch_unary_ext_float(15u, self); }
Tensor lgamma_kernel(const Tensor& self) { return dispatch_unary_ext_float(16u, self); }
Tensor digamma_kernel(const Tensor& self) { return dispatch_unary_ext_float(17u, self); }
Tensor i0_kernel(const Tensor& self) { return dispatch_unary_ext_float(18u, self); }

Tensor selu_kernel_impl(const Tensor& self) {
  if (self.dtype() == DType::Bool) {
    TP_THROW(TypeError, "selu is not supported for bool tensors");
  }
  return dispatch_unary_ext_float(7u, self);
}

Tensor& selu_out_kernel(const Tensor& self, Tensor& out) {
  return write_elem_out(out, selu_kernel_impl(self));
}

Tensor relu6_kernel_impl(const Tensor& self) {
  if (is_metal_elem_float(self.dtype())) {
    return dispatch_unary_ext_float(8u, self, 0.0f, 0.0f, 0.0f, false);
  }
  return hardtanh_kernel_impl(self, Scalar(0.0), Scalar(6.0));
}

Tensor& relu6_out_kernel(const Tensor& self, Tensor& out) {
  return write_elem_out(out, relu6_kernel_impl(self));
}

Tensor log_sigmoid_kernel_impl(const Tensor& self) {
  if (self.dtype() == DType::Bool) {
    TP_THROW(TypeError, "log_sigmoid is not supported for bool tensors");
  }
  return dispatch_unary_ext_float(9u, self);
}

Tensor log_sigmoid_backward_kernel_impl(const Tensor& grad_output,
                                        const Tensor& self) {
  return dispatch_act_bwd_ext(0u, grad_output, self);
}

Tensor& log_sigmoid_backward_grad_input_kernel(const Tensor& grad_output,
                                               const Tensor& self,
                                               const Tensor& buffer,
                                               Tensor& grad_input) {
  (void)buffer;
  return write_elem_out(grad_input,
                        log_sigmoid_backward_kernel_impl(grad_output, self));
}

Tensor threshold_kernel_impl(const Tensor& self, const Scalar& threshold,
                             const Scalar& value) {
  if (is_metal_elem_float(self.dtype())) {
    return dispatch_unary_ext_float(10u, self,
                                    static_cast<float>(threshold.toDouble()),
                                    static_cast<float>(value.toDouble()), 0.0f,
                                    false);
  }
  ElemNoGradGuard ng;
  Tensor mask = le_scalar_kernel(self, threshold);
  Tensor val_t = scalarToTensor(value, self.dtype(), self.device());
  return whereOp(mask, val_t, self);
}

float round_param_to_dtype(double v, DType dt) {
  if (dt == DType::BFloat16) {
    return static_cast<float>(BFloat16(static_cast<float>(v)));
  }
  if (dt == DType::Float16) {
    return static_cast<float>(Half(static_cast<float>(v)));
  }
  return static_cast<float>(v);
}

Tensor hardshrink_kernel_impl(const Tensor& self, const Scalar& lambd) {
  if (!is_metal_elem_float(self.dtype())) {
    TP_THROW(NotImplementedError, "hardshrink not implemented for '",
             toString(self.dtype()), "'");
  }
  return dispatch_unary_ext_float(
      11u, self, round_param_to_dtype(lambd.toDouble(), self.dtype()), 0.0f,
      0.0f, false);
}

Tensor softshrink_kernel_impl(const Tensor& self, const Scalar& lambd) {
  if (!is_metal_elem_float(self.dtype())) {
    TP_THROW(NotImplementedError, "softshrink not implemented for '",
             toString(self.dtype()), "'");
  }
  return dispatch_unary_ext_float(
      12u, self, round_param_to_dtype(lambd.toDouble(), self.dtype()), 0.0f,
      0.0f, false);
}

Tensor hardshrink_backward_kernel_impl(const Tensor& grad_output,
                                       const Tensor& self,
                                       const Scalar& lambd) {
  if (!is_metal_elem_float(self.dtype())) {
    TP_THROW(NotImplementedError, "hardshrink_backward not implemented for '",
             toString(self.dtype()), "'");
  }
  return dispatch_act_bwd_ext(
      1u, grad_output, self,
      round_param_to_dtype(lambd.toDouble(), self.dtype()));
}

Tensor softshrink_backward_kernel_impl(const Tensor& grad_output,
                                       const Tensor& self,
                                       const Scalar& lambd) {
  if (!is_metal_elem_float(self.dtype())) {
    TP_THROW(NotImplementedError, "softshrink_backward not implemented for '",
             toString(self.dtype()), "'");
  }
  return dispatch_act_bwd_ext(
      1u, grad_output, self,
      round_param_to_dtype(lambd.toDouble(), self.dtype()));
}

Tensor logit_kernel_impl(const Tensor& self,
                         const std::optional<Scalar>& eps) {
  const float eps_f =
      eps.has_value() ? static_cast<float>(eps->toDouble()) : -1.0f;
  return dispatch_unary_ext_float(13u, self, eps_f, 0.0f, 0.0f, true);
}

Tensor logit_backward_kernel_impl(const Tensor& grad_output, const Tensor& self,
                                  const std::optional<Scalar>& eps) {
  const float eps_f =
      eps.has_value() ? round_param_to_dtype(eps->toDouble(), self.dtype())
                      : -1.0f;
  return dispatch_act_bwd_ext(2u, grad_output, self, eps_f);
}

Tensor nan_to_num_kernel_impl(const Tensor& self, const Scalar& nan,
                              const std::optional<Scalar>& posinf,
                              const std::optional<Scalar>& neginf) {
  if (!is_metal_elem_float(self.dtype())) {
    return self.clone();
  }
  float default_pos = std::numeric_limits<float>::max();
  float default_neg = std::numeric_limits<float>::lowest();
  if (self.dtype() == DType::Float16) {
    default_pos = 65504.0f;
    default_neg = -65504.0f;
  } else if (self.dtype() == DType::BFloat16) {
    default_pos = 3.38953139e38f;
    default_neg = -3.38953139e38f;
  }
  const float nan_f = static_cast<float>(nan.toDouble());
  const float pos_f =
      posinf.has_value() ? static_cast<float>(posinf->toDouble()) : default_pos;
  const float neg_f =
      neginf.has_value() ? static_cast<float>(neginf->toDouble()) : default_neg;
  return dispatch_unary_ext_float(14u, self, nan_f, pos_f, neg_f, false);
}

Tensor glu_kernel_impl(const Tensor& self, int64_t dim) {
  TP_THROW_IF(self.dim() == 0, RuntimeError,
              "glu does not support 0-dimensional tensors");
  int64_t d = dim < 0 ? dim + self.dim() : dim;
  TP_THROW_IF(d < 0 || d >= self.dim(), IndexError, "Dimension out of range");
  const int64_t nIn = self.size(d);
  if (nIn % 2 != 0) {
    TP_THROW(RuntimeError, "Halving dimension must be even, but dimension ", d,
             " is size ", nIn);
  }
  const int64_t half = nIn / 2;
  ElemNoGradGuard ng;
  Tensor first = self.slice(d, 0, half);
  Tensor second = self.slice(d, half, nIn);
  return first * sigmoid_kernel(second);
}

Tensor glu_backward_kernel_impl(const Tensor& grad_output, const Tensor& self,
                                int64_t dim) {
  TP_THROW_IF(self.dim() == 0, RuntimeError,
              "glu does not support 0-dimensional tensors");
  int64_t d = dim < 0 ? dim + self.dim() : dim;
  TP_THROW_IF(d < 0 || d >= self.dim(), IndexError, "Dimension out of range");
  const int64_t nIn = self.size(d);
  if (nIn % 2 != 0) {
    TP_THROW(RuntimeError, "Halving dimension must be even, but dimension ", d,
             " is size ", nIn);
  }
  const int64_t half = nIn / 2;
  ElemNoGradGuard ng;
  Tensor first = self.slice(d, 0, half);
  Tensor second = self.slice(d, half, nIn);
  Tensor sig = sigmoid_kernel(second);
  Tensor grad_first = grad_output * sig;
  Tensor one_t = scalarToTensor(Scalar(1.0), sig.dtype(), sig.device());
  Tensor one_minus_sig = one_t - sig;
  Tensor grad_second = grad_output * first * sig * one_minus_sig;
  return Tensor::cat({grad_first, grad_second}, d);
}

Tensor isclose_kernel_impl(const Tensor& self, const Tensor& other, double rtol,
                           double atol, bool equal_nan) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, "isclose: tensors must be on MPS device");
  }
  if (self.dtype() != other.dtype()) {
    TP_THROW(RuntimeError, toString(self.dtype()), " did not match ",
             toString(other.dtype()));
  }
  TP_THROW_IF(rtol < 0.0, RuntimeError,
              "rtol must be greater than or equal to zero, but got ", rtol);
  TP_THROW_IF(atol < 0.0, RuntimeError,
              "atol must be greater than or equal to zero, but got ", atol);
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(self.shape()),
      static_cast<std::vector<int64_t>>(other.shape()));
  Tensor a_c = (static_cast<std::vector<int64_t>>(self.shape()) == out_shape)
                   ? materializeForGraph(self)
                   : materializeForGraph(self.expand(out_shape));
  Tensor b_c = (static_cast<std::vector<int64_t>>(other.shape()) == out_shape)
                   ? materializeForGraph(other)
                   : materializeForGraph(other.expand(out_shape));
  const int64_t numel = a_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, DType::Bool, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "isclose: tensor exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "dense_isclose_" + scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    TP_THROW(NotImplementedError, "isclose not supported for dtype ",
             toString(self.dtype()));
  }
  Tensor out = emptyMPS(out_shape, DType::Bool, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  HostIsCloseParams params{static_cast<uint32_t>(numel),
                           static_cast<float>(rtol), static_cast<float>(atol),
                           equal_nan ? 1u : 0u};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:a_buf offset:0 atIndex:1];
      [encoder setBuffer:b_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor where_scalar_kernel(const Tensor& condition, const Scalar& self,
                           const Scalar& other) {
  DType dt = DType::Int64;
  if (self.isFloatingPoint() || other.isFloatingPoint()) {
    dt = DType::Float32;
  } else if (self.isBoolean() && other.isBoolean()) {
    dt = DType::Bool;
  }
  Tensor s_t = scalarToTensor(self, dt, condition.device());
  Tensor o_t = scalarToTensor(other, dt, condition.device());
  return whereOp(condition, s_t, o_t);
}

Tensor where_scalar_self_kernel(const Tensor& condition, const Scalar& self,
                                const Tensor& other) {
  const DType dt = mps_clamp_scalar_dtype(result_type(self, other.dtype()));
  Tensor s_t = scalarToTensor(self, dt, other.device());
  return whereOp(condition, s_t, other);
}

Tensor where_scalar_other_kernel(const Tensor& condition, const Tensor& self,
                                 const Scalar& other) {
  const DType dt = mps_clamp_scalar_dtype(result_type(other, self.dtype()));
  Tensor o_t = scalarToTensor(other, dt, self.device());
  return whereOp(condition, self, o_t);
}

Tensor clamp_min_tensor_kernel(const Tensor& self, const Tensor& min_t) {
  if (self.dtype() == DType::Bool && min_t.dtype() == DType::Bool) {
    return dispatch_bitwise_binary_metal("bitwise_or", self, min_t);
  }
  return dispatch_elem_binary_ext(8u, 7u, self, min_t, "clamp_min");
}

Tensor clamp_max_tensor_kernel(const Tensor& self, const Tensor& max_t) {
  if (self.dtype() == DType::Bool && max_t.dtype() == DType::Bool) {
    return dispatch_bitwise_binary_metal("bitwise_and", self, max_t);
  }
  return dispatch_elem_binary_ext(9u, 8u, self, max_t, "clamp_max");
}

// Bitwise scalar-first, shift, and out variants.
void check_bitwise_scalar_mps(const Scalar& s, const char* op) {
  if (!s.isBoolean() && !s.isIntegral()) {
    TP_THROW(TypeError, op,
             ": only integral and boolean scalar operands are supported");
  }
}

Tensor bitwise_and_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
  check_bitwise_scalar_mps(self, "bitwise_and");
  const DType dt = result_type(self, other.dtype());
  Tensor s_t = scalarToTensor(self, dt, other.device());
  return dispatch_bitwise_binary_metal("bitwise_and", s_t, other);
}

Tensor bitwise_or_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
  check_bitwise_scalar_mps(self, "bitwise_or");
  const DType dt = result_type(self, other.dtype());
  Tensor s_t = scalarToTensor(self, dt, other.device());
  return dispatch_bitwise_binary_metal("bitwise_or", s_t, other);
}

Tensor bitwise_xor_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
  check_bitwise_scalar_mps(self, "bitwise_xor");
  const DType dt = result_type(self, other.dtype());
  Tensor s_t = scalarToTensor(self, dt, other.device());
  return dispatch_bitwise_binary_metal("bitwise_xor", s_t, other);
}

Tensor& bitwise_and_tensor_out_kernel(const Tensor& a, const Tensor& b, Tensor& out) {
  return write_elem_out(out, bitwise_and_kernel(a, b));
}
Tensor& bitwise_or_tensor_out_kernel(const Tensor& a, const Tensor& b, Tensor& out) {
  return write_elem_out(out, bitwise_or_kernel(a, b));
}
Tensor& bitwise_xor_tensor_out_kernel(const Tensor& a, const Tensor& b, Tensor& out) {
  return write_elem_out(out, bitwise_xor_kernel(a, b));
}
Tensor& bitwise_and_scalar_out_kernel(const Tensor& a, const Scalar& b, Tensor& out) {
  return write_elem_out(out, bitwise_and_scalar_kernel(a, b));
}
Tensor& bitwise_or_scalar_out_kernel(const Tensor& a, const Scalar& b, Tensor& out) {
  return write_elem_out(out, bitwise_or_scalar_kernel(a, b));
}
Tensor& bitwise_xor_scalar_out_kernel(const Tensor& a, const Scalar& b, Tensor& out) {
  return write_elem_out(out, bitwise_xor_scalar_kernel(a, b));
}

Tensor bitwise_left_shift_tensor_kernel(const Tensor& a, const Tensor& b) {
  return dispatch_bitwise_shift_metal(0u, a, b, "bitwise_left_shift");
}
Tensor bitwise_right_shift_tensor_kernel(const Tensor& a, const Tensor& b) {
  return dispatch_bitwise_shift_metal(1u, a, b, "bitwise_right_shift");
}

Tensor bitwise_left_shift_scalar_kernel(const Tensor& a, const Scalar& b) {
  check_bitwise_scalar_mps(b, "bitwise_left_shift");
  const DType dt = result_type(b, a.dtype());
  Tensor b_t = scalarToTensor(b, dt, a.device());
  return dispatch_bitwise_shift_metal(0u, a.dtype() == dt ? a : a.to(dt), b_t,
                                      "bitwise_left_shift");
}

Tensor bitwise_right_shift_scalar_kernel(const Tensor& a, const Scalar& b) {
  check_bitwise_scalar_mps(b, "bitwise_right_shift");
  const DType dt = result_type(b, a.dtype());
  Tensor b_t = scalarToTensor(b, dt, a.device());
  return dispatch_bitwise_shift_metal(1u, a.dtype() == dt ? a : a.to(dt), b_t,
                                      "bitwise_right_shift");
}

Tensor bitwise_left_shift_scalar_tensor_kernel(const Scalar& self,
                                               const Tensor& other) {
  check_bitwise_scalar_mps(self, "bitwise_left_shift");
  const DType dt = result_type(self, other.dtype());
  Tensor s_t = scalarToTensor(self, dt, other.device());
  return dispatch_bitwise_shift_metal(0u, s_t,
                                      other.dtype() == dt ? other : other.to(dt),
                                      "bitwise_left_shift");
}

Tensor bitwise_right_shift_scalar_tensor_kernel(const Scalar& self,
                                                const Tensor& other) {
  check_bitwise_scalar_mps(self, "bitwise_right_shift");
  const DType dt = result_type(self, other.dtype());
  Tensor s_t = scalarToTensor(self, dt, other.device());
  return dispatch_bitwise_shift_metal(1u, s_t,
                                      other.dtype() == dt ? other : other.to(dt),
                                      "bitwise_right_shift");
}

Tensor& bitwise_left_shift_tensor_out_kernel(const Tensor& a, const Tensor& b,
                                             Tensor& out) {
  return write_elem_out(out, bitwise_left_shift_tensor_kernel(a, b));
}
Tensor& bitwise_right_shift_tensor_out_kernel(const Tensor& a, const Tensor& b,
                                              Tensor& out) {
  return write_elem_out(out, bitwise_right_shift_tensor_kernel(a, b));
}
Tensor& bitwise_left_shift_scalar_out_kernel(const Tensor& a, const Scalar& b,
                                             Tensor& out) {
  return write_elem_out(out, bitwise_left_shift_scalar_kernel(a, b));
}
Tensor& bitwise_right_shift_scalar_out_kernel(const Tensor& a, const Scalar& b,
                                              Tensor& out) {
  return write_elem_out(out, bitwise_right_shift_scalar_kernel(a, b));
}

// In-place unary & activation wrappers (all native MPS, no autograd leak).
#define DEFINE_MPS_UNARY_INPLACE(NAME, FWD_FN) \
  Tensor& NAME##_inplace_kernel(Tensor& self) { \
    ElemNoGradGuard ng;                         \
    Tensor r = FWD_FN(self);                    \
    self.copy_(r);                              \
    return self;                                \
  }

DEFINE_MPS_UNARY_INPLACE(abs, abs_kernel)
Tensor& neg_inplace_kernel(Tensor& self) {
  ElemNoGradGuard ng;
  if (isComplexType(self.dtype()) && !self.unsafeGetTensorImpl()->is_conj()) {
    namespace ops = tensorplay::tpx::ops;
    Tensor vr = ops::view_as_real(self);
    vr.copy_(neg_kernel(vr));
    return self;
  }
  Tensor r = neg_kernel(self);
  self.copy_(r);
  return self;
}
DEFINE_MPS_UNARY_INPLACE(square, square_kernel)
DEFINE_MPS_UNARY_INPLACE(sign, sign_kernel)
DEFINE_MPS_UNARY_INPLACE(exp, exp_kernel)
DEFINE_MPS_UNARY_INPLACE(expm1, expm1_kernel)
DEFINE_MPS_UNARY_INPLACE(exp2, exp2_kernel)
DEFINE_MPS_UNARY_INPLACE(log, log_kernel)
DEFINE_MPS_UNARY_INPLACE(log10, log10_kernel)
DEFINE_MPS_UNARY_INPLACE(log2, log2_kernel)
DEFINE_MPS_UNARY_INPLACE(log1p, log1p_kernel)
DEFINE_MPS_UNARY_INPLACE(sqrt, sqrt_kernel)
DEFINE_MPS_UNARY_INPLACE(rsqrt, rsqrt_kernel)
DEFINE_MPS_UNARY_INPLACE(reciprocal, reciprocal_kernel)
DEFINE_MPS_UNARY_INPLACE(sin, sin_kernel)
DEFINE_MPS_UNARY_INPLACE(cos, cos_kernel)
DEFINE_MPS_UNARY_INPLACE(tan, tan_kernel)
DEFINE_MPS_UNARY_INPLACE(asin, asin_kernel)
DEFINE_MPS_UNARY_INPLACE(acos, acos_kernel)
DEFINE_MPS_UNARY_INPLACE(atan, atan_kernel)
DEFINE_MPS_UNARY_INPLACE(sinh, sinh_kernel)
DEFINE_MPS_UNARY_INPLACE(cosh, cosh_kernel)
DEFINE_MPS_UNARY_INPLACE(tanh, tanh_kernel)
DEFINE_MPS_UNARY_INPLACE(asinh, asinh_kernel)
DEFINE_MPS_UNARY_INPLACE(acosh, acosh_kernel)
DEFINE_MPS_UNARY_INPLACE(atanh, atanh_kernel)
DEFINE_MPS_UNARY_INPLACE(erf, erf_kernel)
DEFINE_MPS_UNARY_INPLACE(erfc, erfc_kernel)
DEFINE_MPS_UNARY_INPLACE(erfinv, erfinv_kernel)
DEFINE_MPS_UNARY_INPLACE(lgamma, lgamma_kernel)
DEFINE_MPS_UNARY_INPLACE(sinc, sinc_kernel)
DEFINE_MPS_UNARY_INPLACE(i0, i0_kernel)
DEFINE_MPS_UNARY_INPLACE(deg2rad, deg2rad_kernel)
DEFINE_MPS_UNARY_INPLACE(rad2deg, rad2deg_kernel)
DEFINE_MPS_UNARY_INPLACE(floor, floor_kernel)
DEFINE_MPS_UNARY_INPLACE(ceil, ceil_kernel)
DEFINE_MPS_UNARY_INPLACE(round, round_kernel)
DEFINE_MPS_UNARY_INPLACE(trunc, trunc_kernel)
DEFINE_MPS_UNARY_INPLACE(frac, frac_kernel)
DEFINE_MPS_UNARY_INPLACE(sigmoid, sigmoid_kernel)
DEFINE_MPS_UNARY_INPLACE(silu, silu_kernel)
DEFINE_MPS_UNARY_INPLACE(hardsigmoid, hardsigmoid_kernel_impl)
DEFINE_MPS_UNARY_INPLACE(hardswish, hardswish_kernel_impl)
DEFINE_MPS_UNARY_INPLACE(mish, mish_kernel_impl)
DEFINE_MPS_UNARY_INPLACE(selu, selu_kernel_impl)
DEFINE_MPS_UNARY_INPLACE(relu6, relu6_kernel_impl)

#undef DEFINE_MPS_UNARY_INPLACE

Tensor& gelu_inplace_kernel(Tensor& self, const std::string& approximate) {
  ElemNoGradGuard ng;
  Tensor r = gelu_kernel(self, approximate);
  self.copy_(r);
  return self;
}

Tensor& hardtanh_inplace_kernel(Tensor& self, const Scalar& min_val,
                                const Scalar& max_val) {
  ElemNoGradGuard ng;
  Tensor r = hardtanh_kernel_impl(self, min_val, max_val);
  self.copy_(r);
  return self;
}

Tensor& leaky_relu_inplace_kernel(Tensor& self, const Scalar& negative_slope) {
  ElemNoGradGuard ng;
  Tensor r = leaky_relu_kernel_impl(self, negative_slope);
  self.copy_(r);
  return self;
}

Tensor& elu_inplace_kernel(Tensor& self, const Scalar& alpha,
                           const Scalar& scale, const Scalar& input_scale) {
  ElemNoGradGuard ng;
  Tensor r = elu_kernel_impl(self, alpha, scale, input_scale);
  self.copy_(r);
  return self;
}

Tensor& threshold_inplace_kernel(Tensor& self, const Scalar& threshold,
                                 const Scalar& value) {
  ElemNoGradGuard ng;
  Tensor r = threshold_kernel_impl(self, threshold, value);
  self.copy_(r);
  return self;
}

Tensor& logit_inplace_kernel(Tensor& self, const std::optional<Scalar>& eps) {
  ElemNoGradGuard ng;
  Tensor r = logit_kernel_impl(self, eps);
  self.copy_(r);
  return self;
}

Tensor& nan_to_num_inplace_kernel(Tensor& self, const Scalar& nan,
                                  const std::optional<Scalar>& posinf,
                                  const std::optional<Scalar>& neginf) {
  ElemNoGradGuard ng;
  if (!is_metal_elem_float(self.dtype())) {
    return self;
  }
  Tensor r = nan_to_num_kernel_impl(self, nan, posinf, neginf);
  self.copy_(r);
  return self;
}

// ---------------------------------------------------------------------------
// Special unary math (21 ops), native frexp, forward-mode unary AD (9 ops),
// and SNN surrogate/LIF kernels (5 ops)
// ---------------------------------------------------------------------------

struct HostSpecialUnaryParams {
  uint32_t numel;
  uint32_t op_id;
  int32_t order;
  uint32_t pad;
};

struct HostForwardUnaryParams {
  uint32_t numel;
  uint32_t op_id;
};

struct HostSnnSurrogateParams {
  uint32_t numel;
  int32_t surrogate;
  int32_t n_terms;
  uint32_t pad0;
  float alpha;
  float beta;
  float w;
  float c;
  float T_period;
  float pad1;
};

struct HostSnnStepFwdParams {
  uint32_t numel;
  uint32_t decay_n;
  uint32_t threshold_n;
  uint32_t v_reset_n;
  uint32_t has_reset;
  uint32_t pad0;
};

struct HostSnnStepBwdParams {
  uint32_t numel;
  uint32_t decay_n;
  uint32_t threshold_n;
  uint32_t v_reset_n;
  uint32_t has_reset;
  uint32_t detach_reset;
  int32_t surrogate;
  float alpha;
};

struct HostSnnSeqFwdParams {
  uint32_t T_steps;
  uint32_t M;
  uint32_t decay_n;
  uint32_t threshold_n;
  uint32_t v_reset_n;
  uint32_t has_reset;
};

struct HostSnnSeqBwdParams {
  uint32_t T_steps;
  uint32_t M;
  uint32_t decay_n;
  uint32_t threshold_n;
  uint32_t v_reset_n;
  uint32_t has_reset;
  uint32_t has_grad_v_seq;
  uint32_t detach_reset;
  int32_t surrogate;
  float alpha;
};

Tensor dispatch_special_unary_mps(const Tensor& self, uint32_t op_id,
                                  int32_t order, const char* op_name) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": tensor must be on MPS device");
  }
  DType out_dt = is_metal_elem_float(self.dtype()) ? self.dtype() : DType::Float32;
  Tensor src_t = (self.dtype() == out_dt) ? self : self.to(out_dt);
  const auto shape = static_cast<std::vector<int64_t>>(src_t.shape());
  const int64_t numel = src_t.numel();
  if (numel == 0) {
    return emptyMPS(shape, out_dt, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, op_name, ": exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "special_unary_dense_" + scalarToMetalTypeString(out_dt));
  if (!pso) {
    TP_THROW(NotImplementedError, op_name, ": Metal kernel missing for ",
             toString(out_dt));
  }
  Tensor src_c = materializeForGraph(src_t);
  Tensor out = emptyMPS(shape, out_dt, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> src_buf = mtlBufferOf(src_c);
  HostSpecialUnaryParams params{static_cast<uint32_t>(numel), op_id, order, 0u};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:src_buf offset:0 atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

#define DEFINE_MPS_SPECIAL_UNARY(NAME, OP_ID)                          \
  Tensor NAME##_mps_kernel(const Tensor& self) {                       \
    return dispatch_special_unary_mps(self, OP_ID, 0, #NAME);          \
  }

DEFINE_MPS_SPECIAL_UNARY(airy_ai, 0u)
DEFINE_MPS_SPECIAL_UNARY(bessel_j0, 1u)
DEFINE_MPS_SPECIAL_UNARY(bessel_j1, 2u)
DEFINE_MPS_SPECIAL_UNARY(bessel_y0, 3u)
DEFINE_MPS_SPECIAL_UNARY(bessel_y1, 4u)
DEFINE_MPS_SPECIAL_UNARY(spherical_bessel_j0, 5u)
DEFINE_MPS_SPECIAL_UNARY(modified_bessel_i0, 6u)
DEFINE_MPS_SPECIAL_UNARY(i0e, 7u)
DEFINE_MPS_SPECIAL_UNARY(i1, 8u)
DEFINE_MPS_SPECIAL_UNARY(modified_bessel_i1, 9u)
DEFINE_MPS_SPECIAL_UNARY(i1e, 10u)
DEFINE_MPS_SPECIAL_UNARY(modified_bessel_k0, 11u)
DEFINE_MPS_SPECIAL_UNARY(modified_bessel_k1, 12u)
DEFINE_MPS_SPECIAL_UNARY(scaled_modified_bessel_k0, 13u)
DEFINE_MPS_SPECIAL_UNARY(scaled_modified_bessel_k1, 14u)
DEFINE_MPS_SPECIAL_UNARY(erfcx, 15u)
DEFINE_MPS_SPECIAL_UNARY(ndtr, 16u)
DEFINE_MPS_SPECIAL_UNARY(ndtri, 17u)
DEFINE_MPS_SPECIAL_UNARY(log_ndtr, 18u)
DEFINE_MPS_SPECIAL_UNARY(entr, 19u)
#undef DEFINE_MPS_SPECIAL_UNARY

Tensor polygamma_mps_kernel(int64_t n, const Tensor& self) {
  if (n < 0) {
    TP_THROW(RuntimeError, "polygamma(n, x) does not support negative n");
  }
  if (n > std::numeric_limits<int32_t>::max()) {
    TP_THROW(RuntimeError, "polygamma order is too large: ", n);
  }
  return dispatch_special_unary_mps(self, 20u, static_cast<int32_t>(n),
                                    "polygamma");
}

Tensor& polygamma_out_mps_kernel(int64_t n, const Tensor& self, Tensor& out) {
  return write_elem_out(out, polygamma_mps_kernel(n, self));
}

std::tuple<Tensor, Tensor> frexp_mps_kernel(const Tensor& self) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "frexp: tensor must be on MPS device");
  }
  if (!isFloatingType(self.dtype())) {
    TP_THROW(RuntimeError, "frexp(): only supports floating-point dtypes");
  }
  const DType dt = self.dtype();
  if (!is_metal_elem_float(dt)) {
    TP_THROW(NotImplementedError, "frexp on MPS does not support ", toString(dt));
  }
  const auto shape = static_cast<std::vector<int64_t>>(self.shape());
  Tensor mantissa = emptyMPS(shape, dt, self.device());
  Tensor exponent = emptyMPS(shape, DType::Int32, self.device());
  const int64_t numel = self.numel();
  if (numel == 0) {
    return {mantissa, exponent};
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "frexp: exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso =
      get_cached_elem_pso("frexp_dense_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "frexp kernel missing for ", toString(dt));
  }
  Tensor src_c = materializeForGraph(self);
  id<MTLBuffer> mant_buf = mtlBufferOf(mantissa);
  id<MTLBuffer> exp_buf = mtlBufferOf(exponent);
  id<MTLBuffer> src_buf = mtlBufferOf(src_c);
  const uint32_t n = static_cast<uint32_t>(numel);
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:mant_buf offset:0 atIndex:0];
      [encoder setBuffer:exp_buf offset:0 atIndex:1];
      [encoder setBuffer:src_buf offset:0 atIndex:2];
      [encoder setBytes:&n length:sizeof(n) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return {mantissa, exponent};
}

std::tuple<Tensor, Tensor> frexp_out_mps_kernel(const Tensor& self,
                                                Tensor& mantissa,
                                                Tensor& exponent) {
  auto res = frexp_mps_kernel(self);
  write_elem_out(mantissa, std::get<0>(res));
  write_elem_out(exponent, std::get<1>(res));
  return {mantissa, exponent};
}

// Forward-mode dual-number unary AD ops.
std::tuple<Tensor, Tensor> dispatch_forward_unary_mps(const Tensor& primal,
                                                      const Tensor& tangent,
                                                      uint32_t op_id,
                                                      const char* op_name) {
  if (!primal.device().is_mps() || !tangent.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": tensors must be on MPS device");
  }
  const DType dt = primal.dtype();
  if (!is_metal_elem_float(dt)) {
    TP_THROW(TypeError,
             std::string(op_name) +
                 ": forward-mode AD kernels require Float32/Float16/BFloat16 on MPS");
  }
  if (tangent.shape() != primal.shape()) {
    TP_THROW(RuntimeError,
             "forward AD: tangent must match the primal tensor's shape");
  }
  const auto shape = static_cast<std::vector<int64_t>>(primal.shape());
  Tensor r = emptyMPS(shape, dt, primal.device());
  Tensor dr = emptyMPS(shape, dt, primal.device());
  const int64_t numel = primal.numel();
  if (numel == 0) {
    return {r, dr};
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, op_name, ": exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "forward_unary_dense_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, op_name, ": Metal kernel missing for ",
             toString(dt));
  }
  Tensor a_c = materializeForGraph(primal);
  Tensor da_t = (tangent.dtype() == dt) ? tangent : tangent.to(dt);
  Tensor da_c = materializeForGraph(da_t);
  id<MTLBuffer> r_buf = mtlBufferOf(r);
  id<MTLBuffer> dr_buf = mtlBufferOf(dr);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> da_buf = mtlBufferOf(da_c);
  HostForwardUnaryParams params{static_cast<uint32_t>(numel), op_id};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:r_buf offset:0 atIndex:0];
      [encoder setBuffer:dr_buf offset:0 atIndex:1];
      [encoder setBuffer:a_buf offset:0 atIndex:2];
      [encoder setBuffer:da_buf offset:0 atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return {r, dr};
}

#define DEFINE_MPS_FORWARD_UNARY(NAME, OP_ID)                                  \
  std::tuple<Tensor, Tensor> NAME##_mps_kernel(const Tensor& a,                \
                                               const Tensor& da) {             \
    return dispatch_forward_unary_mps(a, da, OP_ID, #NAME);                    \
  }

DEFINE_MPS_FORWARD_UNARY(forward_neg, 0u)
DEFINE_MPS_FORWARD_UNARY(forward_exp, 1u)
DEFINE_MPS_FORWARD_UNARY(forward_log, 2u)
DEFINE_MPS_FORWARD_UNARY(forward_sin, 3u)
DEFINE_MPS_FORWARD_UNARY(forward_cos, 4u)
DEFINE_MPS_FORWARD_UNARY(forward_sqrt, 5u)
DEFINE_MPS_FORWARD_UNARY(forward_tanh, 6u)
DEFINE_MPS_FORWARD_UNARY(forward_sigmoid, 7u)
DEFINE_MPS_FORWARD_UNARY(forward_relu, 8u)
#undef DEFINE_MPS_FORWARD_UNARY

// SNN surrogate gradient & LIF step / sequence forward & backward kernels.
Tensor snn_sum_to_shape_mps(const Tensor& grad_full, const Tensor& target) {
  namespace ops = tensorplay::tpx::ops;
  const auto gs = static_cast<std::vector<int64_t>>(grad_full.shape());
  const auto ts = static_cast<std::vector<int64_t>>(target.shape());
  if (gs == ts) {
    return grad_full;
  }
  if (target.numel() == 1) {
    return ops::view(ops::sum(grad_full), ts);
  }
  const int64_t offset =
      static_cast<int64_t>(gs.size()) - static_cast<int64_t>(ts.size());
  std::vector<int64_t> dims;
  for (int64_t i = 0; i < static_cast<int64_t>(gs.size()); ++i) {
    const int64_t t = (i < offset) ? 1 : ts[static_cast<size_t>(i - offset)];
    if (t == 1 && gs[static_cast<size_t>(i)] != 1) {
      dims.push_back(i);
    }
  }
  if (dims.empty()) {
    return ops::view(grad_full, ts);
  }
  return ops::view(ops::sum(grad_full, dims, /*keepdim=*/true), ts);
}

Tensor snn_surrogate_grad_mps_kernel(const Tensor& x, int64_t surrogate,
                                     double alpha, double beta, double w,
                                     double c, int64_t n_terms,
                                     double T_period) {
  if (!x.device().is_mps()) {
    TP_THROW(RuntimeError, "snn_surrogate_grad: tensor must be on MPS device");
  }
  const DType dt = x.dtype();
  TP_CHECK(isFloatingType(dt),
           "snn_surrogate_grad: x must be a floating point tensor");
  TP_CHECK(is_metal_elem_float(dt), "snn_surrogate_grad: unsupported MPS dtype");
  TP_CHECK(surrogate >= 0 && surrogate <= 14,
           "snn_surrogate_grad: surrogate must be in [0, 14]");
  const auto shape = static_cast<std::vector<int64_t>>(x.shape());
  Tensor out = emptyMPS(shape, dt, x.device());
  const int64_t numel = x.numel();
  if (numel == 0) {
    return out;
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError,
             "snn_surrogate_grad: exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "snn_surrogate_grad_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "snn_surrogate_grad kernel missing for ",
             toString(dt));
  }
  Tensor x_c = materializeForGraph(x);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> x_buf = mtlBufferOf(x_c);
  HostSnnSurrogateParams params{
      static_cast<uint32_t>(numel), static_cast<int32_t>(surrogate),
      static_cast<int32_t>(n_terms), 0u,
      static_cast<float>(alpha),     static_cast<float>(beta),
      static_cast<float>(w),         static_cast<float>(c),
      static_cast<float>(T_period),  0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:x_buf offset:0 atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

std::tuple<Tensor, Tensor> snn_lif_step_mps_kernel(
    const Tensor& input, const Tensor& v, const Tensor& decay,
    const Tensor& threshold, const std::optional<Tensor>& v_reset,
    int64_t surrogate, double /*alpha*/, bool /*detach_reset*/) {
  TP_CHECK(input.device() == v.device(),
           "snn_lif_step: input and v must be on the same device");
  TP_CHECK(decay.device() == input.device(),
           "snn_lif_step: decay must be on the same device as input");
  TP_CHECK(threshold.device() == input.device(),
           "snn_lif_step: threshold must be on the same device as input");
  TP_CHECK(input.dtype() == v.dtype(),
           "snn_lif_step: input and v must have the same dtype");
  TP_CHECK(input.shape() == v.shape(),
           "snn_lif_step: input and v must have the same shape");
  const DType dt = input.dtype();
  TP_CHECK(isFloatingType(dt),
           "snn_lif_step: input must be a floating point tensor");
  TP_CHECK(is_metal_elem_float(dt), "snn_lif_step: unsupported MPS dtype");
  TP_CHECK(surrogate >= 0 && surrogate <= 9,
           "snn_lif_step: surrogate must be in [0, 9]");

  const auto sizes = static_cast<std::vector<int64_t>>(input.shape());
  Tensor spike = emptyMPS(sizes, dt, input.device());
  Tensor v_new = emptyMPS(sizes, dt, input.device());
  const int64_t n = input.numel();
  if (n == 0) {
    return {spike, v_new};
  }
  if (n > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "snn_lif_step: exceeds 32-bit element limit on MPS");
  }
  const bool has_reset = v_reset.has_value();
  Tensor input_c = materializeForGraph(input);
  Tensor v_c = materializeForGraph(v);
  Tensor decay_c = materializeForGraph(
      decay.numel() == 1 ? decay.to(dt) : decay.to(dt).expand(sizes));
  Tensor threshold_c = materializeForGraph(
      threshold.numel() == 1 ? threshold.to(dt)
                             : threshold.to(dt).expand(sizes));
  Tensor v_reset_c = has_reset
                         ? materializeForGraph(v_reset->to(dt).expand(sizes))
                         : input_c;
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "snn_lif_step_fwd_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "snn_lif_step_fwd kernel missing for ",
             toString(dt));
  }
  id<MTLBuffer> spk_buf = mtlBufferOf(spike);
  id<MTLBuffer> vn_buf = mtlBufferOf(v_new);
  id<MTLBuffer> inp_buf = mtlBufferOf(input_c);
  id<MTLBuffer> v_buf = mtlBufferOf(v_c);
  id<MTLBuffer> dc_buf = mtlBufferOf(decay_c);
  id<MTLBuffer> th_buf = mtlBufferOf(threshold_c);
  id<MTLBuffer> vr_buf = mtlBufferOf(v_reset_c);
  HostSnnStepFwdParams params{
      static_cast<uint32_t>(n),
      static_cast<uint32_t>(decay_c.numel()),
      static_cast<uint32_t>(threshold_c.numel()),
      has_reset ? static_cast<uint32_t>(v_reset_c.numel()) : 0u,
      has_reset ? 1u : 0u,
      0u};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((n + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:spk_buf offset:0 atIndex:0];
      [encoder setBuffer:vn_buf offset:0 atIndex:1];
      [encoder setBuffer:inp_buf offset:0 atIndex:2];
      [encoder setBuffer:v_buf offset:0 atIndex:3];
      [encoder setBuffer:dc_buf offset:0 atIndex:4];
      [encoder setBuffer:th_buf offset:0 atIndex:5];
      [encoder setBuffer:vr_buf offset:0 atIndex:6];
      [encoder setBytes:&params length:sizeof(params) atIndex:7];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return {spike, v_new};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
snn_lif_step_backward_mps_kernel(
    const Tensor& grad_spike, const Tensor& grad_v, const Tensor& input,
    const Tensor& v, const Tensor& decay, const Tensor& threshold,
    const Tensor& spike, const Tensor& v_new,
    const std::optional<Tensor>& v_reset, int64_t surrogate, double alpha,
    bool detach_reset) {
  (void)v_new;
  TP_CHECK(input.device() == v.device(),
           "snn_lif_step_backward: input and v must be on the same device");
  TP_CHECK(decay.device() == input.device(),
           "snn_lif_step_backward: decay must be on the same device as input");
  TP_CHECK(
      threshold.device() == input.device(),
      "snn_lif_step_backward: threshold must be on the same device as input");
  TP_CHECK(
      grad_spike.device() == input.device(),
      "snn_lif_step_backward: grad_spike must be on the same device as input");
  TP_CHECK(grad_v.device() == input.device(),
           "snn_lif_step_backward: grad_v must be on the same device as input");
  TP_CHECK(input.dtype() == v.dtype(),
           "snn_lif_step_backward: input and v must have the same dtype");
  TP_CHECK(input.shape() == v.shape(),
           "snn_lif_step_backward: input and v must have the same shape");
  const DType dt = input.dtype();
  TP_CHECK(isFloatingType(dt),
           "snn_lif_step_backward: input must be a floating point tensor");
  TP_CHECK(is_metal_elem_float(dt),
           "snn_lif_step_backward: unsupported MPS dtype");
  TP_CHECK(surrogate >= 0 && surrogate <= 9,
           "snn_lif_step_backward: surrogate must be in [0, 9]");

  const auto sizes = static_cast<std::vector<int64_t>>(input.shape());
  const bool has_reset = v_reset.has_value();
  Tensor grad_input = emptyMPS(sizes, dt, input.device());
  Tensor grad_v_init = emptyMPS(sizes, dt, input.device());
  Tensor grad_decay_full = emptyMPS(sizes, dt, input.device());
  Tensor grad_threshold_full = emptyMPS(sizes, dt, input.device());
  Tensor grad_v_reset_full = emptyMPS(sizes, dt, input.device());
  const int64_t n = input.numel();
  if (n > 0) {
    if (n > std::numeric_limits<uint32_t>::max()) {
      TP_THROW(RuntimeError,
               "snn_lif_step_backward: exceeds 32-bit element limit on MPS");
    }
    Tensor grad_spike_c = materializeForGraph(grad_spike.to(dt));
    Tensor grad_v_c = materializeForGraph(grad_v.to(dt));
    Tensor input_c = materializeForGraph(input);
    Tensor v_c = materializeForGraph(v);
    Tensor spike_c = materializeForGraph(spike.to(dt));
    Tensor decay_c = materializeForGraph(
        decay.numel() == 1 ? decay.to(dt) : decay.to(dt).expand(sizes));
    Tensor threshold_c = materializeForGraph(
        threshold.numel() == 1 ? threshold.to(dt)
                               : threshold.to(dt).expand(sizes));
    Tensor v_reset_c = has_reset
                           ? materializeForGraph(v_reset->to(dt).expand(sizes))
                           : input_c;
    id<MTLComputePipelineState> pso = get_cached_elem_pso(
        "snn_lif_step_bwd_" + scalarToMetalTypeString(dt));
    if (!pso) {
      TP_THROW(NotImplementedError, "snn_lif_step_bwd kernel missing for ",
               toString(dt));
    }
    id<MTLBuffer> gi_buf = mtlBufferOf(grad_input);
    id<MTLBuffer> gvi_buf = mtlBufferOf(grad_v_init);
    id<MTLBuffer> gdc_buf = mtlBufferOf(grad_decay_full);
    id<MTLBuffer> gth_buf = mtlBufferOf(grad_threshold_full);
    id<MTLBuffer> gvr_buf = mtlBufferOf(grad_v_reset_full);
    id<MTLBuffer> gs_buf = mtlBufferOf(grad_spike_c);
    id<MTLBuffer> gv_buf = mtlBufferOf(grad_v_c);
    id<MTLBuffer> inp_buf = mtlBufferOf(input_c);
    id<MTLBuffer> v_buf = mtlBufferOf(v_c);
    id<MTLBuffer> dc_buf = mtlBufferOf(decay_c);
    id<MTLBuffer> th_buf = mtlBufferOf(threshold_c);
    id<MTLBuffer> spk_buf = mtlBufferOf(spike_c);
    id<MTLBuffer> vr_buf = mtlBufferOf(v_reset_c);
    HostSnnStepBwdParams params{
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(decay_c.numel()),
        static_cast<uint32_t>(threshold_c.numel()),
        has_reset ? static_cast<uint32_t>(v_reset_c.numel()) : 0u,
        has_reset ? 1u : 0u,
        detach_reset ? 1u : 0u,
        static_cast<int32_t>(surrogate),
        static_cast<float>(alpha)};
    const uint32_t ilp = p10::metal::ILP_PER_THREAD;
    const uint32_t threads = static_cast<uint32_t>((n + ilp - 1) / ilp);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:gi_buf offset:0 atIndex:0];
        [encoder setBuffer:gvi_buf offset:0 atIndex:1];
        [encoder setBuffer:gdc_buf offset:0 atIndex:2];
        [encoder setBuffer:gth_buf offset:0 atIndex:3];
        [encoder setBuffer:gvr_buf offset:0 atIndex:4];
        [encoder setBuffer:gs_buf offset:0 atIndex:5];
        [encoder setBuffer:gv_buf offset:0 atIndex:6];
        [encoder setBuffer:inp_buf offset:0 atIndex:7];
        [encoder setBuffer:v_buf offset:0 atIndex:8];
        [encoder setBuffer:dc_buf offset:0 atIndex:9];
        [encoder setBuffer:th_buf offset:0 atIndex:10];
        [encoder setBuffer:spk_buf offset:0 atIndex:11];
        [encoder setBuffer:vr_buf offset:0 atIndex:12];
        [encoder setBytes:&params length:sizeof(params) atIndex:13];
        mtl_dispatch1DJob(encoder, pso, threads);
      }
    });
  }
  const Tensor grad_decay = snn_sum_to_shape_mps(grad_decay_full, decay);
  const Tensor grad_threshold =
      snn_sum_to_shape_mps(grad_threshold_full, threshold);
  const Tensor grad_v_reset =
      has_reset ? snn_sum_to_shape_mps(grad_v_reset_full, *v_reset)
                : emptyMPS({}, dt, input.device());
  return {grad_input, grad_v_init, grad_decay, grad_threshold, grad_v_reset};
}

std::tuple<Tensor, Tensor, Tensor> snn_lif_seq_mps_kernel(
    const Tensor& input, const Tensor& v_init, const Tensor& decay,
    const Tensor& threshold, const std::optional<Tensor>& v_reset,
    int64_t surrogate, double /*alpha*/, bool /*detach_reset*/) {
  TP_CHECK(input.dim() >= 2,
           "snn_lif_seq: input must have at least 2 dims [T, B, ...]");
  const auto input_sizes = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t T_steps = input_sizes[0];
  std::vector<int64_t> v_target(input_sizes.begin() + 1, input_sizes.end());
  TP_CHECK(v_init.dim() <= static_cast<int64_t>(v_target.size()),
           "snn_lif_seq: v_init has more dims than input[1:]");
  TP_CHECK(decay.dim() <= static_cast<int64_t>(v_target.size()),
           "snn_lif_seq: decay has more dims than input[1:]");
  TP_CHECK(threshold.dim() <= static_cast<int64_t>(v_target.size()),
           "snn_lif_seq: threshold has more dims than input[1:]");
  TP_CHECK(input.device() == v_init.device(),
           "snn_lif_seq: input and v_init must be on the same device");
  TP_CHECK(decay.device() == input.device(),
           "snn_lif_seq: decay must be on the same device as input");
  TP_CHECK(threshold.device() == input.device(),
           "snn_lif_seq: threshold must be on the same device as input");
  const DType dt = input.dtype();
  TP_CHECK(isFloatingType(dt),
           "snn_lif_seq: input must be a floating point tensor");
  TP_CHECK(is_metal_elem_float(dt), "snn_lif_seq: unsupported MPS dtype");
  TP_CHECK(surrogate >= 0 && surrogate <= 9,
           "snn_lif_seq: surrogate must be in [0, 9]");

  Tensor spikes = emptyMPS(input_sizes, dt, input.device());
  Tensor v_final = emptyMPS(v_target, dt, input.device());
  Tensor v_seq = emptyMPS(input_sizes, dt, input.device());
  const int64_t M = v_final.numel();
  const int64_t n = input.numel();
  if (n == 0) {
    if (M > 0) {
      Tensor v_init_c = materializeForGraph(v_init.to(dt).expand(v_target));
      v_final.copy_(v_init_c);
    }
    return {spikes, v_final, v_seq};
  }
  if (n > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "snn_lif_seq: exceeds 32-bit element limit on MPS");
  }
  const bool has_reset = v_reset.has_value();
  Tensor input_c = materializeForGraph(input);
  Tensor v_init_c = materializeForGraph(v_init.to(dt).expand(v_target));
  Tensor decay_c = materializeForGraph(
      decay.numel() == 1 ? decay.to(dt) : decay.to(dt).expand(v_target));
  Tensor threshold_c = materializeForGraph(
      threshold.numel() == 1 ? threshold.to(dt)
                             : threshold.to(dt).expand(v_target));
  Tensor v_reset_c = has_reset
                         ? materializeForGraph(v_reset->to(dt).expand(v_target))
                         : v_init_c;
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "snn_lif_seq_fwd_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "snn_lif_seq_fwd kernel missing for ",
             toString(dt));
  }
  id<MTLBuffer> spk_buf = mtlBufferOf(spikes);
  id<MTLBuffer> vf_buf = mtlBufferOf(v_final);
  id<MTLBuffer> vs_buf = mtlBufferOf(v_seq);
  id<MTLBuffer> inp_buf = mtlBufferOf(input_c);
  id<MTLBuffer> vi_buf = mtlBufferOf(v_init_c);
  id<MTLBuffer> dc_buf = mtlBufferOf(decay_c);
  id<MTLBuffer> th_buf = mtlBufferOf(threshold_c);
  id<MTLBuffer> vr_buf = mtlBufferOf(v_reset_c);
  HostSnnSeqFwdParams params{
      static_cast<uint32_t>(T_steps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(decay_c.numel()),
      static_cast<uint32_t>(threshold_c.numel()),
      has_reset ? static_cast<uint32_t>(v_reset_c.numel()) : 0u,
      has_reset ? 1u : 0u};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:spk_buf offset:0 atIndex:0];
      [encoder setBuffer:vf_buf offset:0 atIndex:1];
      [encoder setBuffer:vs_buf offset:0 atIndex:2];
      [encoder setBuffer:inp_buf offset:0 atIndex:3];
      [encoder setBuffer:vi_buf offset:0 atIndex:4];
      [encoder setBuffer:dc_buf offset:0 atIndex:5];
      [encoder setBuffer:th_buf offset:0 atIndex:6];
      [encoder setBuffer:vr_buf offset:0 atIndex:7];
      [encoder setBytes:&params length:sizeof(params) atIndex:8];
      mtl_dispatch1DJob(encoder, pso, static_cast<uint32_t>(M));
    }
  });
  return {spikes, v_final, v_seq};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
snn_lif_seq_backward_mps_kernel(
    const Tensor& grad_spikes, const Tensor& grad_v_final,
    const std::optional<Tensor>& grad_v_seq, const Tensor& input,
    const Tensor& v_init, const Tensor& decay, const Tensor& threshold,
    const Tensor& spikes, const Tensor& v_final,
    const std::optional<Tensor>& v_reset, int64_t surrogate, double alpha,
    bool detach_reset) {
  (void)v_final;
  TP_CHECK(input.dim() >= 2,
           "snn_lif_seq_backward: input must have at least 2 dims");
  const auto input_sizes = static_cast<std::vector<int64_t>>(input.shape());
  const int64_t T_steps = input_sizes[0];
  std::vector<int64_t> v_target(input_sizes.begin() + 1, input_sizes.end());
  TP_CHECK(grad_spikes.device() == input.device(),
           "snn_lif_seq_backward: grad_spikes must be on the same device");
  TP_CHECK(grad_v_final.device() == input.device(),
           "snn_lif_seq_backward: grad_v_final must be on the same device");
  const DType dt = input.dtype();
  TP_CHECK(isFloatingType(dt),
           "snn_lif_seq_backward: input must be a floating point tensor");
  TP_CHECK(is_metal_elem_float(dt),
           "snn_lif_seq_backward: unsupported MPS dtype");
  TP_CHECK(surrogate >= 0 && surrogate <= 9,
           "snn_lif_seq_backward: surrogate must be in [0, 9]");

  const bool has_reset = v_reset.has_value();
  Tensor grad_input = emptyMPS(input_sizes, dt, input.device());
  Tensor grad_v_init = emptyMPS(v_target, dt, input.device());
  Tensor grad_decay_full = emptyMPS(v_target, dt, input.device());
  Tensor grad_threshold_full = emptyMPS(v_target, dt, input.device());
  Tensor grad_v_reset_full = emptyMPS(v_target, dt, input.device());
  const int64_t M = grad_v_init.numel();
  if (M == 0) {
    Tensor gvi = snn_sum_to_shape_mps(grad_v_init, v_init);
    Tensor gdc = snn_sum_to_shape_mps(grad_decay_full, decay);
    Tensor gth = snn_sum_to_shape_mps(grad_threshold_full, threshold);
    Tensor gvr = has_reset ? snn_sum_to_shape_mps(grad_v_reset_full, *v_reset)
                           : emptyMPS({}, dt, input.device());
    return {grad_input, gvi, gdc, gth, gvr};
  }
  if (T_steps == 0) {
    Tensor gvf_c = materializeForGraph(grad_v_final.to(dt).expand(v_target));
    grad_v_init.copy_(gvf_c);
    fill_kernel(grad_decay_full, Scalar(0.0));
    fill_kernel(grad_threshold_full, Scalar(0.0));
    fill_kernel(grad_v_reset_full, Scalar(0.0));
    Tensor gvi = snn_sum_to_shape_mps(grad_v_init, v_init);
    Tensor gdc = snn_sum_to_shape_mps(grad_decay_full, decay);
    Tensor gth = snn_sum_to_shape_mps(grad_threshold_full, threshold);
    Tensor gvr = has_reset ? snn_sum_to_shape_mps(grad_v_reset_full, *v_reset)
                           : emptyMPS({}, dt, input.device());
    return {grad_input, gvi, gdc, gth, gvr};
  }
  if (input.numel() > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError,
             "snn_lif_seq_backward: exceeds 32-bit element limit on MPS");
  }
  const bool has_gvs = grad_v_seq.has_value();
  Tensor input_c = materializeForGraph(input);
  Tensor grad_spikes_c = materializeForGraph(grad_spikes.to(dt));
  Tensor grad_v_final_c =
      materializeForGraph(grad_v_final.to(dt).expand(v_target));
  Tensor grad_v_seq_c =
      has_gvs ? materializeForGraph(grad_v_seq->to(dt).expand(input_sizes))
              : input_c;
  Tensor v_init_c = materializeForGraph(v_init.to(dt).expand(v_target));
  Tensor spike_c = materializeForGraph(spikes.to(dt));
  Tensor decay_c = materializeForGraph(
      decay.numel() == 1 ? decay.to(dt) : decay.to(dt).expand(v_target));
  Tensor threshold_c = materializeForGraph(
      threshold.numel() == 1 ? threshold.to(dt)
                             : threshold.to(dt).expand(v_target));
  Tensor v_reset_c = has_reset
                         ? materializeForGraph(v_reset->to(dt).expand(v_target))
                         : v_init_c;
  Tensor v_buf = emptyMPS(input_sizes, DType::Float32, input.device());
  id<MTLComputePipelineState> pso = get_cached_elem_pso(
      "snn_lif_seq_bwd_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "snn_lif_seq_bwd kernel missing for ",
             toString(dt));
  }
  id<MTLBuffer> gi_buf = mtlBufferOf(grad_input);
  id<MTLBuffer> gvi_buf = mtlBufferOf(grad_v_init);
  id<MTLBuffer> gdc_buf = mtlBufferOf(grad_decay_full);
  id<MTLBuffer> gth_buf = mtlBufferOf(grad_threshold_full);
  id<MTLBuffer> gvr_buf = mtlBufferOf(grad_v_reset_full);
  id<MTLBuffer> vb_buf = mtlBufferOf(v_buf);
  id<MTLBuffer> gs_buf = mtlBufferOf(grad_spikes_c);
  id<MTLBuffer> gvf_buf = mtlBufferOf(grad_v_final_c);
  id<MTLBuffer> gvs_buf = mtlBufferOf(grad_v_seq_c);
  id<MTLBuffer> inp_buf = mtlBufferOf(input_c);
  id<MTLBuffer> vi_buf = mtlBufferOf(v_init_c);
  id<MTLBuffer> dc_buf = mtlBufferOf(decay_c);
  id<MTLBuffer> th_buf = mtlBufferOf(threshold_c);
  id<MTLBuffer> spk_buf = mtlBufferOf(spike_c);
  id<MTLBuffer> vr_buf = mtlBufferOf(v_reset_c);
  HostSnnSeqBwdParams params{
      static_cast<uint32_t>(T_steps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(decay_c.numel()),
      static_cast<uint32_t>(threshold_c.numel()),
      has_reset ? static_cast<uint32_t>(v_reset_c.numel()) : 0u,
      has_reset ? 1u : 0u,
      has_gvs ? 1u : 0u,
      detach_reset ? 1u : 0u,
      static_cast<int32_t>(surrogate),
      static_cast<float>(alpha)};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:gi_buf offset:0 atIndex:0];
      [encoder setBuffer:gvi_buf offset:0 atIndex:1];
      [encoder setBuffer:gdc_buf offset:0 atIndex:2];
      [encoder setBuffer:gth_buf offset:0 atIndex:3];
      [encoder setBuffer:gvr_buf offset:0 atIndex:4];
      [encoder setBuffer:vb_buf offset:0 atIndex:5];
      [encoder setBuffer:gs_buf offset:0 atIndex:6];
      [encoder setBuffer:gvf_buf offset:0 atIndex:7];
      [encoder setBuffer:gvs_buf offset:0 atIndex:8];
      [encoder setBuffer:inp_buf offset:0 atIndex:9];
      [encoder setBuffer:vi_buf offset:0 atIndex:10];
      [encoder setBuffer:dc_buf offset:0 atIndex:11];
      [encoder setBuffer:th_buf offset:0 atIndex:12];
      [encoder setBuffer:spk_buf offset:0 atIndex:13];
      [encoder setBuffer:vr_buf offset:0 atIndex:14];
      [encoder setBytes:&params length:sizeof(params) atIndex:15];
      mtl_dispatch1DJob(encoder, pso, static_cast<uint32_t>(M));
    }
  });

  const Tensor grad_v_init_out = snn_sum_to_shape_mps(grad_v_init, v_init);
  const Tensor grad_decay = snn_sum_to_shape_mps(grad_decay_full, decay);
  const Tensor grad_threshold =
      snn_sum_to_shape_mps(grad_threshold_full, threshold);
  const Tensor grad_v_reset =
      has_reset ? snn_sum_to_shape_mps(grad_v_reset_full, *v_reset)
                : emptyMPS({}, dt, input.device());
  return {grad_input, grad_v_init_out, grad_decay, grad_threshold,
          grad_v_reset};
}

TENSORPLAY_LIBRARY_IMPL(MPS, ElementwiseKernels) {
  m.impl("abs", abs_kernel);
  m.impl("abs_", abs_inplace_kernel);
  m.impl("neg", neg_kernel);
  m.impl("neg_", neg_inplace_kernel);
  m.impl("square", square_kernel);
  m.impl("square_", square_inplace_kernel);
  m.impl("sign", sign_kernel);
  m.impl("sign_", sign_inplace_kernel);
  m.impl("exp", exp_kernel);
  m.impl("exp_", exp_inplace_kernel);
  m.impl("expm1", expm1_kernel);
  m.impl("expm1_", expm1_inplace_kernel);
  m.impl("exp2", exp2_kernel);
  m.impl("exp2_", exp2_inplace_kernel);
  m.impl("log", log_kernel);
  m.impl("log_", log_inplace_kernel);
  m.impl("log10", log10_kernel);
  m.impl("log10_", log10_inplace_kernel);
  m.impl("log2", log2_kernel);
  m.impl("log2_", log2_inplace_kernel);
  m.impl("log1p", log1p_kernel);
  m.impl("log1p_", log1p_inplace_kernel);
  m.impl("sqrt", sqrt_kernel);
  m.impl("sqrt_", sqrt_inplace_kernel);
  m.impl("rsqrt", rsqrt_kernel);
  m.impl("rsqrt_", rsqrt_inplace_kernel);
  m.impl("reciprocal", reciprocal_kernel);
  m.impl("reciprocal_", reciprocal_inplace_kernel);
  m.impl("sin", sin_kernel);
  m.impl("sin_", sin_inplace_kernel);
  m.impl("cos", cos_kernel);
  m.impl("cos_", cos_inplace_kernel);
  m.impl("tan", tan_kernel);
  m.impl("tan_", tan_inplace_kernel);
  m.impl("sec", sec_kernel);
  m.impl("csc", csc_kernel);
  m.impl("cot", cot_kernel);
  m.impl("asin", asin_kernel);
  m.impl("asin_", asin_inplace_kernel);
  m.impl("arcsin", asin_kernel);
  m.impl("arcsin_", asin_inplace_kernel);
  m.impl("acos", acos_kernel);
  m.impl("acos_", acos_inplace_kernel);
  m.impl("arccos", acos_kernel);
  m.impl("arccos_", acos_inplace_kernel);
  m.impl("atan", atan_kernel);
  m.impl("atan_", atan_inplace_kernel);
  m.impl("arctan", atan_kernel);
  m.impl("arctan_", atan_inplace_kernel);
  m.impl("sinh", sinh_kernel);
  m.impl("sinh_", sinh_inplace_kernel);
  m.impl("cosh", cosh_kernel);
  m.impl("cosh_", cosh_inplace_kernel);
  m.impl("tanh", tanh_kernel);
  m.impl("tanh_", tanh_inplace_kernel);
  m.impl("asinh", asinh_kernel);
  m.impl("asinh_", asinh_inplace_kernel);
  m.impl("arcsinh", asinh_kernel);
  m.impl("arcsinh_", asinh_inplace_kernel);
  m.impl("acosh", acosh_kernel);
  m.impl("acosh_", acosh_inplace_kernel);
  m.impl("arccosh", acosh_kernel);
  m.impl("arccosh_", acosh_inplace_kernel);
  m.impl("atanh", atanh_kernel);
  m.impl("atanh_", atanh_inplace_kernel);
  m.impl("arctanh", atanh_kernel);
  m.impl("arctanh_", atanh_inplace_kernel);
  m.impl("erf", erf_kernel);
  m.impl("erf_", erf_inplace_kernel);
  m.impl("erfc", erfc_kernel);
  m.impl("erfc_", erfc_inplace_kernel);
  m.impl("erfinv", erfinv_kernel);
  m.impl("erfinv_", erfinv_inplace_kernel);
  m.impl("lgamma", lgamma_kernel);
  m.impl("lgamma_", lgamma_inplace_kernel);
  m.impl("digamma", digamma_kernel);
  m.impl("sinc", sinc_kernel);
  m.impl("sinc_", sinc_inplace_kernel);
  m.impl("i0", i0_kernel);
  m.impl("i0_", i0_inplace_kernel);
  m.impl("deg2rad", deg2rad_kernel);
  m.impl("deg2rad_", deg2rad_inplace_kernel);
  m.impl("rad2deg", rad2deg_kernel);
  m.impl("rad2deg_", rad2deg_inplace_kernel);
  m.impl("logit", logit_kernel_impl);
  m.impl("logit_", logit_inplace_kernel);
  m.impl("logit_backward", logit_backward_kernel_impl);
  m.impl("nan_to_num", nan_to_num_kernel_impl);
  m.impl("nan_to_num_", nan_to_num_inplace_kernel);
  m.impl("floor", floor_kernel);
  m.impl("floor_", floor_inplace_kernel);
  m.impl("ceil", ceil_kernel);
  m.impl("ceil_", ceil_inplace_kernel);
  m.impl("round", round_kernel);
  m.impl("round_", round_inplace_kernel);
  m.impl("trunc", trunc_kernel);
  m.impl("trunc_", trunc_inplace_kernel);
  m.impl("frac", frac_kernel);
  m.impl("frac_", frac_inplace_kernel);

  m.impl("bitwise_not", bitwise_not_kernel);
  m.impl("bitwise_not_", bitwise_not_inplace_kernel);
  m.impl("bitwise_and.Tensor", bitwise_and_kernel);
  m.impl("bitwise_and.Scalar", bitwise_and_scalar_kernel);
  m.impl("bitwise_and.Scalar_Tensor", bitwise_and_scalar_tensor_kernel);
  m.impl("bitwise_and.Tensor_out", bitwise_and_tensor_out_kernel);
  m.impl("bitwise_and.Scalar_out", bitwise_and_scalar_out_kernel);
  m.impl("bitwise_and_.Tensor", bitwise_and_inplace_kernel);
  m.impl("bitwise_and_.Scalar", bitwise_and_scalar_inplace_kernel);
  m.impl("bitwise_or.Tensor", bitwise_or_kernel);
  m.impl("bitwise_or.Scalar", bitwise_or_scalar_kernel);
  m.impl("bitwise_or.Scalar_Tensor", bitwise_or_scalar_tensor_kernel);
  m.impl("bitwise_or.Tensor_out", bitwise_or_tensor_out_kernel);
  m.impl("bitwise_or.Scalar_out", bitwise_or_scalar_out_kernel);
  m.impl("bitwise_or_.Tensor", bitwise_or_inplace_kernel);
  m.impl("bitwise_or_.Scalar", bitwise_or_scalar_inplace_kernel);
  m.impl("bitwise_xor.Tensor", bitwise_xor_kernel);
  m.impl("bitwise_xor.Scalar", bitwise_xor_scalar_kernel);
  m.impl("bitwise_xor.Scalar_Tensor", bitwise_xor_scalar_tensor_kernel);
  m.impl("bitwise_xor.Tensor_out", bitwise_xor_tensor_out_kernel);
  m.impl("bitwise_xor.Scalar_out", bitwise_xor_scalar_out_kernel);
  m.impl("bitwise_xor_.Tensor", bitwise_xor_inplace_kernel);
  m.impl("bitwise_xor_.Scalar", bitwise_xor_scalar_inplace_kernel);
  m.impl("bitwise_left_shift.Tensor", bitwise_left_shift_tensor_kernel);
  m.impl("bitwise_left_shift.Tensor_Scalar", bitwise_left_shift_scalar_kernel);
  m.impl("bitwise_left_shift.Scalar_Tensor", bitwise_left_shift_scalar_tensor_kernel);
  m.impl("bitwise_left_shift.Tensor_out", bitwise_left_shift_tensor_out_kernel);
  m.impl("bitwise_left_shift.Tensor_Scalar_out", bitwise_left_shift_scalar_out_kernel);
  m.impl("bitwise_right_shift.Tensor", bitwise_right_shift_tensor_kernel);
  m.impl("bitwise_right_shift.Tensor_Scalar", bitwise_right_shift_scalar_kernel);
  m.impl("bitwise_right_shift.Scalar_Tensor", bitwise_right_shift_scalar_tensor_kernel);
  m.impl("bitwise_right_shift.Tensor_out", bitwise_right_shift_tensor_out_kernel);
  m.impl("bitwise_right_shift.Tensor_Scalar_out", bitwise_right_shift_scalar_out_kernel);
  m.impl("logical_not", logical_not_kernel);
  m.impl("logical_and", logical_and_kernel);
  m.impl("logical_or", logical_or_kernel);
  m.impl("logical_xor", logical_xor_kernel);
  m.impl("logical_not_", logical_not_inplace_kernel);
  m.impl("logical_and_", logical_and_inplace_kernel);
  m.impl("logical_or_", logical_or_inplace_kernel);
  m.impl("logical_xor_", logical_xor_inplace_kernel);
  m.impl("isfinite", isfinite_kernel);
  m.impl("isnan", isnan_kernel);
  m.impl("isinf", isinf_kernel);
  m.impl("isposinf", isposinf_kernel);
  m.impl("isneginf", isneginf_kernel);
  m.impl("signbit", signbit_kernel);

  m.impl("sigmoid", sigmoid_kernel);
  m.impl("sigmoid_", sigmoid_inplace_kernel);
  m.impl("sigmoid_backward", sigmoid_backward_kernel);
  m.impl("tanh_backward", tanh_backward_kernel);
  m.impl("relu", relu_kernel);
  m.impl("relu_", relu_inplace_kernel);
  m.impl("relu6", relu6_kernel_impl);
  m.impl("relu6_", relu6_inplace_kernel);
  m.impl("relu6.out", relu6_out_kernel);
  m.impl("threshold", threshold_kernel_impl);
  m.impl("threshold_", threshold_inplace_kernel);
  m.impl("threshold_backward", threshold_backward_kernel);
  m.impl("gelu", gelu_kernel);
  m.impl("gelu_", gelu_inplace_kernel);
  m.impl("gelu_backward", gelu_backward_kernel);
  m.impl("silu", silu_kernel);
  m.impl("silu_", silu_inplace_kernel);
  m.impl("swish", silu_kernel);
  m.impl("silu_backward", silu_backward_kernel);
  m.impl("hardtanh", hardtanh_kernel_impl);
  m.impl("hardtanh_", hardtanh_inplace_kernel);
  m.impl("hardtanh_backward", hardtanh_backward_kernel);
  m.impl("hardsigmoid", hardsigmoid_kernel_impl);
  m.impl("hardsigmoid_", hardsigmoid_inplace_kernel);
  m.impl("hardsigmoid_backward", hardsigmoid_backward_kernel);
  m.impl("hardswish", hardswish_kernel_impl);
  m.impl("hardswish_", hardswish_inplace_kernel);
  m.impl("hardswish_backward", hardswish_backward_kernel);
  m.impl("leaky_relu", leaky_relu_kernel_impl);
  m.impl("leaky_relu_", leaky_relu_inplace_kernel);
  m.impl("leaky_relu_backward", leaky_relu_backward_kernel);
  m.impl("elu", elu_kernel_impl);
  m.impl("elu_", elu_inplace_kernel);
  m.impl("elu_backward", elu_backward_kernel);
  m.impl("selu", selu_kernel_impl);
  m.impl("selu_", selu_inplace_kernel);
  m.impl("selu.out", selu_out_kernel);
  m.impl("mish", mish_kernel_impl);
  m.impl("mish_", mish_inplace_kernel);
  m.impl("mish_backward", mish_backward_kernel);
  m.impl("tanhshrink", tanhshrink_kernel_impl);
  m.impl("softplus", softplus_kernel_impl);
  m.impl("softplus_backward", softplus_backward_kernel);
  m.impl("hardshrink", hardshrink_kernel_impl);
  m.impl("hardshrink_backward", hardshrink_backward_kernel_impl);
  m.impl("softshrink", softshrink_kernel_impl);
  m.impl("softshrink_backward", softshrink_backward_kernel_impl);
  m.impl("log_sigmoid", log_sigmoid_kernel_impl);
  m.impl("log_sigmoid_backward", log_sigmoid_backward_kernel_impl);
  m.impl("log_sigmoid_backward.grad_input",
         log_sigmoid_backward_grad_input_kernel);
  m.impl("glu", glu_kernel_impl);
  m.impl("glu_backward", glu_backward_kernel_impl);

  m.impl("eq.Tensor", eq_tensor_kernel);
  m.impl("eq.Scalar", eq_scalar_kernel);
  m.impl("ne.Tensor", ne_tensor_kernel);
  m.impl("ne.Scalar", ne_scalar_kernel);
  m.impl("not_equal", ne_tensor_kernel);
  m.impl("lt.Tensor", lt_tensor_kernel);
  m.impl("lt.Scalar", lt_scalar_kernel);
  m.impl("less", lt_tensor_kernel);
  m.impl("le.Tensor", le_tensor_kernel);
  m.impl("le.Scalar", le_scalar_kernel);
  m.impl("less_equal", le_tensor_kernel);
  m.impl("gt.Tensor", gt_tensor_kernel);
  m.impl("gt.Scalar", gt_scalar_kernel);
  m.impl("greater", gt_tensor_kernel);
  m.impl("ge.Tensor", ge_tensor_kernel);
  m.impl("ge.Scalar", ge_scalar_kernel);
  m.impl("greater_equal", ge_tensor_kernel);
  m.impl("isclose", isclose_kernel_impl);

  m.impl("where.self", where_kernel);
  m.impl("where.Scalar", where_scalar_kernel);
  m.impl("where.ScalarSelf", where_scalar_self_kernel);
  m.impl("where.ScalarOther", where_scalar_other_kernel);
  m.impl("clamp", clamp_kernel);
  m.impl("clamp_", clamp__kernel);
  m.impl("clip_", clamp__kernel);
  m.impl("clamp_backward", clamp_backward_kernel);
  m.impl("clamp_min", clamp_min_kernel);
  m.impl("clamp_min.Scalar", clamp_min_kernel);
  m.impl("clamp_min.Tensor", clamp_min_tensor_kernel);
  m.impl("clamp_max", clamp_max_kernel);
  m.impl("clamp_max.Scalar", clamp_max_kernel);
  m.impl("clamp_max.Tensor", clamp_max_tensor_kernel);
  m.impl("clamp_min_", clamp_min__kernel);
  m.impl("clamp_max_", clamp_max__kernel);

  m.impl("softmax", softmax_kernel);
  m.impl("log_softmax", log_softmax_kernel);
  m.impl("_softmax_backward_data", softmax_backward_data_kernel);
  m.impl("_log_softmax_backward_data", log_softmax_backward_data_kernel);

  m.impl("airy_ai", airy_ai_mps_kernel);
  m.impl("bessel_j0", bessel_j0_mps_kernel);
  m.impl("bessel_j1", bessel_j1_mps_kernel);
  m.impl("bessel_y0", bessel_y0_mps_kernel);
  m.impl("bessel_y1", bessel_y1_mps_kernel);
  m.impl("spherical_bessel_j0", spherical_bessel_j0_mps_kernel);
  m.impl("modified_bessel_i0", modified_bessel_i0_mps_kernel);
  m.impl("i0e", i0e_mps_kernel);
  m.impl("i1", i1_mps_kernel);
  m.impl("modified_bessel_i1", modified_bessel_i1_mps_kernel);
  m.impl("i1e", i1e_mps_kernel);
  m.impl("modified_bessel_k0", modified_bessel_k0_mps_kernel);
  m.impl("modified_bessel_k1", modified_bessel_k1_mps_kernel);
  m.impl("scaled_modified_bessel_k0", scaled_modified_bessel_k0_mps_kernel);
  m.impl("scaled_modified_bessel_k1", scaled_modified_bessel_k1_mps_kernel);
  m.impl("erfcx", erfcx_mps_kernel);
  m.impl("ndtr", ndtr_mps_kernel);
  m.impl("ndtri", ndtri_mps_kernel);
  m.impl("log_ndtr", log_ndtr_mps_kernel);
  m.impl("entr", entr_mps_kernel);
  m.impl("polygamma", polygamma_mps_kernel);
  m.impl("polygamma.out", polygamma_out_mps_kernel);
  m.impl("frexp", frexp_mps_kernel);
  m.impl("frexp.Tensor", frexp_mps_kernel);
  m.impl("frexp.Tensor_out", frexp_out_mps_kernel);

  m.impl("forward_neg", forward_neg_mps_kernel);
  m.impl("forward_exp", forward_exp_mps_kernel);
  m.impl("forward_log", forward_log_mps_kernel);
  m.impl("forward_sin", forward_sin_mps_kernel);
  m.impl("forward_cos", forward_cos_mps_kernel);
  m.impl("forward_sqrt", forward_sqrt_mps_kernel);
  m.impl("forward_tanh", forward_tanh_mps_kernel);
  m.impl("forward_sigmoid", forward_sigmoid_mps_kernel);
  m.impl("forward_relu", forward_relu_mps_kernel);

  m.impl("snn_surrogate_grad", snn_surrogate_grad_mps_kernel);
  m.impl("snn_lif_step", snn_lif_step_mps_kernel);
  m.impl("snn_lif_step_backward", snn_lif_step_backward_mps_kernel);
  m.impl("snn_lif_seq", snn_lif_seq_mps_kernel);
  m.impl("snn_lif_seq_backward", snn_lif_seq_backward_mps_kernel);
}

} // namespace mps
} // namespace tensorplay