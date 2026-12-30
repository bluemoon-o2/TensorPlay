#include "Tensor.h"
#include "TensorImpl.h"
#include "Dispatcher.h"
#include "GradMode.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "OperationUtils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/kernels/common.h"

#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace tensorplay {
namespace mps {

// Defined in FactoryKernels.mm.
Tensor& fill_kernel(Tensor& self, const Scalar& value);
// Defined in ElementwiseKernels.mm.
Tensor square_kernel(const Tensor& self);
Tensor sqrt_kernel(const Tensor& self);
Tensor rsqrt_kernel(const Tensor& self);
Tensor reciprocal_kernel(const Tensor& self);

namespace {

// Materializes a Scalar as a 1-element MPS tensor of the promoted dtype so
// the scalar variants of binary ops reuse the tensor path.
Tensor scalarToMPS(const Scalar& s, DType dtype, const Device& device) {
  Tensor t = Tensor({1}, dtype, device);
  fill_kernel(t, s);
  return t;
}

MPSBinaryOpBlock addBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                             MPSGraphTensor* b) {
  return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
};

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

MPSBinaryOpBlock powBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                            MPSGraphTensor* b) {
  return [g powerWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock remainderBlock = ^MPSGraphTensor*(MPSGraph* g,
                                                  MPSGraphTensor* a,
                                                  MPSGraphTensor* b) {
  // Python-style remainder: a - floor(a/b) * b
  MPSGraphTensor* q = [g divisionWithPrimaryTensor:a secondaryTensor:b name:nil];
  MPSGraphTensor* qf = [g floorWithTensor:q name:nil];
  MPSGraphTensor* prod = [g multiplicationWithPrimaryTensor:qf
                                            secondaryTensor:b
                                                       name:nil];
  return [g subtractionWithPrimaryTensor:a secondaryTensor:prod name:nil];
};

MPSBinaryOpBlock fmodBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                             MPSGraphTensor* b) {
  // C-style fmod: a - trunc(a/b) * b
  MPSGraphTensor* q = [g divisionWithPrimaryTensor:a secondaryTensor:b name:nil];
  MPSGraphTensor* qt = [g truncateWithTensor:q name:nil];
  MPSGraphTensor* prod = [g multiplicationWithPrimaryTensor:qt
                                            secondaryTensor:b
                                                       name:nil];
  return [g subtractionWithPrimaryTensor:a secondaryTensor:prod name:nil];
};

MPSBinaryOpBlock maximumBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                                MPSGraphTensor* b) {
  return [g maximumWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock minimumBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                                MPSGraphTensor* b) {
  return [g minimumWithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock atan2Block = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                             MPSGraphTensor* b) {
  return [g atan2WithPrimaryTensor:a secondaryTensor:b name:nil];
};

MPSBinaryOpBlock hypotBlock = ^MPSGraphTensor*(MPSGraph* g, MPSGraphTensor* a,
                                              MPSGraphTensor* b) {
  // Overflow- and underflow-safe hypot(a, b) = hi * sqrt(1 + (lo / hi)^2),
  // handling zero and +/-inf inputs without overflow/underflow or 0/0 NaNs.
  MPSGraphTensor* ax = [g absoluteWithTensor:a name:nil];
  MPSGraphTensor* bx = [g absoluteWithTensor:b name:nil];
  MPSGraphTensor* hi =
      [g maximumWithPrimaryTensor:ax secondaryTensor:bx name:nil];
  MPSGraphTensor* lo =
      [g minimumWithPrimaryTensor:ax secondaryTensor:bx name:nil];
  MPSGraphTensor* zero = [g constantWithScalar:0.0 dataType:a.dataType];
  MPSGraphTensor* one = [g constantWithScalar:1.0 dataType:a.dataType];
  MPSGraphTensor* posInf = [g
      constantWithScalar:static_cast<double>(
                             std::numeric_limits<float>::infinity())
                dataType:a.dataType];
  MPSGraphTensor* isZero =
      [g equalWithPrimaryTensor:hi secondaryTensor:zero name:nil];
  MPSGraphTensor* aInf =
      [g equalWithPrimaryTensor:ax secondaryTensor:posInf name:nil];
  MPSGraphTensor* bInf =
      [g equalWithPrimaryTensor:bx secondaryTensor:posInf name:nil];
  MPSGraphTensor* safeHi = [g selectWithPredicateTensor:isZero
                                    truePredicateTensor:one
                                   falsePredicateTensor:hi
                                                   name:nil];
  MPSGraphTensor* r =
      [g divisionWithPrimaryTensor:lo secondaryTensor:safeHi name:nil];
  MPSGraphTensor* r2 =
      [g multiplicationWithPrimaryTensor:r secondaryTensor:r name:nil];
  MPSGraphTensor* onePlusR2 =
      [g additionWithPrimaryTensor:one secondaryTensor:r2 name:nil];
  MPSGraphTensor* sq = [g squareRootWithTensor:onePlusR2 name:nil];
  MPSGraphTensor* res =
      [g multiplicationWithPrimaryTensor:hi secondaryTensor:sq name:nil];
  res = [g selectWithPredicateTensor:isZero
                 truePredicateTensor:zero
                falsePredicateTensor:res
                                name:nil];
  res = [g selectWithPredicateTensor:aInf
                 truePredicateTensor:posInf
                falsePredicateTensor:res
                                name:nil];
  return [g selectWithPredicateTensor:bInf
                  truePredicateTensor:posInf
                 falsePredicateTensor:res
                                 name:nil];
};

struct HostDenseAlphaParams {
  uint32_t numel;
  float alpha;
};

struct HostBinaryExtParams {
  uint32_t numel;
  uint32_t op_id;
  float p0;
  float p1;
};

struct HostArithActParam4 {
  uint32_t numel;
  uint32_t flag;
  float p0;
  float p1;
  float p2;
  float pad0;
};

struct ArithNoGradGuard {
  bool prev = GradMode::is_enabled();
  ArithNoGradGuard() { GradMode::set_enabled(false); }
  ~ArithNoGradGuard() { GradMode::set_enabled(prev); }
};

Tensor& write_arith_out(Tensor& out, const Tensor& result) {
  ArithNoGradGuard ng;
  if (static_cast<std::vector<int64_t>>(out.shape()) ==
      static_cast<std::vector<int64_t>>(result.shape())) {
    if (isComplexType(out.dtype()) && !out.unsafeGetTensorImpl()->is_conj() &&
        out.dtype() == result.dtype()) {
      namespace ops = tensorplay::tpx::ops;
      Tensor src = result.unsafeGetTensorImpl()->is_conj()
                       ? ops::conj_physical(result)
                       : result;
      ops::view_as_real(out).copy_(ops::view_as_real(src));
    } else {
      out.copy_(result);
    }
  } else {
    Tensor casted = (out.dtype() == result.dtype()) ? result : result.to(out.dtype());
    out.unsafeGetTensorImpl()->copy_metadata_from(*casted.unsafeGetTensorImpl());
  }
  return out;
}

bool is_metal_arith_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

bool is_metal_arith_int(DType dt) {
  return dt == DType::UInt8 || dt == DType::Int8 || dt == DType::Int16 ||
         dt == DType::Int32 || dt == DType::Int64;
}

DType clamp_mps_scalar_dt(DType dt) {
  return (dt == DType::Float64) ? DType::Float32 : dt;
}

id<MTLComputePipelineState> get_cached_arith_pso(const std::string& name) {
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

std::pair<id<MTLBuffer>, NSUInteger> arith_buf_and_offset(const Tensor& t) {
  const NSUInteger off =
      static_cast<NSUInteger>(t.storage_offset()) *
      static_cast<NSUInteger>(t.itemsize());
  void* raw = getMTLBufferFromPointer(t.impl()->storage().data());
  if (!raw && off == 0) {
    raw = getMTLBufferFromPointer(t.data_ptr());
  }
  return {raw ? (__bridge id<MTLBuffer>)raw : nil, off};
}

// Single-dispatch zero-alloc in-place tensor add/sub with arbitrary alpha.
bool try_inplace_add_sub_alpha(Tensor& self, const Tensor& other,
                               const Scalar& alpha, bool is_sub) {
  if (!self.device().is_mps() || !other.device().is_mps() ||
      !is_metal_arith_float(self.dtype()) || other.dtype() != self.dtype() ||
      !self.is_contiguous() || !other.is_contiguous() ||
      self.sizes() != other.sizes() || alpha.isComplex()) {
    return false;
  }
  const int64_t numel = self.numel();
  if (numel == 0) {
    return true;
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  auto s_bo = arith_buf_and_offset(self);
  auto o_bo = arith_buf_and_offset(other);
  id<MTLBuffer> s_buf = s_bo.first;
  NSUInteger s_off = s_bo.second;
  id<MTLBuffer> o_buf = o_bo.first;
  NSUInteger o_off = o_bo.second;
  if (!s_buf || !o_buf) {
    return false;
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      (is_sub ? "inplace_sub_alpha_" : "inplace_add_alpha_") +
      scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    return false;
  }
  HostDenseAlphaParams params{static_cast<uint32_t>(numel),
                              static_cast<float>(alpha.toDouble())};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:s_buf offset:s_off atIndex:0];
      [encoder setBuffer:o_buf offset:o_off atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return true;
}

std::optional<Tensor> try_dense_add_sub_alpha(const Tensor& self,
                                              const Tensor& other,
                                              const Scalar& alpha,
                                              bool is_sub) {
  if (!self.device().is_mps() || !other.device().is_mps() ||
      !is_metal_arith_float(self.dtype()) || other.dtype() != self.dtype() ||
      !self.is_contiguous() || !other.is_contiguous() ||
      self.sizes() != other.sizes() || alpha.isComplex()) {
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
  auto a_bo = arith_buf_and_offset(self);
  auto b_bo = arith_buf_and_offset(other);
  id<MTLBuffer> a_buf = a_bo.first;
  NSUInteger a_off = a_bo.second;
  id<MTLBuffer> b_buf = b_bo.first;
  NSUInteger b_off = b_bo.second;
  if (!a_buf || !b_buf) {
    return std::nullopt;
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      (is_sub ? "dense_sub_alpha_" : "dense_add_alpha_") +
      scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    return std::nullopt;
  }
  Tensor out = emptyMPS(static_cast<std::vector<int64_t>>(self.shape()),
                        self.dtype(), self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  HostDenseAlphaParams params{static_cast<uint32_t>(numel),
                              static_cast<float>(alpha.toDouble())};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:a_buf offset:a_off atIndex:1];
      [encoder setBuffer:b_buf offset:b_off atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

bool try_inplace_mul_div(Tensor& self, const Tensor& other, bool is_div) {
  if (!self.device().is_mps() || !other.device().is_mps() ||
      !is_metal_arith_float(self.dtype()) || other.dtype() != self.dtype() ||
      !self.is_contiguous() || !other.is_contiguous() ||
      self.sizes() != other.sizes()) {
    return false;
  }
  const int64_t numel = self.numel();
  if (numel == 0) {
    return true;
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  auto s_bo = arith_buf_and_offset(self);
  auto o_bo = arith_buf_and_offset(other);
  id<MTLBuffer> s_buf = s_bo.first;
  NSUInteger s_off = s_bo.second;
  id<MTLBuffer> o_buf = o_bo.first;
  NSUInteger o_off = o_bo.second;
  if (!s_buf || !o_buf) {
    return false;
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      (is_div ? "inplace_div_" : "inplace_mul_") +
      scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    return false;
  }
  const uint32_t n = static_cast<uint32_t>(numel);
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:s_buf offset:s_off atIndex:0];
      [encoder setBuffer:o_buf offset:o_off atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return true;
}

bool try_inplace_scalar_op(Tensor& self, const char* op, float rhs) {
  if (!self.device().is_mps() || !is_metal_arith_float(self.dtype()) ||
      !self.is_contiguous()) {
    return false;
  }
  const int64_t numel = self.numel();
  if (numel == 0) {
    return true;
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  auto s_bo = arith_buf_and_offset(self);
  id<MTLBuffer> s_buf = s_bo.first;
  NSUInteger s_off = s_bo.second;
  if (!s_buf) {
    return false;
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      std::string("inplace_") + op + "_scalar_" +
      scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    return false;
  }
  const uint32_t n = static_cast<uint32_t>(numel);
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:s_buf offset:s_off atIndex:0];
      [encoder setBytes:&rhs length:sizeof(rhs) atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return true;
}

// Retry dense/broadcast native Metal shader after materializing offset views
// (e.g. chunk()/split() slices in DiT AdaLN / ViT QKV / RoPE) so they stay on
// the coalesced compute encoder instead of falling back to MPSGraph.
std::optional<Tensor> try_rebased_binary_shader(
    const char* op, const Tensor& self, const Tensor& other,
    const std::optional<Scalar>& alpha = std::nullopt,
    bool allow_unexpanded = false) {
  if (!self.device().is_mps() || !other.device().is_mps() ||
      self.dtype() != other.dtype() ||
      (self.storage_offset() == 0 && other.storage_offset() == 0)) {
    return std::nullopt;
  }
  Tensor a = (self.storage_offset() != 0) ? materializeForGraph(self) : self;
  Tensor b = (other.storage_offset() != 0) ? materializeForGraph(other) : other;
  if (auto r = denseBinaryShader(op, a, b, alpha)) {
    return r;
  }
  return broadcastBinaryShader(op, a, b, alpha, allow_unexpanded);
}

std::optional<Tensor> try_rebased_scalar_shader(
    const char* op, const Tensor& self, const Scalar& other,
    const std::optional<Scalar>& alpha = std::nullopt) {
  if (!self.device().is_mps() ||
      (self.is_contiguous() && self.storage_offset() == 0) ||
      result_type(other, self.dtype()) != self.dtype()) {
    return std::nullopt;
  }
  Tensor a = materializeForGraph(self);
  return denseScalarBinaryShader(op, a, other, alpha);
}

} // namespace

// ---------------------------------------------------------------------------
// ComplexFloat / ComplexHalf arithmetic via zero-copy view_as_real / view_as_complex
// ---------------------------------------------------------------------------

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha);
Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha);
Tensor mul_kernel(const Tensor& self, const Tensor& other);
Tensor div_kernel(const Tensor& self, const Tensor& other);
Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha);
Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other);
Tensor div_scalar_kernel(const Tensor& self, const Scalar& other);

namespace {

DType complex_comp_dtype_mps(DType dt) {
  if (dt == DType::ComplexHalf) {
    return DType::Float16;
  }
  if (dt == DType::ComplexFloat) {
    return DType::Float32;
  }
  TP_THROW(NotImplementedError, "MPS does not support complex dtype ",
           toString(dt));
}

DType promote_complex_dtype_mps(DType a, DType b, bool has_complex_scalar) {
  DType common = promoteTypes(a, b);
  if (has_complex_scalar && !isComplexType(common)) {
    common = (common == DType::Float16) ? DType::ComplexHalf
                                        : DType::ComplexFloat;
  }
  return common;
}

std::pair<double, double> scalar_to_re_im_mps(const Scalar& s) {
  if (s.isComplex()) {
    const auto c = s.to<complex<double>>();
    return {c.real(), c.imag()};
  }
  return {s.toDouble(), 0.0};
}

Tensor resolve_complex_arith_mps(const Tensor& t) {
  if (t.unsafeGetTensorImpl()->is_conj()) {
    return tensorplay::tpx::ops::conj_physical(t);
  }
  return t;
}

struct ComplexSplitRI {
  Tensor re;
  Tensor im;
  bool has_im;
};

ComplexSplitRI split_complex_ri_mps(const Tensor& t, DType comp_dt) {
  namespace ops = tensorplay::tpx::ops;
  if (isComplexType(t.dtype())) {
    Tensor vr = ops::view_as_real(resolve_complex_arith_mps(t));
    Tensor re = ops::select(vr, -1, 0);
    Tensor im = ops::select(vr, -1, 1);
    if (re.dtype() != comp_dt) {
      re = re.to(comp_dt);
      im = im.to(comp_dt);
    }
    return {re, im, true};
  }
  Tensor re = (t.dtype() == comp_dt) ? t : t.to(comp_dt);
  return {re, Tensor(), false};
}

Tensor pack_complex_ri_mps(const Tensor& re, const Tensor& im) {
  namespace ops = tensorplay::tpx::ops;
  const auto sr = static_cast<std::vector<int64_t>>(re.shape());
  const auto si = static_cast<std::vector<int64_t>>(im.shape());
  const auto out_shape = (sr == si) ? sr : broadcast_shapes(sr, si);
  Tensor r_b = (sr == out_shape) ? re : re.expand(out_shape);
  Tensor i_b = (si == out_shape) ? im : im.expand(out_shape);
  return ops::view_as_complex(ops::stack({r_b, i_b}, -1).contiguous());
}

void copy_complex_into_mps(Tensor& dst, const Tensor& src) {
  if (isComplexType(dst.dtype()) && !dst.unsafeGetTensorImpl()->is_conj() &&
      dst.dtype() == src.dtype()) {
    namespace ops = tensorplay::tpx::ops;
    ops::view_as_real(dst).copy_(
        ops::view_as_real(resolve_complex_arith_mps(src)));
  } else {
    dst.copy_(src);
  }
}

Tensor complex_add_sub_mps(const Tensor& self, const Tensor& other,
                           const Scalar& alpha, bool is_sub) {
  namespace ops = tensorplay::tpx::ops;
  const auto al = scalar_to_re_im_mps(alpha);
  const double al_r = is_sub ? -al.first : al.first;
  const double al_i = is_sub ? -al.second : al.second;
  const DType common =
      promote_complex_dtype_mps(self.dtype(), other.dtype(), alpha.isComplex());
  const DType comp_dt = complex_comp_dtype_mps(common);

  // Single-dispatch fast path when both operands share the same complex dtype
  // and alpha is real (common case for autograd gradient accumulation).
  if (self.dtype() == common && other.dtype() == common && al_i == 0.0) {
    Tensor a_vr = ops::view_as_real(resolve_complex_arith_mps(self));
    Tensor b_vr = ops::view_as_real(resolve_complex_arith_mps(other));
    Tensor out_vr = add_kernel(a_vr, b_vr, Scalar(al_r));
    return ops::view_as_complex(out_vr.contiguous());
  }

  ComplexSplitRI a = split_complex_ri_mps(self, comp_dt);
  ComplexSplitRI b = split_complex_ri_mps(other, comp_dt);

  Tensor rhs_re;
  if (al_i != 0.0 && b.has_im) {
    rhs_re = sub_kernel(mul_scalar_kernel(b.re, Scalar(al_r)),
                        mul_scalar_kernel(b.im, Scalar(al_i)), Scalar(1));
  } else if (al_r == 1.0) {
    rhs_re = b.re;
  } else {
    rhs_re = mul_scalar_kernel(b.re, Scalar(al_r));
  }

  Tensor rhs_im;
  bool rhs_has_im = false;
  if (b.has_im && al_i != 0.0) {
    rhs_im = add_kernel(mul_scalar_kernel(b.re, Scalar(al_i)),
                        mul_scalar_kernel(b.im, Scalar(al_r)), Scalar(1));
    rhs_has_im = true;
  } else if (b.has_im) {
    rhs_im = (al_r == 1.0) ? b.im : mul_scalar_kernel(b.im, Scalar(al_r));
    rhs_has_im = true;
  } else if (al_i != 0.0) {
    rhs_im = mul_scalar_kernel(b.re, Scalar(al_i));
    rhs_has_im = true;
  }

  Tensor re_out = add_kernel(a.re, rhs_re, Scalar(1));
  Tensor im_out;
  if (a.has_im && rhs_has_im) {
    im_out = add_kernel(a.im, rhs_im, Scalar(1));
  } else if (a.has_im) {
    im_out = a.im;
  } else if (rhs_has_im) {
    im_out = rhs_im;
  } else {
    im_out = emptyMPS(static_cast<std::vector<int64_t>>(re_out.shape()),
                      comp_dt, self.device());
    fill_kernel(im_out, Scalar(0.0));
  }
  return pack_complex_ri_mps(re_out, im_out);
}

Tensor complex_add_sub_scalar_mps(const Tensor& self, const Scalar& other,
                                  const Scalar& alpha, bool is_sub) {
  const auto o = scalar_to_re_im_mps(other);
  const auto al = scalar_to_re_im_mps(alpha);
  double dr = al.first * o.first - al.second * o.second;
  double di = al.first * o.second + al.second * o.first;
  if (is_sub) {
    dr = -dr;
    di = -di;
  }
  const DType common = promote_complex_dtype_mps(
      self.dtype(), result_type(other, self.dtype()),
      other.isComplex() || alpha.isComplex());
  const DType comp_dt = complex_comp_dtype_mps(common);
  ComplexSplitRI a = split_complex_ri_mps(self, comp_dt);
  Tensor re_out = (dr == 0.0) ? a.re : add_scalar_kernel(a.re, Scalar(dr), Scalar(1));
  Tensor im_out;
  if (a.has_im) {
    im_out = (di == 0.0) ? a.im : add_scalar_kernel(a.im, Scalar(di), Scalar(1));
  } else {
    im_out = emptyMPS(static_cast<std::vector<int64_t>>(re_out.shape()),
                      comp_dt, self.device());
    fill_kernel(im_out, Scalar(di));
  }
  return pack_complex_ri_mps(re_out, im_out);
}

Tensor complex_mul_mps(const Tensor& self, const Tensor& other) {
  namespace ops = tensorplay::tpx::ops;
  const DType common = promoteTypes(self.dtype(), other.dtype());
  const DType comp_dt = complex_comp_dtype_mps(common);
  if (isComplexType(self.dtype()) && !isComplexType(other.dtype())) {
    Tensor a_vr = ops::view_as_real(resolve_complex_arith_mps(self));
    if (a_vr.dtype() != comp_dt) a_vr = a_vr.to(comp_dt);
    Tensor b_r = (other.dtype() == comp_dt) ? other : other.to(comp_dt);
    Tensor out_vr = mul_kernel(a_vr, b_r.unsqueeze(-1));
    return ops::view_as_complex(out_vr.contiguous());
  }
  if (!isComplexType(self.dtype()) && isComplexType(other.dtype())) {
    Tensor b_vr = ops::view_as_real(resolve_complex_arith_mps(other));
    if (b_vr.dtype() != comp_dt) b_vr = b_vr.to(comp_dt);
    Tensor a_r = (self.dtype() == comp_dt) ? self : self.to(comp_dt);
    Tensor out_vr = mul_kernel(a_r.unsqueeze(-1), b_vr);
    return ops::view_as_complex(out_vr.contiguous());
  }
  ComplexSplitRI a = split_complex_ri_mps(self, comp_dt);
  ComplexSplitRI b = split_complex_ri_mps(other, comp_dt);
  Tensor re = sub_kernel(mul_kernel(a.re, b.re), mul_kernel(a.im, b.im),
                         Scalar(1));
  Tensor im = add_kernel(mul_kernel(a.re, b.im), mul_kernel(a.im, b.re),
                         Scalar(1));
  return pack_complex_ri_mps(re, im);
}

Tensor complex_mul_scalar_mps(const Tensor& self, const Scalar& other) {
  namespace ops = tensorplay::tpx::ops;
  const auto o = scalar_to_re_im_mps(other);
  const DType common = promote_complex_dtype_mps(
      self.dtype(), result_type(other, self.dtype()), other.isComplex());
  const DType comp_dt = complex_comp_dtype_mps(common);
  if (isComplexType(self.dtype()) && o.second == 0.0) {
    Tensor vr = ops::view_as_real(resolve_complex_arith_mps(self));
    if (vr.dtype() != comp_dt) vr = vr.to(comp_dt);
    return ops::view_as_complex(mul_scalar_kernel(vr, Scalar(o.first)).contiguous());
  }
  ComplexSplitRI a = split_complex_ri_mps(self, comp_dt);
  if (!a.has_im) {
    return pack_complex_ri_mps(mul_scalar_kernel(a.re, Scalar(o.first)),
                               mul_scalar_kernel(a.re, Scalar(o.second)));
  }
  Tensor re = sub_kernel(mul_scalar_kernel(a.re, Scalar(o.first)),
                         mul_scalar_kernel(a.im, Scalar(o.second)), Scalar(1));
  Tensor im = add_kernel(mul_scalar_kernel(a.re, Scalar(o.second)),
                         mul_scalar_kernel(a.im, Scalar(o.first)), Scalar(1));
  return pack_complex_ri_mps(re, im);
}

Tensor complex_div_mps(const Tensor& self, const Tensor& other) {
  namespace ops = tensorplay::tpx::ops;
  const DType common = promoteTypes(self.dtype(), other.dtype());
  const DType comp_dt = complex_comp_dtype_mps(common);
  if (isComplexType(self.dtype()) && !isComplexType(other.dtype())) {
    Tensor a_vr = ops::view_as_real(resolve_complex_arith_mps(self));
    if (a_vr.dtype() != comp_dt) a_vr = a_vr.to(comp_dt);
    Tensor b_r = (other.dtype() == comp_dt) ? other : other.to(comp_dt);
    Tensor out_vr = div_kernel(a_vr, b_r.unsqueeze(-1));
    return ops::view_as_complex(out_vr.contiguous());
  }
  ComplexSplitRI a = split_complex_ri_mps(self, comp_dt);
  ComplexSplitRI b = split_complex_ri_mps(other, comp_dt);
  Tensor denom = add_kernel(mul_kernel(b.re, b.re), mul_kernel(b.im, b.im),
                            Scalar(1));
  Tensor re;
  Tensor im;
  if (a.has_im) {
    re = div_kernel(add_kernel(mul_kernel(a.re, b.re), mul_kernel(a.im, b.im),
                               Scalar(1)),
                    denom);
    im = div_kernel(sub_kernel(mul_kernel(a.im, b.re), mul_kernel(a.re, b.im),
                               Scalar(1)),
                    denom);
  } else {
    re = div_kernel(mul_kernel(a.re, b.re), denom);
    im = div_kernel(mul_scalar_kernel(mul_kernel(a.re, b.im), Scalar(-1.0)),
                    denom);
  }
  return pack_complex_ri_mps(re, im);
}

Tensor complex_div_scalar_mps(const Tensor& self, const Scalar& other) {
  namespace ops = tensorplay::tpx::ops;
  const auto o = scalar_to_re_im_mps(other);
  const DType common = promote_complex_dtype_mps(
      self.dtype(), result_type(other, self.dtype()), other.isComplex());
  const DType comp_dt = complex_comp_dtype_mps(common);
  if (isComplexType(self.dtype()) && o.second == 0.0) {
    Tensor vr = ops::view_as_real(resolve_complex_arith_mps(self));
    if (vr.dtype() != comp_dt) vr = vr.to(comp_dt);
    return ops::view_as_complex(div_scalar_kernel(vr, Scalar(o.first)).contiguous());
  }
  const double denom = o.first * o.first + o.second * o.second;
  const double inv_r = o.first / denom;
  const double inv_i = -o.second / denom;
  ComplexSplitRI a = split_complex_ri_mps(self, comp_dt);
  if (!a.has_im) {
    return pack_complex_ri_mps(mul_scalar_kernel(a.re, Scalar(inv_r)),
                               mul_scalar_kernel(a.re, Scalar(inv_i)));
  }
  Tensor re = sub_kernel(mul_scalar_kernel(a.re, Scalar(inv_r)),
                         mul_scalar_kernel(a.im, Scalar(inv_i)), Scalar(1));
  Tensor im = add_kernel(mul_scalar_kernel(a.re, Scalar(inv_i)),
                         mul_scalar_kernel(a.im, Scalar(inv_r)), Scalar(1));
  return pack_complex_ri_mps(re, im);
}

} // namespace

// ---------------------------------------------------------------------------
// add / sub / mul / div
// ---------------------------------------------------------------------------

Tensor add_kernel(const Tensor& self, const Tensor& other,
                  const Scalar& alpha) {
  if (isComplexType(self.dtype()) || isComplexType(other.dtype()) ||
      alpha.isComplex()) {
    return complex_add_sub_mps(self, other, alpha, false);
  }
  if (auto result = denseBinaryShader("add", self, other, alpha)) {
    return *result;
  }
  if (auto result = try_dense_add_sub_alpha(self, other, alpha, false)) {
    return *result;
  }
  if (auto result = broadcastBinaryShader("add", self, other, alpha)) {
    return *result;
  }
  if (auto result = try_rebased_binary_shader("add", self, other, alpha, true)) {
    return *result;
  }
  return binaryOp("add", self, other, addBlock, alpha);
}

Tensor& add_inplace_kernel(Tensor& self, const Tensor& other,
                        const Scalar& alpha) {
  if (isComplexType(self.dtype()) || isComplexType(other.dtype()) ||
      alpha.isComplex()) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self, complex_add_sub_mps(self, other, alpha, false));
    return self;
  }
  if (try_inplace_add_sub_alpha(self, other, alpha, false)) {
    return self;
  }
  Tensor result = add_kernel(self, other, alpha);
  self.copy_(result);
  return self;
}

Tensor add_scalar_kernel(const Tensor& self, const Scalar& other,
                         const Scalar& alpha) {
  if (isComplexType(self.dtype()) || other.isComplex() || alpha.isComplex()) {
    return complex_add_sub_scalar_mps(self, other, alpha, false);
  }
  if (auto result = denseScalarBinaryShader("add", self, other, alpha)) {
    return *result;
  }
  if (auto result = try_rebased_scalar_shader("add", self, other, alpha)) {
    return *result;
  }
  const DType common = result_type(other, self.dtype());
  Tensor other_t = scalarToMPS(other, common, self.device());
  return add_kernel(self, other_t, alpha);
}

Tensor& add_scalar_inplace_kernel(Tensor& self, const Scalar& other,
                                  const Scalar& alpha) {
  if (isComplexType(self.dtype()) || other.isComplex() || alpha.isComplex()) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self,
                          complex_add_sub_scalar_mps(self, other, alpha, false));
    return self;
  }
  if (!other.isComplex() && !alpha.isComplex()) {
    const float rhs = static_cast<float>(other.toDouble() * alpha.toDouble());
    if (try_inplace_scalar_op(self, "add", rhs)) {
      return self;
    }
  }
  Tensor result = add_scalar_kernel(self, other, alpha);
  self.copy_(result);
  return self;
}

Tensor sub_kernel(const Tensor& self, const Tensor& other,
                  const Scalar& alpha) {
  if (self.dtype() == DType::Bool && other.dtype() == DType::Bool) {
    TP_THROW(RuntimeError,
             "Subtraction, the `-` operator, with two bool tensors is not "
             "supported on the MPS backend");
  }
  if (isComplexType(self.dtype()) || isComplexType(other.dtype()) ||
      alpha.isComplex()) {
    return complex_add_sub_mps(self, other, alpha, true);
  }
  if (auto result = denseBinaryShader("sub", self, other, alpha)) {
    return *result;
  }
  if (auto result = try_dense_add_sub_alpha(self, other, alpha, true)) {
    return *result;
  }
  if (auto result = broadcastBinaryShader("sub", self, other, alpha)) {
    return *result;
  }
  if (auto result = try_rebased_binary_shader("sub", self, other, alpha, true)) {
    return *result;
  }
  return binaryOp("sub", self, other, subBlock, alpha);
}

Tensor& sub_inplace_kernel(Tensor& self, const Tensor& other,
                           const Scalar& alpha) {
  if (isComplexType(self.dtype()) || isComplexType(other.dtype()) ||
      alpha.isComplex()) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self, complex_add_sub_mps(self, other, alpha, true));
    return self;
  }
  if (try_inplace_add_sub_alpha(self, other, alpha, true)) {
    return self;
  }
  Tensor result = sub_kernel(self, other, alpha);
  self.copy_(result);
  return self;
}

Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other,
                         const Scalar& alpha) {
  if (isComplexType(self.dtype()) || other.isComplex() || alpha.isComplex()) {
    return complex_add_sub_scalar_mps(self, other, alpha, true);
  }
  if (auto result = denseScalarBinaryShader("sub", self, other, alpha)) {
    return *result;
  }
  if (auto result = try_rebased_scalar_shader("sub", self, other, alpha)) {
    return *result;
  }
  const DType common = result_type(other, self.dtype());
  Tensor other_t = scalarToMPS(other, common, self.device());
  return sub_kernel(self, other_t, alpha);
}

Tensor& sub_scalar_inplace_kernel(Tensor& self, const Scalar& other,
                                  const Scalar& alpha) {
  if (isComplexType(self.dtype()) || other.isComplex() || alpha.isComplex()) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self,
                          complex_add_sub_scalar_mps(self, other, alpha, true));
    return self;
  }
  if (!other.isComplex() && !alpha.isComplex()) {
    const float rhs = static_cast<float>(other.toDouble() * alpha.toDouble());
    if (try_inplace_scalar_op(self, "sub", rhs)) {
      return self;
    }
  }
  Tensor result = sub_scalar_kernel(self, other, alpha);
  self.copy_(result);
  return self;
}

Tensor rsub_tensor_kernel(const Tensor& self, const Tensor& other,
                          const Scalar& alpha) {
  return sub_kernel(other, self, alpha);
}

Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other,
                          const Scalar& alpha) {
  if (isComplexType(self.dtype()) || other.isComplex() || alpha.isComplex()) {
    const auto al = scalar_to_re_im_mps(alpha);
    const auto o = scalar_to_re_im_mps(other);
    const Scalar neg_al(complex<double>(-al.first, -al.second));
    Tensor scaled = mul_scalar_kernel(self, neg_al);
    return add_scalar_kernel(scaled, Scalar(complex<double>(o.first, o.second)),
                             Scalar(1));
  }
  const DType common = result_type(other, self.dtype());
  Tensor other_t = scalarToMPS(other, common, self.device());
  return sub_kernel(other_t, self, alpha);
}

Tensor mul_kernel(const Tensor& self, const Tensor& other) {
  if (isComplexType(self.dtype()) || isComplexType(other.dtype())) {
    return complex_mul_mps(self, other);
  }
  if (auto result = denseBinaryShader("mul", self, other)) {
    return *result;
  }
  if (auto result = broadcastBinaryShader("mul", self, other)) {
    return *result;
  }
  if (auto result = try_rebased_binary_shader("mul", self, other, std::nullopt, true)) {
    return *result;
  }
  return binaryOp("mul", self, other, mulBlock);
}

Tensor& mul_inplace_kernel(Tensor& self, const Tensor& other) {
  if (isComplexType(self.dtype()) || isComplexType(other.dtype())) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self, complex_mul_mps(self, other));
    return self;
  }
  if (try_inplace_mul_div(self, other, false)) {
    return self;
  }
  Tensor result = mul_kernel(self, other);
  self.copy_(result);
  return self;
}

Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
  if (isComplexType(self.dtype()) || other.isComplex()) {
    return complex_mul_scalar_mps(self, other);
  }
  if (auto result = denseScalarBinaryShader("mul", self, other)) {
    return *result;
  }
  if (auto result = try_rebased_scalar_shader("mul", self, other)) {
    return *result;
  }
  const DType common = result_type(other, self.dtype());
  Tensor other_t = scalarToMPS(other, common, self.device());
  return mul_kernel(self, other_t);
}

Tensor& mul_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
  if (isComplexType(self.dtype()) || other.isComplex()) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self, complex_mul_scalar_mps(self, other));
    return self;
  }
  if (!other.isComplex()) {
    if (try_inplace_scalar_op(self, "mul", static_cast<float>(other.toDouble()))) {
      return self;
    }
  }
  Tensor result = mul_scalar_kernel(self, other);
  self.copy_(result);
  return self;
}

Tensor div_kernel(const Tensor& self, const Tensor& other) {
  if (isComplexType(self.dtype()) || isComplexType(other.dtype())) {
    return complex_div_mps(self, other);
  }
  // Integral division promotes to the default floating dtype, matching the
  // framework-wide div semantics.
  std::optional<DType> common;
  if (isIntegralType(self.dtype(), true) &&
      isIntegralType(other.dtype(), true)) {
    common = DType::Float32;
  }
  // Native Metal division covers float32, float16, and bfloat16 directly.
  if (!common.has_value() && self.dtype() == other.dtype() &&
      (self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
       self.dtype() == DType::BFloat16)) {
    if (auto result = denseBinaryShader("div", self, other)) {
      return *result;
    }
    if (auto result = broadcastBinaryShader("div", self, other, std::nullopt,
                                            /*allow_unexpanded=*/true)) {
      return *result;
    }
    if (auto result = try_rebased_binary_shader("div", self, other, std::nullopt, true)) {
      return *result;
    }
  }
  return binaryOp("div", self, other, divBlock, std::nullopt, common);
}

Tensor& div_inplace_kernel(Tensor& self, const Tensor& other) {
  if (isComplexType(self.dtype()) || isComplexType(other.dtype())) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self, complex_div_mps(self, other));
    return self;
  }
  if (try_inplace_mul_div(self, other, true)) {
    return self;
  }
  Tensor result = div_kernel(self, other);
  self.copy_(result);
  return self;
}

Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
  if (isComplexType(self.dtype()) || other.isComplex()) {
    return complex_div_scalar_mps(self, other);
  }
  if (auto result = denseScalarBinaryShader("div", self, other)) {
    return *result;
  }
  if (auto result = try_rebased_scalar_shader("div", self, other)) {
    return *result;
  }
  const DType common = result_type(other, self.dtype());
  Tensor other_t = scalarToMPS(other, common, self.device());
  return div_kernel(self, other_t);
}

Tensor& div_scalar_inplace_kernel(Tensor& self, const Scalar& other) {
  if (isComplexType(self.dtype()) || other.isComplex()) {
    ArithNoGradGuard ng;
    copy_complex_into_mps(self, complex_div_scalar_mps(self, other));
    return self;
  }
  if (!other.isComplex()) {
    if (try_inplace_scalar_op(self, "div", static_cast<float>(other.toDouble()))) {
      return self;
    }
  }
  Tensor result = div_scalar_kernel(self, other);
  self.copy_(result);
  return self;
}

// ---------------------------------------------------------------------------
// pow
// ---------------------------------------------------------------------------

Tensor pow_tensor_tensor_kernel(const Tensor& self, const Tensor& exponent) {
  if (auto result = denseBinaryShader("pow", self, exponent)) {
    return *result;
  }
  if (auto result = broadcastBinaryShader("pow", self, exponent, std::nullopt,
                                          /*allow_unexpanded=*/true)) {
    return *result;
  }
  return binaryOp("pow", self, exponent, powBlock);
}

Tensor pow_scalar_kernel(const Tensor& self, const Scalar& exponent) {
  if (self.device().is_mps() && is_metal_arith_float(self.dtype()) &&
      !exponent.isComplex()) {
    const double e = exponent.toDouble();
    if (e == 2.0) {
      return square_kernel(self);
    }
    if (e == 0.5) {
      return sqrt_kernel(self);
    }
    if (e == -0.5) {
      return rsqrt_kernel(self);
    }
    if (e == -1.0) {
      return reciprocal_kernel(self);
    }
    if (e == 1.0) {
      return self.clone();
    }
    if (e == 3.0) {
      return mul_kernel(square_kernel(self), self);
    }
  }
  if (auto result = denseScalarBinaryShader("pow", self, exponent)) {
    return *result;
  }
  if (auto result = try_rebased_scalar_shader("pow", self, exponent)) {
    return *result;
  }
  const DType common = result_type(exponent, self.dtype());
  Tensor exponent_t = scalarToMPS(exponent, common, self.device());
  return pow_tensor_tensor_kernel(self, exponent_t);
}

Tensor pow_scalar_tensor_kernel(const Scalar& base, const Tensor& exponent) {
  const DType common = result_type(base, exponent.dtype());
  Tensor base_t = scalarToMPS(base, common, exponent.device());
  return pow_tensor_tensor_kernel(base_t, exponent);
}

Tensor& pow_tensor_inplace_kernel(Tensor& self, const Tensor& exponent) {
  Tensor result = pow_tensor_tensor_kernel(self, exponent);
  self.copy_(result);
  return self;
}

Tensor& pow_scalar_inplace_kernel(Tensor& self, const Scalar& exponent) {
  Tensor result = pow_scalar_kernel(self, exponent);
  self.copy_(result);
  return self;
}

// ---------------------------------------------------------------------------
// remainder / fmod
// ---------------------------------------------------------------------------

Tensor remainder_tensor_kernel(const Tensor& self, const Tensor& other) {
  const DType common = promoteTypes(self.dtype(), other.dtype());
  if (is_metal_arith_int(common)) {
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
    id<MTLComputePipelineState> pso = get_cached_arith_pso(
        "dense_int_binary_ext_" + scalarToMetalTypeString(common));
    if (pso && numel <= std::numeric_limits<uint32_t>::max()) {
      Tensor out = emptyMPS(out_shape, common, self.device());
      id<MTLBuffer> out_buf = mtlBufferOf(out);
      id<MTLBuffer> a_buf = mtlBufferOf(a_c);
      id<MTLBuffer> b_buf = mtlBufferOf(b_c);
      HostBinaryExtParams params{static_cast<uint32_t>(numel), 11u, 0.0f, 0.0f};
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
  }
  return binaryOp("remainder", self, other, remainderBlock);
}

Tensor remainder_scalar_kernel(const Tensor& self, const Scalar& other) {
  const DType common = clamp_mps_scalar_dt(result_type(other, self.dtype()));
  Tensor other_t = scalarToMPS(other, common, self.device());
  return remainder_tensor_kernel(self, other_t);
}

Tensor remainder_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
  const DType common = clamp_mps_scalar_dt(result_type(self, other.dtype()));
  Tensor self_t = scalarToMPS(self, common, other.device());
  return remainder_tensor_kernel(self_t, other);
}

Tensor fmod_tensor_kernel(const Tensor& self, const Tensor& other) {
  const DType common = promoteTypes(self.dtype(), other.dtype());
  if (is_metal_arith_int(common)) {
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
    id<MTLComputePipelineState> pso = get_cached_arith_pso(
        "dense_int_binary_ext_" + scalarToMetalTypeString(common));
    if (pso && numel <= std::numeric_limits<uint32_t>::max()) {
      Tensor out = emptyMPS(out_shape, common, self.device());
      id<MTLBuffer> out_buf = mtlBufferOf(out);
      id<MTLBuffer> a_buf = mtlBufferOf(a_c);
      id<MTLBuffer> b_buf = mtlBufferOf(b_c);
      HostBinaryExtParams params{static_cast<uint32_t>(numel), 12u, 0.0f, 0.0f};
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
  }
  return binaryOp("fmod", self, other, fmodBlock);
}

Tensor fmod_scalar_kernel(const Tensor& self, const Scalar& other) {
  const DType common = clamp_mps_scalar_dt(result_type(other, self.dtype()));
  Tensor other_t = scalarToMPS(other, common, self.device());
  return fmod_tensor_kernel(self, other_t);
}

// Shared helper for extended native Metal float/int binary kernels.
Tensor dispatch_arith_binary_ext(uint32_t float_op_id, uint32_t int_op_id,
                                 const Tensor& self, const Tensor& other,
                                 bool promote_int_to_f32,
                                 const char* op_name) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": tensors must be on MPS device");
  }
  DType common = promoteTypes(self.dtype(), other.dtype());
  if (promote_int_to_f32 && !is_metal_arith_float(common)) {
    common = DType::Float32;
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
  const bool is_flt = is_metal_arith_float(common);
  if (!is_flt && !is_metal_arith_int(common)) {
    TP_THROW(TypeError, op_name, ": unsupported dtype ", toString(common));
  }
  const std::string pso_name =
      (is_flt ? "dense_binary_ext_" : "dense_int_binary_ext_") +
      scalarToMetalTypeString(common);
  id<MTLComputePipelineState> pso = get_cached_arith_pso(pso_name);
  if (!pso) {
    TP_THROW(NotImplementedError, pso_name, " kernel not found");
  }
  Tensor out = emptyMPS(out_shape, common, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  HostBinaryExtParams params{static_cast<uint32_t>(numel),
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

// ---------------------------------------------------------------------------
// maximum / minimum / fmax / fmin
// ---------------------------------------------------------------------------

Tensor maximum_kernel(const Tensor& self, const Tensor& other) {
  if (auto result = denseBinaryShader("maximum", self, other)) {
    return *result;
  }
  if (auto result = broadcastBinaryShader("maximum", self, other)) {
    return *result;
  }
  return binaryOp("maximum", self, other, maximumBlock);
}

Tensor minimum_kernel(const Tensor& self, const Tensor& other) {
  if (auto result = denseBinaryShader("minimum", self, other)) {
    return *result;
  }
  if (auto result = broadcastBinaryShader("minimum", self, other)) {
    return *result;
  }
  return binaryOp("minimum", self, other, minimumBlock);
}

Tensor fmax_kernel(const Tensor& self, const Tensor& other) {
  const DType common = promoteTypes(self.dtype(), other.dtype());
  if (is_metal_arith_float(common)) {
    return dispatch_arith_binary_ext(10u, 7u, self, other, false, "fmax");
  }
  return binaryOp("maximum", self, other, maximumBlock);
}

Tensor fmin_kernel(const Tensor& self, const Tensor& other) {
  const DType common = promoteTypes(self.dtype(), other.dtype());
  if (is_metal_arith_float(common)) {
    return dispatch_arith_binary_ext(11u, 8u, self, other, false, "fmin");
  }
  return binaryOp("minimum", self, other, minimumBlock);
}

// ---------------------------------------------------------------------------
// atan2 / hypot
// ---------------------------------------------------------------------------

Tensor atan2_kernel(const Tensor& self, const Tensor& other) {
  return binaryOp("atan2", self, other, atan2Block);
}

Tensor& atan2_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor result = atan2_kernel(self, other);
  self.copy_(result);
  return self;
}

Tensor hypot_kernel(const Tensor& self, const Tensor& other) {
  return binaryOp("hypot", self, other, hypotBlock);
}

Tensor& hypot_inplace_kernel(Tensor& self, const Tensor& other) {
  Tensor result = hypot_kernel(self, other);
  self.copy_(result);
  return self;
}

// ---------------------------------------------------------------------------
// addcmul / addcdiv
// ---------------------------------------------------------------------------

Tensor addcmul_kernel(const Tensor& self, const Tensor& tensor1,
                      const Tensor& tensor2, const Scalar& value) {
  if (isComplexType(self.dtype()) || isComplexType(tensor1.dtype()) ||
      isComplexType(tensor2.dtype()) || value.isComplex()) {
    return add_kernel(self, mul_kernel(tensor1, tensor2), value);
  }
  // self + value * tensor1 * tensor2
  if (auto result =
          broadcastTernaryShader("addcmul", self, tensor1, tensor2, value)) {
    return *result;
  }
  const DType common = promoteTypes(
      promoteTypes(self.dtype(), tensor1.dtype()), tensor2.dtype());
  Tensor v_t = scalarToMPS(value, common, self.device());
  Tensor t1 = binaryOp("mul", tensor1, tensor2, mulBlock);
  Tensor t1v = binaryOp("mul", t1, v_t, mulBlock);
  return binaryOp("add", self, t1v, addBlock);
}

Tensor& addcmul_inplace_kernel(Tensor& self, const Tensor& tensor1,
                               const Tensor& tensor2, const Scalar& value) {
  Tensor result = addcmul_kernel(self, tensor1, tensor2, value);
  copy_complex_into_mps(self, result);
  return self;
}

Tensor addcdiv_kernel(const Tensor& self, const Tensor& tensor1,
                      const Tensor& tensor2, const Scalar& value) {
  if (isComplexType(self.dtype()) || isComplexType(tensor1.dtype()) ||
      isComplexType(tensor2.dtype()) || value.isComplex()) {
    return add_kernel(self, div_kernel(tensor1, tensor2), value);
  }
  if (isIntegralType(tensor1.dtype(), true) &&
      isIntegralType(tensor2.dtype(), true)) {
    TP_THROW(RuntimeError, "Integer division with addcdiv is not supported");
  }
  // self + value * tensor1 / tensor2
  if (auto result =
          broadcastTernaryShader("addcdiv", self, tensor1, tensor2, value)) {
    return *result;
  }
  const DType common = promoteTypes(
      promoteTypes(self.dtype(), tensor1.dtype()), tensor2.dtype());
  Tensor v_t = scalarToMPS(value, common, self.device());
  Tensor t1v = binaryOp("mul", tensor1, v_t, mulBlock);
  Tensor t12 = binaryOp("div", t1v, tensor2, divBlock);
  return binaryOp("add", self, t12, addBlock);
}

Tensor& addcdiv_inplace_kernel(Tensor& self, const Tensor& tensor1,
                               const Tensor& tensor2, const Scalar& value) {
  Tensor result = addcdiv_kernel(self, tensor1, tensor2, value);
  copy_complex_into_mps(self, result);
  return self;
}

// ---------------------------------------------------------------------------
// Extended arithmetic: div_mode, floor_divide, copysign, logaddexp*,
// heaviside, nextafter, gcd, lcm, lerp, add_relu, squared_difference, fma
// ---------------------------------------------------------------------------

Tensor& add_out_kernel(const Tensor& self, const Tensor& other,
                       const Scalar& alpha, Tensor& out) {
  return write_arith_out(out, add_kernel(self, other, alpha));
}

Tensor add_relu_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_arith_binary_ext(6u, 9u, self, other, false, "add_relu");
}

Tensor squared_difference_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_arith_binary_ext(7u, 10u, self, other, false,
                                   "squared_difference");
}

Tensor floor_divide_kernel(const Tensor& self, const Tensor& other) {
  if (self.dtype() == DType::Bool && other.dtype() == DType::Bool) {
    return dispatch_arith_binary_ext(4u, 2u, self.to(DType::Int64),
                                     other.to(DType::Int64), false,
                                     "floor_divide");
  }
  return dispatch_arith_binary_ext(4u, 2u, self, other, false, "floor_divide");
}

Tensor floor_divide_scalar_kernel(const Tensor& self, const Scalar& other) {
  const DType dt = clamp_mps_scalar_dt(result_type(other, self.dtype()));
  Tensor self_t = (self.dtype() == dt) ? self : self.to(dt);
  Tensor other_t = scalarToMPS(other, dt, self.device());
  return floor_divide_kernel(self_t, other_t);
}

Tensor& floor_divide_inplace_kernel(Tensor& self, const Tensor& other) {
  ArithNoGradGuard ng;
  Tensor r = floor_divide_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor div_mode_tensor_kernel(const Tensor& self, const Tensor& other,
                              const std::optional<std::string>& rounding_mode) {
  if (!rounding_mode.has_value()) {
    return div_kernel(self, other);
  }
  if (*rounding_mode == "floor") {
    return floor_divide_kernel(self, other);
  }
  if (*rounding_mode == "trunc") {
    if (self.dtype() == DType::Bool && other.dtype() == DType::Bool) {
      return dispatch_arith_binary_ext(5u, 3u, self.to(DType::Int64),
                                       other.to(DType::Int64), false, "div");
    }
    return dispatch_arith_binary_ext(5u, 3u, self, other, false, "div");
  }
  TP_THROW(RuntimeError,
           "div expected rounding_mode to be one of None, 'trunc' or 'floor' "
           "but found '",
           *rounding_mode, "'");
}

Tensor div_mode_scalar_kernel(const Tensor& self, const Scalar& other,
                              const std::optional<std::string>& rounding_mode) {
  if (!rounding_mode.has_value()) {
    return div_scalar_kernel(self, other);
  }
  const DType dt = clamp_mps_scalar_dt(result_type(other, self.dtype()));
  Tensor self_t = (self.dtype() == dt) ? self : self.to(dt);
  Tensor other_t = scalarToMPS(other, dt, self.device());
  return div_mode_tensor_kernel(self_t, other_t, rounding_mode);
}

Tensor copysign_tensor_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_arith_binary_ext(0u, 0u, self, other, true, "copysign");
}

Tensor copysign_scalar_kernel(const Tensor& self, const Scalar& other) {
  const DType dt = is_metal_arith_float(self.dtype()) ? self.dtype() : DType::Float32;
  Tensor other_t = scalarToMPS(other, dt, self.device());
  return dispatch_arith_binary_ext(0u, 0u, self, other_t, true, "copysign");
}

Tensor logaddexp_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_arith_binary_ext(1u, 0u, self, other, true, "logaddexp");
}

Tensor logaddexp2_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_arith_binary_ext(2u, 0u, self, other, true, "logaddexp2");
}

Tensor heaviside_kernel(const Tensor& self, const Tensor& values) {
  return dispatch_arith_binary_ext(3u, 6u, self, values, false, "heaviside");
}

Tensor& heaviside_inplace_kernel(Tensor& self, const Tensor& values) {
  ArithNoGradGuard ng;
  Tensor r = heaviside_kernel(self, values);
  self.copy_(r);
  return self;
}

Tensor nextafter_kernel(const Tensor& self, const Tensor& other) {
  if (!self.device().is_mps() || !other.device().is_mps()) {
    TP_THROW(RuntimeError, "nextafter: tensors must be on MPS device");
  }
  DType dt = promoteTypes(self.dtype(), other.dtype());
  if (!is_metal_arith_float(dt)) {
    dt = DType::Float32;
  }
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(self.shape()),
      static_cast<std::vector<int64_t>>(other.shape()));
  Tensor a = (self.dtype() == dt) ? self : self.to(dt);
  Tensor b = (other.dtype() == dt) ? other : other.to(dt);
  Tensor a_c = (static_cast<std::vector<int64_t>>(a.shape()) == out_shape)
                   ? materializeForGraph(a)
                   : materializeForGraph(a.expand(out_shape));
  Tensor b_c = (static_cast<std::vector<int64_t>>(b.shape()) == out_shape)
                   ? materializeForGraph(b)
                   : materializeForGraph(b.expand(out_shape));
  const int64_t numel = a_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, dt, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "nextafter: exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      "dense_nextafter_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "nextafter kernel missing for ", toString(dt));
  }
  Tensor out = emptyMPS(out_shape, dt, self.device());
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

Tensor& nextafter_inplace_kernel(Tensor& self, const Tensor& other) {
  ArithNoGradGuard ng;
  Tensor r = nextafter_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor gcd_kernel(const Tensor& self, const Tensor& other) {
  if (isFloatingType(promoteTypes(self.dtype(), other.dtype()))) {
    TP_THROW(TypeError, "gcd only supports integral tensors");
  }
  return dispatch_arith_binary_ext(0u, 4u, self, other, false, "gcd");
}

Tensor& gcd_inplace_kernel(Tensor& self, const Tensor& other) {
  ArithNoGradGuard ng;
  Tensor r = gcd_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor lcm_kernel(const Tensor& self, const Tensor& other) {
  if (isFloatingType(promoteTypes(self.dtype(), other.dtype()))) {
    TP_THROW(TypeError, "lcm only supports integral tensors");
  }
  return dispatch_arith_binary_ext(0u, 5u, self, other, false, "lcm");
}

Tensor& lcm_inplace_kernel(Tensor& self, const Tensor& other) {
  ArithNoGradGuard ng;
  Tensor r = lcm_kernel(self, other);
  self.copy_(r);
  return self;
}

Tensor lerp_scalar_kernel(const Tensor& self, const Tensor& end,
                          const Scalar& weight) {
  if (!self.device().is_mps() || !end.device().is_mps()) {
    TP_THROW(RuntimeError, "lerp: tensors must be on MPS device");
  }
  const DType dt = promoteTypes(self.dtype(), end.dtype());
  if (!is_metal_arith_float(dt)) {
    TP_THROW(NotImplementedError, "lerp on MPS requires floating point tensors");
  }
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(self.shape()),
      static_cast<std::vector<int64_t>>(end.shape()));
  Tensor s = (self.dtype() == dt) ? self : self.to(dt);
  Tensor e = (end.dtype() == dt) ? end : end.to(dt);
  Tensor s_c = (static_cast<std::vector<int64_t>>(s.shape()) == out_shape)
                   ? materializeForGraph(s)
                   : materializeForGraph(s.expand(out_shape));
  Tensor e_c = (static_cast<std::vector<int64_t>>(e.shape()) == out_shape)
                   ? materializeForGraph(e)
                   : materializeForGraph(e.expand(out_shape));
  const int64_t numel = s_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, dt, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "lerp: exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      "dense_lerp_scalar_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "lerp scalar kernel missing for ", toString(dt));
  }
  Tensor out = emptyMPS(out_shape, dt, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> s_buf = mtlBufferOf(s_c);
  id<MTLBuffer> e_buf = mtlBufferOf(e_c);
  HostBinaryExtParams params{static_cast<uint32_t>(numel), 0u,
                             static_cast<float>(weight.toDouble()), 0.0f};
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:s_buf offset:0 atIndex:1];
      [encoder setBuffer:e_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor lerp_tensor_kernel(const Tensor& self, const Tensor& end,
                          const Tensor& weight) {
  if (!self.device().is_mps() || !end.device().is_mps() ||
      !weight.device().is_mps()) {
    TP_THROW(RuntimeError, "lerp: tensors must be on MPS device");
  }
  const DType dt =
      promoteTypes(promoteTypes(self.dtype(), end.dtype()), weight.dtype());
  if (!is_metal_arith_float(dt)) {
    TP_THROW(NotImplementedError, "lerp on MPS requires floating point tensors");
  }
  const std::vector<int64_t> se_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(self.shape()),
      static_cast<std::vector<int64_t>>(end.shape()));
  const std::vector<int64_t> out_shape = broadcast_shapes(
      se_shape, static_cast<std::vector<int64_t>>(weight.shape()));
  Tensor s = (self.dtype() == dt) ? self : self.to(dt);
  Tensor e = (end.dtype() == dt) ? end : end.to(dt);
  Tensor w = (weight.dtype() == dt) ? weight : weight.to(dt);
  Tensor s_c = (static_cast<std::vector<int64_t>>(s.shape()) == out_shape)
                   ? materializeForGraph(s)
                   : materializeForGraph(s.expand(out_shape));
  Tensor e_c = (static_cast<std::vector<int64_t>>(e.shape()) == out_shape)
                   ? materializeForGraph(e)
                   : materializeForGraph(e.expand(out_shape));
  Tensor w_c = (static_cast<std::vector<int64_t>>(w.shape()) == out_shape)
                   ? materializeForGraph(w)
                   : materializeForGraph(w.expand(out_shape));
  const int64_t numel = s_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, dt, self.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, "lerp: exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      "dense_lerp_tensor_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "lerp tensor kernel missing for ", toString(dt));
  }
  Tensor out = emptyMPS(out_shape, dt, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> s_buf = mtlBufferOf(s_c);
  id<MTLBuffer> e_buf = mtlBufferOf(e_c);
  id<MTLBuffer> w_buf = mtlBufferOf(w_c);
  const uint32_t n = static_cast<uint32_t>(numel);
  const uint32_t ilp = p10::metal::ILP_PER_THREAD;
  const uint32_t threads = static_cast<uint32_t>((numel + ilp - 1) / ilp);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:s_buf offset:0 atIndex:1];
      [encoder setBuffer:e_buf offset:0 atIndex:2];
      [encoder setBuffer:w_buf offset:0 atIndex:3];
      [encoder setBytes:&n length:sizeof(n) atIndex:4];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return out;
}

Tensor& lerp_scalar_inplace_kernel(Tensor& self, const Tensor& end,
                                   const Scalar& weight) {
  ArithNoGradGuard ng;
  Tensor r = lerp_scalar_kernel(self, end, weight);
  self.copy_(r);
  return self;
}

Tensor& lerp_tensor_inplace_kernel(Tensor& self, const Tensor& end,
                                   const Tensor& weight) {
  ArithNoGradGuard ng;
  Tensor r = lerp_tensor_kernel(self, end, weight);
  self.copy_(r);
  return self;
}

Tensor fused_mul_add_kernel(const Tensor& self, const Tensor& other,
                            const Tensor& addend) {
  const DType dt =
      promoteTypes(promoteTypes(self.dtype(), other.dtype()), addend.dtype());
  if (is_metal_arith_float(dt) && self.device().is_mps() &&
      other.device().is_mps() && addend.device().is_mps()) {
    const std::vector<int64_t> ab_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    const std::vector<int64_t> out_shape = broadcast_shapes(
        ab_shape, static_cast<std::vector<int64_t>>(addend.shape()));
    Tensor a = (self.dtype() == dt) ? self : self.to(dt);
    Tensor b = (other.dtype() == dt) ? other : other.to(dt);
    Tensor c = (addend.dtype() == dt) ? addend : addend.to(dt);
    Tensor a_c = (static_cast<std::vector<int64_t>>(a.shape()) == out_shape)
                     ? materializeForGraph(a)
                     : materializeForGraph(a.expand(out_shape));
    Tensor b_c = (static_cast<std::vector<int64_t>>(b.shape()) == out_shape)
                     ? materializeForGraph(b)
                     : materializeForGraph(b.expand(out_shape));
    Tensor c_c = (static_cast<std::vector<int64_t>>(c.shape()) == out_shape)
                     ? materializeForGraph(c)
                     : materializeForGraph(c.expand(out_shape));
    const int64_t numel = a_c.numel();
    if (numel == 0) {
      return emptyMPS(out_shape, dt, self.device());
    }
    id<MTLComputePipelineState> pso = get_cached_arith_pso(
        "dense_fma_tensor_" + scalarToMetalTypeString(dt));
    if (pso && numel <= std::numeric_limits<uint32_t>::max()) {
      Tensor out = emptyMPS(out_shape, dt, self.device());
      id<MTLBuffer> out_buf = mtlBufferOf(out);
      id<MTLBuffer> a_buf = mtlBufferOf(a_c);
      id<MTLBuffer> b_buf = mtlBufferOf(b_c);
      id<MTLBuffer> c_buf = mtlBufferOf(c_c);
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
          [encoder setBuffer:c_buf offset:0 atIndex:3];
          [encoder setBytes:&n length:sizeof(n) atIndex:4];
          mtl_dispatch1DJob(encoder, pso, threads);
        }
      });
      return out;
    }
  }
  return add_kernel(mul_kernel(self, other), addend, Scalar(1));
}

Tensor fused_mul_add_scalar_kernel(const Tensor& self, const Scalar& other,
                                   const Scalar& addend) {
  if (self.device().is_mps() && is_metal_arith_float(self.dtype()) &&
      !other.isComplex() && !addend.isComplex() && self.numel() > 0 &&
      self.numel() <= std::numeric_limits<uint32_t>::max()) {
    id<MTLComputePipelineState> pso = get_cached_arith_pso(
        "unary_ext_dense_" + scalarToMetalTypeString(self.dtype()));
    if (pso) {
      Tensor src_c = materializeForGraph(self);
      Tensor out = emptyMPS(static_cast<std::vector<int64_t>>(self.shape()),
                            self.dtype(), self.device());
      id<MTLBuffer> out_buf = mtlBufferOf(out);
      id<MTLBuffer> src_buf = mtlBufferOf(src_c);
      HostArithActParam4 params{static_cast<uint32_t>(self.numel()), 19u,
                                static_cast<float>(other.toDouble()),
                                static_cast<float>(addend.toDouble()), 0.0f,
                                0.0f};
      const uint32_t ilp = p10::metal::ILP_PER_THREAD;
      const uint32_t threads =
          static_cast<uint32_t>((self.numel() + ilp - 1) / ilp);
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
  }
  return add_scalar_kernel(mul_scalar_kernel(self, other), addend, Scalar(1));
}

Tensor& float_power_scalar_inplace_kernel(Tensor& self,
                                          const Scalar& exponent) {
  ArithNoGradGuard ng;
  Tensor base = is_metal_arith_float(self.dtype()) ? self : self.to(DType::Float32);
  Tensor r = pow_scalar_kernel(base, exponent);
  self.copy_(r);
  return self;
}

Tensor& float_power_tensor_inplace_kernel(Tensor& self,
                                          const Tensor& exponent) {
  ArithNoGradGuard ng;
  Tensor base = is_metal_arith_float(self.dtype()) ? self : self.to(DType::Float32);
  Tensor exp_t = is_metal_arith_float(exponent.dtype())
                     ? exponent
                     : exponent.to(DType::Float32);
  Tensor r = pow_tensor_tensor_kernel(base, exp_t);
  self.copy_(r);
  return self;
}

// ---------------------------------------------------------------------------
// Binary special math (gammainc/cc, igamma/c, zeta, xlog1py, orthogonal
// polynomials) and forward-mode dual-number binary/mm AD kernels
// ---------------------------------------------------------------------------

struct HostSpecialBinaryParams {
  uint32_t numel;
  uint32_t op_id;
};

struct HostForwardBinaryParams {
  uint32_t numel;
  uint32_t op_id;
};

Tensor dispatch_special_binary_mps(const Tensor& a, const Tensor& b,
                                   uint32_t op_id, bool preserve_first_dtype,
                                   const char* op_name) {
  if (!a.device().is_mps() || !b.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": tensors must be on MPS device");
  }
  DType dt = preserve_first_dtype
                 ? (is_metal_arith_float(a.dtype()) ? a.dtype() : DType::Float32)
                 : promoteTypes(a.dtype(), b.dtype());
  if (!is_metal_arith_float(dt)) {
    dt = DType::Float32;
  }
  const std::vector<int64_t> out_shape = broadcast_shapes(
      static_cast<std::vector<int64_t>>(a.shape()),
      static_cast<std::vector<int64_t>>(b.shape()));
  Tensor a_t = (a.dtype() == dt) ? a : a.to(dt);
  Tensor b_t = (b.dtype() == dt) ? b : b.to(dt);
  Tensor a_c = (static_cast<std::vector<int64_t>>(a_t.shape()) == out_shape)
                   ? materializeForGraph(a_t)
                   : materializeForGraph(a_t.expand(out_shape));
  Tensor b_c = (static_cast<std::vector<int64_t>>(b_t.shape()) == out_shape)
                   ? materializeForGraph(b_t)
                   : materializeForGraph(b_t.expand(out_shape));
  const int64_t numel = a_c.numel();
  if (numel == 0) {
    return emptyMPS(out_shape, dt, a.device());
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, op_name, ": exceeds 32-bit element limit on MPS");
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      "special_binary_dense_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, op_name, ": Metal kernel missing for ",
             toString(dt));
  }
  Tensor out = emptyMPS(out_shape, dt, a.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  HostSpecialBinaryParams params{static_cast<uint32_t>(numel), op_id};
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

Tensor gammainc_mps_kernel(const Tensor& a, const Tensor& x) {
  return dispatch_special_binary_mps(a, x, 0u, false, "gammainc");
}

Tensor& igamma_out_mps_kernel(const Tensor& self, const Tensor& other,
                              Tensor& out) {
  return write_arith_out(
      out, dispatch_special_binary_mps(self, other, 0u, false, "igamma"));
}

Tensor& igamma_inplace_mps_kernel(Tensor& self, const Tensor& other) {
  ArithNoGradGuard ng;
  Tensor r = dispatch_special_binary_mps(self, other, 0u, false, "igamma_");
  self.copy_(r);
  return self;
}

Tensor gammaincc_mps_kernel(const Tensor& a, const Tensor& x) {
  return dispatch_special_binary_mps(a, x, 1u, false, "gammaincc");
}

Tensor& igammac_out_mps_kernel(const Tensor& self, const Tensor& other,
                               Tensor& out) {
  return write_arith_out(
      out, dispatch_special_binary_mps(self, other, 1u, false, "igammac"));
}

Tensor& igammac_inplace_mps_kernel(Tensor& self, const Tensor& other) {
  ArithNoGradGuard ng;
  Tensor r = dispatch_special_binary_mps(self, other, 1u, false, "igammac_");
  self.copy_(r);
  return self;
}

Tensor zeta_mps_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_special_binary_mps(self, other, 2u, false, "zeta");
}

Tensor xlog1py_mps_kernel(const Tensor& self, const Tensor& other) {
  return dispatch_special_binary_mps(self, other, 3u, false, "xlog1py");
}

Tensor& xlog1py_out_mps_kernel(const Tensor& self, const Tensor& other,
                               Tensor& out) {
  return write_arith_out(
      out, dispatch_special_binary_mps(self, other, 3u, false, "xlog1py"));
}

Tensor& xlog1py_inplace_mps_kernel(Tensor& self, const Tensor& other) {
  ArithNoGradGuard ng;
  Tensor r = dispatch_special_binary_mps(self, other, 3u, false, "xlog1py_");
  self.copy_(r);
  return self;
}

#define DEFINE_MPS_ORTHO_POLY(NAME, OP_ID)                                  \
  Tensor NAME##_mps_kernel(const Tensor& x, const Tensor& n) {              \
    return dispatch_special_binary_mps(x, n, OP_ID, true, #NAME);           \
  }

DEFINE_MPS_ORTHO_POLY(chebyshev_polynomial_t, 4u)
DEFINE_MPS_ORTHO_POLY(chebyshev_polynomial_u, 5u)
DEFINE_MPS_ORTHO_POLY(chebyshev_polynomial_v, 6u)
DEFINE_MPS_ORTHO_POLY(chebyshev_polynomial_w, 7u)
DEFINE_MPS_ORTHO_POLY(shifted_chebyshev_polynomial_t, 8u)
DEFINE_MPS_ORTHO_POLY(shifted_chebyshev_polynomial_u, 9u)
DEFINE_MPS_ORTHO_POLY(shifted_chebyshev_polynomial_v, 10u)
DEFINE_MPS_ORTHO_POLY(shifted_chebyshev_polynomial_w, 11u)
DEFINE_MPS_ORTHO_POLY(hermite_polynomial_h, 12u)
DEFINE_MPS_ORTHO_POLY(hermite_polynomial_he, 13u)
DEFINE_MPS_ORTHO_POLY(laguerre_polynomial_l, 14u)
DEFINE_MPS_ORTHO_POLY(legendre_polynomial_p, 15u)
#undef DEFINE_MPS_ORTHO_POLY

// Forward-mode dual-number binary AD & matmul.
std::tuple<Tensor, Tensor> dispatch_forward_binary_mps(
    const Tensor& pa, const Tensor& ta, const Tensor& pb, const Tensor& tb,
    uint32_t op_id, const char* op_name) {
  if (!pa.device().is_mps() || !pb.device().is_mps() ||
      !ta.device().is_mps() || !tb.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": tensors must be on MPS device");
  }
  const DType dt = pa.dtype();
  if (!is_metal_arith_float(dt) || !is_metal_arith_float(pb.dtype())) {
    TP_THROW(TypeError,
             std::string(op_name) +
                 ": forward-mode AD kernels require Float32/Float16/BFloat16 on MPS");
  }
  if (dt != pb.dtype()) {
    TP_THROW(TypeError,
             std::string(op_name) + ": operands must share one dtype");
  }
  if (pa.shape() != pb.shape() || ta.shape() != pa.shape() ||
      tb.shape() != pb.shape()) {
    TP_THROW(RuntimeError,
             "forward AD: binary ops require matching operand/tangent shapes");
  }
  const auto shape = static_cast<std::vector<int64_t>>(pa.shape());
  Tensor r = emptyMPS(shape, dt, pa.device());
  Tensor dr = emptyMPS(shape, dt, pa.device());
  const int64_t numel = pa.numel();
  if (numel == 0) {
    return {r, dr};
  }
  if (numel > std::numeric_limits<uint32_t>::max()) {
    TP_THROW(RuntimeError, op_name, ": exceeds 32-bit element limit on MPS");
  }
  if (op_id == 4u) {
    namespace ops = tensorplay::tpx::ops;
    Tensor all_pos = ops::all(ops::gt(pa, Scalar(0.0)));
    synchronizeHostAccess();
    if (!all_pos.data_ptr<bool>()[0]) {
      TP_THROW(NotImplementedError,
               "forward_pow: requires a strictly positive base");
    }
  }
  id<MTLComputePipelineState> pso = get_cached_arith_pso(
      "forward_binary_dense_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, op_name, ": Metal kernel missing for ",
             toString(dt));
  }
  Tensor a_c = materializeForGraph(pa);
  Tensor da_c = materializeForGraph((ta.dtype() == dt) ? ta : ta.to(dt));
  Tensor b_c = materializeForGraph(pb);
  Tensor db_c = materializeForGraph((tb.dtype() == dt) ? tb : tb.to(dt));
  id<MTLBuffer> r_buf = mtlBufferOf(r);
  id<MTLBuffer> dr_buf = mtlBufferOf(dr);
  id<MTLBuffer> a_buf = mtlBufferOf(a_c);
  id<MTLBuffer> da_buf = mtlBufferOf(da_c);
  id<MTLBuffer> b_buf = mtlBufferOf(b_c);
  id<MTLBuffer> db_buf = mtlBufferOf(db_c);
  HostForwardBinaryParams params{static_cast<uint32_t>(numel), op_id};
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
      [encoder setBuffer:b_buf offset:0 atIndex:4];
      [encoder setBuffer:db_buf offset:0 atIndex:5];
      [encoder setBytes:&params length:sizeof(params) atIndex:6];
      mtl_dispatch1DJob(encoder, pso, threads);
    }
  });
  return {r, dr};
}

#define DEFINE_MPS_FORWARD_BINARY(NAME, OP_ID)                                 \
  std::tuple<Tensor, Tensor> NAME##_mps_kernel(                                \
      const Tensor& a, const Tensor& da, const Tensor& b, const Tensor& db) {  \
    return dispatch_forward_binary_mps(a, da, b, db, OP_ID, #NAME);            \
  }

DEFINE_MPS_FORWARD_BINARY(forward_add, 0u)
DEFINE_MPS_FORWARD_BINARY(forward_sub, 1u)
DEFINE_MPS_FORWARD_BINARY(forward_mul, 2u)
DEFINE_MPS_FORWARD_BINARY(forward_div, 3u)
DEFINE_MPS_FORWARD_BINARY(forward_pow, 4u)
#undef DEFINE_MPS_FORWARD_BINARY

std::tuple<Tensor, Tensor> forward_mm_mps_kernel(
    const Tensor& pa, const Tensor& ta, const Tensor& pb, const Tensor& tb) {
  namespace ops = tensorplay::tpx::ops;
  if (!pa.device().is_mps() || !pb.device().is_mps() ||
      !ta.device().is_mps() || !tb.device().is_mps()) {
    TP_THROW(RuntimeError, "forward_mm: tensors must be on MPS device");
  }
  const DType dt = pa.dtype();
  if (!is_metal_arith_float(dt) || !is_metal_arith_float(pb.dtype())) {
    TP_THROW(TypeError,
             "forward_mm: forward-mode AD kernels require Float32/Float16/BFloat16 on MPS");
  }
  if (dt != pb.dtype()) {
    TP_THROW(TypeError, "forward_mm(): operands must share one dtype");
  }
  if (pa.dim() != 2 || pb.dim() != 2 || pa.size(1) != pb.size(0)) {
    TP_THROW(RuntimeError,
             "forward_mm(): expects 2-D operands with a shared inner dimension");
  }
  if (ta.shape() != pa.shape() || tb.shape() != pb.shape()) {
    TP_THROW(RuntimeError,
             "forward_mm(): tangents must match their primals' shapes");
  }
  const int64_t M = pa.size(0);
  const int64_t K = pa.size(1);
  const int64_t N = pb.size(1);
  if (M == 0 || N == 0) {
    return {emptyMPS({M, N}, dt, pa.device()),
            emptyMPS({M, N}, dt, pa.device())};
  }
  if (K == 0) {
    Tensor r = emptyMPS({M, N}, dt, pa.device());
    Tensor dr = emptyMPS({M, N}, dt, pa.device());
    fill_kernel(r, Scalar(0.0));
    fill_kernel(dr, Scalar(0.0));
    return {r, dr};
  }
  Tensor da = (ta.dtype() == dt) ? ta : ta.to(dt);
  Tensor db = (tb.dtype() == dt) ? tb : tb.to(dt);
  Tensor r = ops::mm(pa, pb);
  Tensor dr = ops::add(ops::mm(da, pb), ops::mm(pa, db), Scalar(1));
  return {r, dr};
}

TENSORPLAY_LIBRARY_IMPL(MPS, ArithmeticKernels) {
  m.impl("add.Tensor", add_kernel);
  m.impl("add.Scalar", add_scalar_kernel);
  m.impl("add.out", add_out_kernel);
  m.impl("add_.Tensor", add_inplace_kernel);
  m.impl("add_.Scalar", add_scalar_inplace_kernel);
  m.impl("add_relu", add_relu_kernel);

  m.impl("sub.Tensor", sub_kernel);
  m.impl("sub.Scalar", sub_scalar_kernel);
  m.impl("subtract.Tensor", sub_kernel);
  m.impl("subtract.Scalar", sub_scalar_kernel);
  m.impl("sub_.Tensor", sub_inplace_kernel);
  m.impl("sub_.Scalar", sub_scalar_inplace_kernel);
  m.impl("rsub.Tensor", rsub_tensor_kernel);
  m.impl("rsub.Scalar", rsub_scalar_kernel);

  m.impl("mul.Tensor", mul_kernel);
  m.impl("mul.Scalar", mul_scalar_kernel);
  m.impl("multiply.Tensor", mul_kernel);
  m.impl("multiply.Scalar", mul_scalar_kernel);
  m.impl("mul_.Tensor", mul_inplace_kernel);
  m.impl("mul_.Scalar", mul_scalar_inplace_kernel);

  m.impl("div.Tensor", div_kernel);
  m.impl("div.Scalar", div_scalar_kernel);
  m.impl("div.Tensor_mode", div_mode_tensor_kernel);
  m.impl("div.Scalar_mode", div_mode_scalar_kernel);
  m.impl("divide.Tensor", div_kernel);
  m.impl("divide.Scalar", div_scalar_kernel);
  m.impl("divide.Tensor_mode", div_mode_tensor_kernel);
  m.impl("divide.Scalar_mode", div_mode_scalar_kernel);
  m.impl("true_divide.Tensor", div_kernel);
  m.impl("true_divide.Scalar", div_scalar_kernel);
  m.impl("floor_divide", floor_divide_kernel);
  m.impl("floor_divide.Scalar", floor_divide_scalar_kernel);
  m.impl("floor_divide_.Tensor", floor_divide_inplace_kernel);
  m.impl("div_.Tensor", div_inplace_kernel);
  m.impl("div_.Scalar", div_scalar_inplace_kernel);

  m.impl("pow.Tensor_Tensor", pow_tensor_tensor_kernel);
  m.impl("pow.Tensor_Scalar", pow_scalar_kernel);
  m.impl("pow.Scalar", pow_scalar_tensor_kernel);
  m.impl("pow_.Tensor", pow_tensor_inplace_kernel);
  m.impl("pow_.Scalar", pow_scalar_inplace_kernel);
  m.impl("float_power_.Scalar", float_power_scalar_inplace_kernel);
  m.impl("float_power_.Tensor", float_power_tensor_inplace_kernel);

  m.impl("remainder.Tensor", remainder_tensor_kernel);
  m.impl("remainder.Scalar", remainder_scalar_kernel);
  m.impl("remainder.Scalar_Tensor", remainder_scalar_tensor_kernel);
  m.impl("fmod.Tensor", fmod_tensor_kernel);
  m.impl("fmod.Scalar", fmod_scalar_kernel);

  m.impl("maximum", maximum_kernel);
  m.impl("minimum", minimum_kernel);
  m.impl("fmax", fmax_kernel);
  m.impl("fmin", fmin_kernel);

  m.impl("atan2", atan2_kernel);
  m.impl("atan2_", atan2_inplace_kernel);
  m.impl("arctan2_", atan2_inplace_kernel);
  m.impl("hypot", hypot_kernel);
  m.impl("hypot_", hypot_inplace_kernel);

  m.impl("copysign.Tensor", copysign_tensor_kernel);
  m.impl("copysign.Scalar", copysign_scalar_kernel);
  m.impl("logaddexp", logaddexp_kernel);
  m.impl("logaddexp2", logaddexp2_kernel);
  m.impl("heaviside", heaviside_kernel);
  m.impl("heaviside_", heaviside_inplace_kernel);
  m.impl("nextafter", nextafter_kernel);
  m.impl("nextafter_", nextafter_inplace_kernel);
  m.impl("gcd", gcd_kernel);
  m.impl("gcd_", gcd_inplace_kernel);
  m.impl("lcm", lcm_kernel);
  m.impl("lcm_", lcm_inplace_kernel);
  m.impl("lerp", lerp_scalar_kernel);
  m.impl("lerp.Tensor", lerp_tensor_kernel);
  m.impl("lerp_.Scalar", lerp_scalar_inplace_kernel);
  m.impl("lerp_.Tensor", lerp_tensor_inplace_kernel);
  m.impl("squared_difference", squared_difference_kernel);
  m.impl("fused_mul_add", fused_mul_add_kernel);
  m.impl("fused_mul_add.Scalar", fused_mul_add_scalar_kernel);

  m.impl("addcmul", addcmul_kernel);
  m.impl("addcmul_", addcmul_inplace_kernel);
  m.impl("addcdiv", addcdiv_kernel);
  m.impl("addcdiv_", addcdiv_inplace_kernel);

  m.impl("gammainc", gammainc_mps_kernel);
  m.impl("igamma", gammainc_mps_kernel);
  m.impl("igamma.out", igamma_out_mps_kernel);
  m.impl("igamma_", igamma_inplace_mps_kernel);
  m.impl("gammaincc", gammaincc_mps_kernel);
  m.impl("igammac", gammaincc_mps_kernel);
  m.impl("igammac.out", igammac_out_mps_kernel);
  m.impl("igammac_", igammac_inplace_mps_kernel);
  m.impl("zeta", zeta_mps_kernel);
  m.impl("xlog1py", xlog1py_mps_kernel);
  m.impl("xlog1py.OutTensor", xlog1py_out_mps_kernel);
  m.impl("xlog1py_", xlog1py_inplace_mps_kernel);
  m.impl("chebyshev_polynomial_t", chebyshev_polynomial_t_mps_kernel);
  m.impl("chebyshev_polynomial_u", chebyshev_polynomial_u_mps_kernel);
  m.impl("chebyshev_polynomial_v", chebyshev_polynomial_v_mps_kernel);
  m.impl("chebyshev_polynomial_w", chebyshev_polynomial_w_mps_kernel);
  m.impl("shifted_chebyshev_polynomial_t",
         shifted_chebyshev_polynomial_t_mps_kernel);
  m.impl("shifted_chebyshev_polynomial_u",
         shifted_chebyshev_polynomial_u_mps_kernel);
  m.impl("shifted_chebyshev_polynomial_v",
         shifted_chebyshev_polynomial_v_mps_kernel);
  m.impl("shifted_chebyshev_polynomial_w",
         shifted_chebyshev_polynomial_w_mps_kernel);
  m.impl("hermite_polynomial_h", hermite_polynomial_h_mps_kernel);
  m.impl("hermite_polynomial_he", hermite_polynomial_he_mps_kernel);
  m.impl("laguerre_polynomial_l", laguerre_polynomial_l_mps_kernel);
  m.impl("legendre_polynomial_p", legendre_polynomial_p_mps_kernel);

  m.impl("forward_add", forward_add_mps_kernel);
  m.impl("forward_sub", forward_sub_mps_kernel);
  m.impl("forward_mul", forward_mul_mps_kernel);
  m.impl("forward_div", forward_div_mps_kernel);
  m.impl("forward_pow", forward_pow_mps_kernel);
  m.impl("forward_mm", forward_mm_mps_kernel);
}

} // namespace mps
} // namespace tensorplay