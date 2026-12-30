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

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"

#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace mps {

// Defined in FactoryKernels.mm.
Tensor& fill_kernel(Tensor& self, const Scalar& value);

// Defined in ScanSortKernels.mm.
std::tuple<Tensor, Tensor> sort_kernel(const Tensor& self, int64_t dim,
                                       bool descending);

namespace {

// Matches ColReduceParams in RowReduce.metal.
struct HostColReduceParams {
  uint32_t rows;
  uint32_t cols;
  uint32_t splits;
  float divisor;
};

id<MTLComputePipelineState> get_cached_reduce_pso(const std::string& name) {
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

struct ColSumPsoSlot {
  bool resolved = false;
  id<MTLComputePipelineState> scalar = nil;
  id<MTLComputePipelineState> scalar_part = nil;
  id<MTLComputePipelineState> scalar_fin = nil;
  id<MTLComputePipelineState> vec4 = nil;
  id<MTLComputePipelineState> vec4_part = nil;
  id<MTLComputePipelineState> vec4_fin = nil;
};

const ColSumPsoSlot& get_col_sum_psos(DType dt) {
  thread_local ColSumPsoSlot slots[3];
  const int idx = (dt == DType::Float32) ? 0 : (dt == DType::Float16 ? 1 : 2);
  ColSumPsoSlot& s = slots[idx];
  if (!s.resolved) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    s.scalar = get_cached_reduce_pso("colsum_" + dt_str);
    s.scalar_part = get_cached_reduce_pso("colsum_part_" + dt_str);
    s.scalar_fin = get_cached_reduce_pso(
        (dt == DType::Float32) ? "colsum_float" : ("colsum_f32_to_" + dt_str));
    s.vec4 = get_cached_reduce_pso("colsum_vec4_" + dt_str);
    s.vec4_part = get_cached_reduce_pso("colsum_vec4_part_" + dt_str);
    s.vec4_fin = get_cached_reduce_pso(
        (dt == DType::Float32) ? "colsum_vec4_float"
                               : ("colsum_vec4_f32_to_" + dt_str));
    s.resolved = true;
  }
  return s;
}

// Native Metal leading-axes (column) sum/mean reduction for bias gradients
// (`dY.sum(dim=0)` / `dY.sum(dim=(0, 1))`) and outer-dim averages.
std::optional<Tensor> colSumShader(const Tensor& self,
                                   const std::vector<int64_t>& axes,
                                   const std::vector<int64_t>& out_shape,
                                   float divisor) {
  if (axes.empty() || static_cast<int64_t>(axes.size()) >= self.dim()) {
    return std::nullopt;
  }
  for (size_t i = 0; i < axes.size(); ++i) {
    if (axes[i] != static_cast<int64_t>(i)) {
      return std::nullopt;
    }
  }
  if (!self.device().is_mps() ||
      (self.dtype() != DType::Float32 && self.dtype() != DType::Float16 &&
       self.dtype() != DType::BFloat16)) {
    return std::nullopt;
  }
  const auto in_shape = static_cast<std::vector<int64_t>>(self.shape());
  int64_t rows = 1;
  for (size_t i = 0; i < axes.size(); ++i) {
    rows *= in_shape[i];
  }
  int64_t cols = 1;
  for (int64_t i = static_cast<int64_t>(axes.size()); i < self.dim(); ++i) {
    cols *= in_shape[i];
  }
  if (rows <= 0 || cols <= 0 ||
      rows > std::numeric_limits<uint32_t>::max() ||
      cols > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }

  Tensor self_c = materializeForGraph(self);
  Tensor output = emptyMPS(out_shape, self.dtype(), self.device());
  const ColSumPsoSlot& psos = get_col_sum_psos(self.dtype());
  const bool use_vec4 = ((cols & 3) == 0) && (psos.vec4 != nil);
  const uint32_t col_tiles = use_vec4
      ? static_cast<uint32_t>((cols + 127) / 128)
      : static_cast<uint32_t>((cols + 31) / 32);

  // Two-stage split-R reduction when rows is large and column tiles alone
  // cannot saturate all GPU cores (128-col vec4 tiles need fewer column TGs).
  const bool use_two_stage = use_vec4
      ? (rows >= 512 && col_tiles < 32 && psos.vec4_part != nil && psos.vec4_fin != nil)
      : (rows >= 2048 && col_tiles < 16 && psos.scalar_part != nil && psos.scalar_fin != nil);
  MPSStream* stream = getCurrentMPSStream();

  if (!use_two_stage) {
    id<MTLComputePipelineState> pso = use_vec4 ? psos.vec4 : psos.scalar;
    if (!pso) {
      return std::nullopt;
    }
    id<MTLBuffer> in_buf = mtlBufferOf(self_c);
    id<MTLBuffer> out_buf = mtlBufferOf(output);
    HostColReduceParams params{static_cast<uint32_t>(rows),
                               static_cast<uint32_t>(cols), 1u, divisor};
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:out_buf offset:0 atIndex:0];
        [encoder setBuffer:in_buf offset:0 atIndex:1];
        [encoder setBytes:&params length:sizeof(params) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(col_tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    });
    return output;
  }

  id<MTLComputePipelineState> pso_part =
      use_vec4 ? psos.vec4_part : psos.scalar_part;
  id<MTLComputePipelineState> pso_fin =
      use_vec4 ? psos.vec4_fin : psos.scalar_fin;
  if (!pso_part || !pso_fin) {
    return std::nullopt;
  }
  const int64_t target_splits = std::max<int64_t>(4, (96 + col_tiles - 1) / std::max<uint32_t>(1u, col_tiles));
  const uint32_t splits = static_cast<uint32_t>(
      std::min<int64_t>(32, std::min<int64_t>(target_splits, std::max<int64_t>(2, rows / 128))));
  Tensor partials =
      emptyMPS({static_cast<int64_t>(splits), cols}, DType::Float32, self.device());
  id<MTLBuffer> in_buf = mtlBufferOf(self_c);
  id<MTLBuffer> part_buf = mtlBufferOf(partials);
  id<MTLBuffer> out_buf = mtlBufferOf(output);
  HostColReduceParams p1{static_cast<uint32_t>(rows),
                         static_cast<uint32_t>(cols), splits, 0.0f};
  HostColReduceParams p2{splits, static_cast<uint32_t>(cols), 1u, divisor};
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso_part];
      [encoder setBuffer:part_buf offset:0 atIndex:0];
      [encoder setBuffer:in_buf offset:0 atIndex:1];
      [encoder setBytes:&p1 length:sizeof(p1) atIndex:2];
      [encoder dispatchThreadgroups:MTLSizeMake(col_tiles, splits, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [encoder setComputePipelineState:pso_fin];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:part_buf offset:0 atIndex:1];
      [encoder setBytes:&p2 length:sizeof(p2) atIndex:2];
      [encoder dispatchThreadgroups:MTLSizeMake(col_tiles, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  return output;
}

enum class ReductionKind { SUM, PROD, MEAN, MAX, MIN, ALL, ANY };

DType resolve_sum_dtype(DType dtype, DType self_dtype) {
  DType out_dtype = dtype;
  if (out_dtype == DType::Undefined) {
    out_dtype = self_dtype;
    if (isIntegralType(self_dtype, true)) {
      out_dtype = DType::Int64;
    }
  }
  return out_dtype;
}

DType resolve_mean_dtype(DType dtype, DType self_dtype) {
  if (dtype != DType::Undefined) {
    return dtype;
  }
  return isFloatingOrComplexType(self_dtype) ? self_dtype : DType::Float32;
}

// Narrow floating types accumulate in float32 to avoid overflow.
DType accumulation_dtype(DType out_dtype) {
  return isReducedFloatingType(out_dtype) ? DType::Float32 : out_dtype;
}

std::vector<int64_t> normalize_dims(const std::vector<int64_t>& dims,
                                    int64_t ndim) {
  std::vector<int64_t> result;
  for (int64_t d : dims) {
    int64_t nd = d < 0 ? d + ndim : d;
    if (nd < 0 || nd >= ndim) {
      TP_THROW(IndexError, "Dimension out of range (expected to be in range [",
               -ndim, ", ", ndim - 1, "], but got ", d, ")");
    }
    result.push_back(nd);
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

std::vector<int64_t> compute_out_shape(
    const std::vector<int64_t>& in_shape,
    const std::vector<int64_t>& axes, bool keepdim) {
  const std::set<int64_t> axes_set(axes.begin(), axes.end());
  std::vector<int64_t> out;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    if (axes_set.count(static_cast<int64_t>(i)) != 0) {
      if (keepdim) out.push_back(1);
    } else {
      out.push_back(in_shape[i]);
    }
  }
  return out;
}

// Executes a reduction over `dims` (empty = all dims). `out_dtype` is the
// storage dtype of the result; `acc_dtype` is the dtype the graph reduces in.
Tensor reductionOp(const Tensor& self, const std::vector<int64_t>& dims,
                   bool keepdim, DType out_dtype, DType acc_dtype,
                   ReductionKind kind) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "MPS reduction requires input on the MPS device");
  }
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  std::vector<int64_t> axes = normalize_dims(dims, self.dim());
  if (axes.empty()) {
    // Reducing over an empty dim list means "reduce all dimensions".
    for (int64_t i = 0; i < self.dim(); ++i) {
      axes.push_back(i);
    }
  }
  const std::vector<int64_t> out_shape =
      compute_out_shape(in_shape, axes, keepdim);

  // A 0-d input reduced over all dims is just a dtype conversion/copy.
  if (self.dim() == 0) {
    return self.dtype() == out_dtype ? self.clone() : self.to(out_dtype);
  }

  if (self.numel() == 0) {
    switch (kind) {
      case ReductionKind::SUM: {
        Tensor out = Tensor(out_shape, out_dtype, self.device());
        fill_kernel(out, 0);
        return out;
      }
      case ReductionKind::PROD: {
        Tensor out = Tensor(out_shape, out_dtype, self.device());
        fill_kernel(out, 1);
        return out;
      }
      case ReductionKind::MEAN: {
        Tensor out = Tensor(out_shape, out_dtype, self.device());
        fill_kernel(out, std::numeric_limits<float>::quiet_NaN());
        return out;
      }
      case ReductionKind::ALL: {
        Tensor out = Tensor(out_shape, DType::Bool, self.device());
        fill_kernel(out, true);
        return out;
      }
      case ReductionKind::ANY: {
        Tensor out = Tensor(out_shape, DType::Bool, self.device());
        fill_kernel(out, false);
        return out;
      }
      default:
        TP_THROW(RuntimeError,
                 "Expected reduction dim to be specified for input.numel() == 0");
    }
  }

  const bool float_reduce =
      (self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
       self.dtype() == DType::BFloat16) &&
      out_dtype == self.dtype() &&
      (acc_dtype == DType::Float32 || acc_dtype == self.dtype());

  // Full-tensor reduction over long contiguous float/half/bfloat operands
  // splits across SIMD groups with FP32 partials before the final fold.
  if (static_cast<int64_t>(axes.size()) == self.dim() && float_reduce) {
    if (kind == ReductionKind::SUM || kind == ReductionKind::MEAN) {
      const float divisor = kind == ReductionKind::MEAN
                                ? static_cast<float>(self.numel())
                                : 0.0f;
      if (auto result = chunkedRowSumShader(self, out_shape, divisor)) {
        return *result;
      }
    } else if (kind == ReductionKind::MAX || kind == ReductionKind::MIN) {
      if (auto result = chunkedRowExtremumShader(
              self, out_shape, kind == ReductionKind::MAX)) {
        return *result;
      }
    }
  }

  // Last-axis reduction over float/half/bfloat operands accumulates in FP32
  // using one SIMD group per row.
  if (axes.size() == 1 && axes.front() == self.dim() - 1 && float_reduce &&
      (kind == ReductionKind::SUM || kind == ReductionKind::MEAN)) {
    const float divisor = kind == ReductionKind::MEAN
                              ? static_cast<float>(in_shape.back())
                              : 0.0f;
    if (auto result = rowSumShader(self, out_shape, divisor)) {
      return *result;
    }
  }

  // Leading-axes reduction over float/half/bfloat operands (e.g. nn.Linear
  // bias grad `dY.sum(dim=0)` or `dY.sum(dim=(0, 1))`, `mean(dim=0)`).
  if (float_reduce &&
      (kind == ReductionKind::SUM || kind == ReductionKind::MEAN) &&
      static_cast<int64_t>(axes.size()) < self.dim() && axes.front() == 0) {
    int64_t reduced_rows = 1;
    for (int64_t a : axes) {
      reduced_rows *= in_shape[a];
    }
    const float divisor = kind == ReductionKind::MEAN
                              ? static_cast<float>(reduced_rows)
                              : 0.0f;
    if (auto result = colSumShader(self, axes, out_shape, divisor)) {
      return *result;
    }
  }

  if (axes.size() == 1 && axes.front() == self.dim() - 1) {
    if ((kind == ReductionKind::MAX || kind == ReductionKind::MIN) &&
        float_reduce) {
      if (auto result = rowExtremumShader(
              self, out_shape, kind == ReductionKind::MAX)) {
        return *result;
      }
    }
    if ((kind == ReductionKind::ALL || kind == ReductionKind::ANY) &&
        out_dtype == DType::Bool) {
      if (auto result = rowPredicateShader(
              self, out_shape, kind == ReductionKind::ALL)) {
        return *result;
      }
    }
  }

  Tensor self_c = materializeForGraph(self);
  Tensor output = Tensor(out_shape, out_dtype, self.device());
  if (output.numel() == 0) {
    return output;
  }

  // A partial reduction keeps the rank of its input and leaves a size-1
  // dimension where each reduced axis was, so its result is written straight
  // into a buffer described with that shape and nothing stands between the
  // reduction and the write.  The squeezed shape the caller asked for holds the
  // same elements in the same order, which is why one graph serves keepdim
  // either way.
  // A reduction over an array of two or more axes faults on the macOS 14
  // runtime, so those reduce one axis at a time, highest axis first; the rank is
  // kept, so the axes of the input still name the same dimensions one after
  // another.  A reduction over every axis leaves no rank of its own and is
  // reshaped up to the shape asked for.
  const bool reduce_all = (static_cast<int64_t>(axes.size()) == self.dim());
  const bool array_form =
      !reduce_all && axes.size() == 1 &&
      (kind == ReductionKind::SUM || kind == ReductionKind::PROD ||
       kind == ReductionKind::MEAN || kind == ReductionKind::ALL ||
       kind == ReductionKind::ANY);
  const std::vector<int64_t> apparent_shape =
      compute_out_shape(in_shape, axes, true);
  std::vector<int64_t> graph_shape =
      out_shape.empty() ? std::vector<int64_t>{1} : out_shape;
  if (!reduce_all) {
    graph_shape = apparent_shape;
  }

  // The graph depends on the input shape, the axes actually reduced, the shape
  // its result is written with, the dtypes and the kind, so the same reduction
  // on later batches reuses it.
  const std::string key =
      "reduce|" + shapeKey(in_shape) + "|" + shapeKey(axes) + "|" +
      shapeKey(graph_shape) + "|" + dtypeKey(self_c.dtype()) + "|" +
      dtypeKey(acc_dtype) + "|" + dtypeKey(out_dtype) + "|" +
      std::to_string(static_cast<int>(kind));

  @autoreleasepool {
    MPSShape* inShape = getMPSShape(in_shape);
    const MPSDataType in_dt = getMPSDataType(self_c.dtype());
    const MPSDataType acc_dt = getMPSDataType(acc_dtype);
    const MPSDataType out_dt = getMPSDataType(out_dtype);

    CachedGraph* entry = findCachedGraph(key);
    if (entry == nullptr) {
      MPSGraph* graph = [[MPSGraph alloc] init];

      MPSGraphTensor* x = [graph placeholderWithShape:inShape
                                            dataType:in_dt
                                                 name:@"x"];
      MPSGraphTensor* xc = (self_c.dtype() == acc_dtype)
          ? x
          : [graph castTensor:x toType:acc_dt name:@"cast_in"];

      MPSGraphTensor* reduced = nil;
      NSMutableArray<NSNumber*>* axesArray =
          [NSMutableArray arrayWithCapacity:axes.size()];
      for (int64_t a : axes) {
        [axesArray addObject:@(a)];
      }
      // A reduction over one axis takes the axes array; a reduction over every
      // axis takes the nil-axes form, because an explicit all-axes reduction is
      // not reliable on older SDKs; the rest take one axis at a time, highest
      // axis first, each keeping the rank of the tensor before it.
      switch (kind) {
        case ReductionKind::SUM:
        case ReductionKind::PROD:
        case ReductionKind::MEAN: {
          if (array_form) {
            if (kind == ReductionKind::SUM) {
              reduced =
                  [graph reductionSumWithTensor:xc axes:axesArray name:nil];
            } else if (kind == ReductionKind::PROD) {
              reduced =
                  [graph reductionProductWithTensor:xc axes:axesArray name:nil];
            } else {
              reduced = [graph meanOfTensor:xc axes:axesArray name:nil];
            }
          } else if (reduce_all) {
            if (kind == ReductionKind::SUM) {
              reduced = [graph reductionSumWithTensor:xc axes:nil name:nil];
            } else if (kind == ReductionKind::PROD) {
              reduced = [graph reductionProductWithTensor:xc axes:nil name:nil];
            } else {
              reduced = [graph meanOfTensor:xc axes:nil name:nil];
            }
          } else {
            reduced = xc;
            for (NSNumber* axis in [axesArray reverseObjectEnumerator]) {
              if (kind == ReductionKind::SUM) {
                reduced = [graph reductionSumWithTensor:reduced
                                             axis:[axis integerValue]
                                                 name:nil];
              } else if (kind == ReductionKind::PROD) {
                reduced = [graph reductionProductWithTensor:reduced
                                                      axis:[axis integerValue]
                                                      name:nil];
              } else {
                reduced = [graph meanOfTensor:reduced
                                         axes:@[ axis ]
                                         name:nil];
              }
            }
          }
          break;
        }
        case ReductionKind::MAX:
        case ReductionKind::MIN: {
          // MIN is computed as -MAX(-x) so only the maximum selector is
          // required.  The maximum selector is taken over one axis at a time:
          // an array of axes is not accepted by it.
          reduced = xc;
          if (kind == ReductionKind::MIN) {
            reduced = [graph negativeWithTensor:reduced name:nil];
          }
          for (NSNumber* axis in [axesArray reverseObjectEnumerator]) {
            reduced = [graph reductionMaximumWithTensor:reduced
                                                  axis:[axis integerValue]
                                                  name:nil];
          }
          if (kind == ReductionKind::MIN) {
            reduced = [graph negativeWithTensor:reduced name:nil];
          }
          break;
        }
        case ReductionKind::ALL:
        case ReductionKind::ANY: {
          // Cast to bool first, then reduce with the logical selectors: over the
          // axes array for one axis, one axis at a time for the rest.
          const MPSDataType bool_dt = MPSDataTypeBool;
          reduced = ([xc dataType] == bool_dt)
              ? xc
              : [graph castTensor:xc toType:bool_dt name:@"cast_bool"];
          if (array_form) {
            reduced = kind == ReductionKind::ALL
                ? [graph reductionAndWithTensor:reduced
                                           axes:axesArray
                                           name:nil]
                : [graph reductionOrWithTensor:reduced
                                          axes:axesArray
                                          name:nil];
          } else {
            for (NSNumber* axis in [axesArray reverseObjectEnumerator]) {
              if (kind == ReductionKind::ALL) {
                reduced = [graph reductionAndWithTensor:reduced
                                                   axis:[axis integerValue]
                                                   name:nil];
              } else {
                reduced = [graph reductionOrWithTensor:reduced
                                                  axis:[axis integerValue]
                                                  name:nil];
              }
            }
          }
          break;
        }
      }

      MPSGraphTensor* outTensor = reduced;
      if (reduce_all && !out_shape.empty()) {
        outTensor = [graph reshapeTensor:reduced
                                withShape:getMPSShape(graph_shape)
                                     name:nil];
      }
      outTensor = ([outTensor dataType] == out_dt)
          ? outTensor
          : [graph castTensor:outTensor toType:out_dt name:@"cast_out"];

      entry = new CachedGraph{graph, [x retain], nil, nil,
                              [outTensor retain]};
      storeCachedGraph(key, entry);
      entry = findCachedGraph(key);
    }

    id<MTLBuffer> inBuf = mtlBufferOf(self_c);
    id<MTLBuffer> outBuf = mtlBufferOf(output);
    MPSGraphTensorData* inData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:inBuf
                                                shape:inShape
                                             dataType:in_dt] autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:outBuf
                                                shape:getMPSShape(graph_shape)
                                             dataType:out_dt] autorelease];
    NSDictionary* feeds = @{entry->input0 : inData};
    NSDictionary* results = @{entry->result : outData};
    getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                          SyncType::COMMIT_ADAPTIVE);
  }
  return output;
}

} // namespace

// ---------------------------------------------------------------------------
// sum / mean (including ComplexFloat / ComplexHalf via view_as_real)
// ---------------------------------------------------------------------------

namespace {

Tensor complex_sum_mean_mps(const Tensor& self, const std::vector<int64_t>& dims,
                            bool keepdim, DType out_dtype, bool is_mean) {
  namespace ops = tensorplay::tpx::ops;
  DType comp_dt;
  if (out_dtype == DType::ComplexHalf) {
    comp_dt = DType::Float16;
  } else if (out_dtype == DType::ComplexFloat) {
    comp_dt = DType::Float32;
  } else {
    TP_THROW(NotImplementedError, "MPS reduction does not support dtype ",
             toString(out_dtype));
  }
  if (!isComplexType(self.dtype())) {
    Tensor re = reductionOp(self, dims, keepdim, comp_dt,
                            accumulation_dtype(comp_dt),
                            is_mean ? ReductionKind::MEAN : ReductionKind::SUM);
    Tensor im = Tensor(static_cast<std::vector<int64_t>>(re.shape()), comp_dt,
                       self.device());
    fill_kernel(im, Scalar(0.0));
    return ops::view_as_complex(ops::stack({re, im}, -1).contiguous());
  }
  Tensor phys = self.unsafeGetTensorImpl()->is_conj()
                    ? ops::conj_physical(self)
                    : self;
  if (self.dim() == 0) {
    if (phys.dtype() == out_dtype) {
      return phys.clone();
    }
    Tensor vr = ops::view_as_real(phys).to(comp_dt);
    return ops::view_as_complex(vr.contiguous());
  }
  std::vector<int64_t> axes = normalize_dims(dims, self.dim());
  if (axes.empty()) {
    for (int64_t i = 0; i < self.dim(); ++i) {
      axes.push_back(i);
    }
  }
  Tensor vr = ops::view_as_real(phys);
  Tensor reduced = reductionOp(vr, axes, keepdim, comp_dt,
                               accumulation_dtype(comp_dt),
                               is_mean ? ReductionKind::MEAN
                                       : ReductionKind::SUM);
  return ops::view_as_complex(reduced.contiguous());
}

} // namespace

Tensor sum_kernel(const Tensor& self, DType dtype) {
  const DType out_dtype = resolve_sum_dtype(dtype, self.dtype());
  if (isComplexType(self.dtype()) || isComplexType(out_dtype)) {
    return complex_sum_mean_mps(self, {}, false, out_dtype, false);
  }
  const DType acc_dtype = accumulation_dtype(out_dtype);
  return reductionOp(self, {}, false, out_dtype, acc_dtype, ReductionKind::SUM);
}

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims,
                      bool keepdim, DType dtype) {
  const DType out_dtype = resolve_sum_dtype(dtype, self.dtype());
  if (isComplexType(self.dtype()) || isComplexType(out_dtype)) {
    return complex_sum_mean_mps(self, dims, keepdim, out_dtype, false);
  }
  const DType acc_dtype = accumulation_dtype(out_dtype);
  return reductionOp(self, dims, keepdim, out_dtype, acc_dtype,
                     ReductionKind::SUM);
}

Tensor mean_kernel(const Tensor& self, DType dtype) {
  const DType out_dtype = resolve_mean_dtype(dtype, self.dtype());
  if (isComplexType(self.dtype()) || isComplexType(out_dtype)) {
    return complex_sum_mean_mps(self, {}, false, out_dtype, true);
  }
  const DType acc_dtype = accumulation_dtype(out_dtype);
  return reductionOp(self, {}, false, out_dtype, acc_dtype,
                     ReductionKind::MEAN);
}

Tensor mean_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims,
                       bool keepdim, DType dtype) {
  const DType out_dtype = resolve_mean_dtype(dtype, self.dtype());
  if (isComplexType(self.dtype()) || isComplexType(out_dtype)) {
    return complex_sum_mean_mps(self, dims, keepdim, out_dtype, true);
  }
  const DType acc_dtype = accumulation_dtype(out_dtype);
  return reductionOp(self, dims, keepdim, out_dtype, acc_dtype,
                     ReductionKind::MEAN);
}

// ---------------------------------------------------------------------------
// max / min
// ---------------------------------------------------------------------------

Tensor max_kernel(const Tensor& self) {
  return reductionOp(self, {}, false, self.dtype(), self.dtype(),
                     ReductionKind::MAX);
}

Tensor min_kernel(const Tensor& self) {
  return reductionOp(self, {}, false, self.dtype(), self.dtype(),
                     ReductionKind::MIN);
}

// ---------------------------------------------------------------------------
// prod
// ---------------------------------------------------------------------------

Tensor prod_kernel(const Tensor& self, DType dtype) {
  const DType out_dtype = resolve_sum_dtype(dtype, self.dtype());
  const DType acc_dtype = accumulation_dtype(out_dtype);
  return reductionOp(self, {}, false, out_dtype, acc_dtype,
                     ReductionKind::PROD);
}

Tensor prod_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims,
                       bool keepdim, DType dtype) {
  const DType out_dtype = resolve_sum_dtype(dtype, self.dtype());
  const DType acc_dtype = accumulation_dtype(out_dtype);
  return reductionOp(self, dims, keepdim, out_dtype, acc_dtype,
                     ReductionKind::PROD);
}

// ---------------------------------------------------------------------------
// amax / amin
// ---------------------------------------------------------------------------

Tensor amax_kernel(const Tensor& self, const std::vector<int64_t>& dims,
                   bool keepdim) {
  return reductionOp(self, dims, keepdim, self.dtype(), self.dtype(),
                     ReductionKind::MAX);
}

Tensor amin_kernel(const Tensor& self, const std::vector<int64_t>& dims,
                   bool keepdim) {
  return reductionOp(self, dims, keepdim, self.dtype(), self.dtype(),
                     ReductionKind::MIN);
}

// ---------------------------------------------------------------------------
// all / any
// ---------------------------------------------------------------------------

Tensor all_kernel(const Tensor& self) {
  return reductionOp(self, {}, false, DType::Bool, DType::Bool,
                     ReductionKind::ALL);
}

Tensor all_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims,
                      bool keepdim) {
  return reductionOp(self, dims, keepdim, DType::Bool, DType::Bool,
                     ReductionKind::ALL);
}

Tensor all_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim) {
  return all_dim_kernel(self, std::vector<int64_t>{dim}, keepdim);
}

Tensor any_kernel(const Tensor& self) {
  return reductionOp(self, {}, false, DType::Bool, DType::Bool,
                     ReductionKind::ANY);
}

Tensor any_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims,
                      bool keepdim) {
  return reductionOp(self, dims, keepdim, DType::Bool, DType::Bool,
                     ReductionKind::ANY);
}

Tensor any_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim) {
  return any_dim_kernel(self, std::vector<int64_t>{dim}, keepdim);
}

// ---------------------------------------------------------------------------
// var / std
// ---------------------------------------------------------------------------

// Computes variance (or std when `is_std`) over `dims` (empty = all dims).
// The biased variance is taken from the variance selector when one axis is
// reduced and from the E[x^2] - E[x]^2 sums when several are; Bessel's
// correction is applied afterwards as a multiplication by
// N / (N - correction) (N = number of reduced elements).
Tensor varStdOp(const Tensor& self, const std::vector<int64_t>& dims,
                bool keepdim, int64_t correction, bool is_std) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "MPS var/std requires input on the MPS device");
  }
  if (!isFloatingType(self.dtype()) && !isComplexType(self.dtype())) {
    TP_THROW(RuntimeError,
             "std and var only support floating point and complex dtypes");
  }
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  std::vector<int64_t> axes = normalize_dims(dims, self.dim());
  if (axes.empty()) {
    for (int64_t i = 0; i < self.dim(); ++i) {
      axes.push_back(i);
    }
  }
  const std::vector<int64_t> out_shape =
      compute_out_shape(in_shape, axes, keepdim);

  // A 0-d input reduced over all dims: var of a single value with
  // correction 0 is 0; with any correction it is NaN (0/0).
  if (self.dim() == 0) {
    Tensor out = Tensor(out_shape, self.dtype(), self.device());
    if (correction == 0) {
      fill_kernel(out, 0);
    } else {
      fill_kernel(out, std::numeric_limits<float>::quiet_NaN());
    }
    return out;
  }

  if (self.numel() == 0) {
    Tensor out = Tensor(out_shape, self.dtype(), self.device());
    if (out.numel() > 0) {
      fill_kernel(out, std::numeric_limits<float>::quiet_NaN());
    }
    return out;
  }

  int64_t correction_n = 1;
  for (int64_t a : axes) {
    correction_n *= in_shape[a];
  }
  const int64_t dof_i = std::max<int64_t>(0, correction_n - correction);
  const double bessel =
      static_cast<double>(correction_n) / static_cast<double>(dof_i);
  // (inf when dof == 0)

  if (axes.size() == 1 && axes.front() == self.dim() - 1) {
    if (auto result = rowVarStdShader(self, out_shape, correction, is_std)) {
      return *result;
    }
  }

  Tensor self_c = materializeForGraph(self);
  Tensor output = Tensor(out_shape, self.dtype(), self.device());
  if (output.numel() == 0) {
    return output;
  }

  const bool reduce_all = (static_cast<int64_t>(axes.size()) == self.dim());
  const bool one_axis = (!reduce_all && axes.size() == 1);
  const std::vector<int64_t> apparent_shape =
      compute_out_shape(in_shape, axes, true);
  const std::vector<int64_t> graph_shape =
      reduce_all ? (out_shape.empty() ? std::vector<int64_t>{1} : out_shape)
                 : apparent_shape;

  const std::string key = graphKey(
      is_std ? "std" : "var",
      {shapeKey(in_shape), shapeKey(axes), shapeKey(graph_shape),
       dtypeKey(self_c.dtype()), std::to_string(correction)});

  @autoreleasepool {
    MPSShape* inShape = getMPSShape(in_shape);
    const MPSDataType dt = getMPSDataType(self_c.dtype());

    CachedGraph* entry = findCachedGraph(key);
    if (entry == nullptr) {
      MPSGraph* graph = [[MPSGraph alloc] init];
      MPSGraphTensor* x = [graph placeholderWithShape:inShape
                                            dataType:dt
                                                 name:@"x"];
      NSMutableArray<NSNumber*>* axesArray =
          [NSMutableArray arrayWithCapacity:axes.size()];
      for (int64_t a : axes) {
        [axesArray addObject:@(a)];
      }
      MPSGraphTensor* variance = nil;
      if (reduce_all) {
        variance = [graph varianceOfTensor:x axes:nil name:nil];
      } else if (one_axis) {
        variance = [graph varianceOfTensor:x axes:axesArray name:nil];
      } else {
        const int64_t count = correction_n;
        MPSGraphTensor* sum = x;
        MPSGraphTensor* sumsq = [graph multiplicationWithPrimaryTensor:x
                                                       secondaryTensor:x
                                                                  name:nil];
        for (NSNumber* axis in [axesArray reverseObjectEnumerator]) {
          sum = [graph reductionSumWithTensor:sum
                                         axis:[axis integerValue]
                                         name:nil];
          sumsq = [graph reductionSumWithTensor:sumsq
                                           axis:[axis integerValue]
                                           name:nil];
        }
        MPSGraphTensor* countT = [graph constantWithScalar:(double)count
                                                  shape:@[ @1 ]
                                               dataType:dt];
        MPSGraphTensor* mean = [graph divisionWithPrimaryTensor:sum
                                                secondaryTensor:countT
                                                           name:nil];
        MPSGraphTensor* meanSq = [graph multiplicationWithPrimaryTensor:mean
                                                         secondaryTensor:mean
                                                                    name:nil];
        MPSGraphTensor* meanSqTerm =
            [graph divisionWithPrimaryTensor:sumsq
                             secondaryTensor:countT
                                        name:nil];
        variance = [graph subtractionWithPrimaryTensor:meanSqTerm
                                       secondaryTensor:meanSq
                                                  name:nil];
      }
      MPSGraphTensor* corrected = variance;
      if (correction != 0) {
        MPSGraphTensor* besselTensor =
            [graph constantWithScalar:bessel
                                shape:@[ @1 ]
                             dataType:dt];
        corrected = [graph multiplicationWithPrimaryTensor:variance
                                           secondaryTensor:besselTensor
                                                      name:nil];
      }
      MPSGraphTensor* reduced =
          is_std ? [graph squareRootWithTensor:corrected name:nil] : corrected;

      MPSGraphTensor* outTensor = reduced;
      if (reduce_all && !out_shape.empty()) {
        outTensor = [graph reshapeTensor:reduced
                               withShape:getMPSShape(graph_shape)
                                    name:nil];
      }
      entry = new CachedGraph{graph, [x retain], nil, nil, [outTensor retain]};
      storeCachedGraph(key, entry);
      entry = findCachedGraph(key);
    }

    id<MTLBuffer> inBuf = mtlBufferOf(self_c);
    id<MTLBuffer> outBuf = mtlBufferOf(output);
    MPSGraphTensorData* inData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:inBuf
                                                shape:inShape
                                             dataType:dt] autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:outBuf
                                                shape:getMPSShape(graph_shape)
                                             dataType:dt] autorelease];
    NSDictionary* feeds = @{entry->input0 : inData};
    NSDictionary* results = @{entry->result : outData};
    getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                          SyncType::COMMIT_ADAPTIVE);
  }
  return output;
}

Tensor var_kernel(const Tensor& self, int64_t correction) {
  return varStdOp(self, {}, false, correction, false);
}

Tensor var_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                      int64_t correction, bool keepdim) {
  return varStdOp(self, dim, keepdim, correction, false);
}

Tensor std_kernel(const Tensor& self, int64_t correction) {
  return varStdOp(self, {}, false, correction, true);
}

Tensor std_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                      int64_t correction, bool keepdim) {
  return varStdOp(self, dim, keepdim, correction, true);
}

// ---------------------------------------------------------------------------
// argmax / argmin / max.dim / min.dim
//
// argmax and argmin need only the graph's index reduction. max.dim and min.dim
// take their values and indices from one graph, written by a single dispatch.
// ---------------------------------------------------------------------------

namespace {

// Matches ArgSplitParams in RowReduce.metal.
struct HostArgSplitParams {
  uint32_t rows;
  uint32_t cols;
  uint32_t num_chunks;
  uint32_t chunk_span;
};

struct ArgSplitPsoSlot {
  bool resolved = false;
  id<MTLComputePipelineState> max_part = nil;
  id<MTLComputePipelineState> min_part = nil;
  id<MTLComputePipelineState> max_final = nil;
  id<MTLComputePipelineState> min_final = nil;
};

const ArgSplitPsoSlot& get_arg_split_psos(DType dt) {
  thread_local ArgSplitPsoSlot slots[3];
  const int idx = (dt == DType::Float32) ? 0 : (dt == DType::Float16 ? 1 : 2);
  ArgSplitPsoSlot& s = slots[idx];
  if (!s.resolved) {
    const std::string dt_str = scalarToMetalTypeString(dt);
    s.max_part = get_cached_reduce_pso("argmax_split_part_" + dt_str);
    s.min_part = get_cached_reduce_pso("argmin_split_part_" + dt_str);
    s.max_final = get_cached_reduce_pso("argmax_split_final");
    s.min_final = get_cached_reduce_pso("argmin_split_final");
    s.resolved = true;
  }
  return s;
}

// Two-stage parallel argmax/argmin along the innermost axis for long rows
// (e.g. LLM decode argmax(1, 151936)), saturating all GPU cores with 4-wide
// loads and exact smallest-index tie-breaking.
std::optional<Tensor> splitRowArgReduceShader(
    const Tensor& self_c, const std::vector<int64_t>& out_shape,
    int64_t rows, int64_t cols, bool is_max) {
  const DType dt = self_c.dtype();
  if (!self_c.device().is_mps() ||
      (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16)) {
    return std::nullopt;
  }
  if (rows <= 0 || rows > 64 || cols < 4096 ||
      cols > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  const ArgSplitPsoSlot& psos = get_arg_split_psos(dt);
  id<MTLComputePipelineState> pso_part = is_max ? psos.max_part : psos.min_part;
  id<MTLComputePipelineState> pso_fin = is_max ? psos.max_final : psos.min_final;
  if (!pso_part || !pso_fin) {
    return std::nullopt;
  }

  const uint32_t num_chunks = static_cast<uint32_t>(
      std::clamp<int64_t>((cols + 1023) / 1024, 8, 128));
  uint32_t chunk_span = static_cast<uint32_t>(
      (cols + static_cast<int64_t>(num_chunks) - 1) /
      static_cast<int64_t>(num_chunks));
  chunk_span = (chunk_span + 3u) & ~3u;

  Tensor src_c = materializeForGraph(self_c);
  Tensor part_val = emptyMPS({rows, static_cast<int64_t>(num_chunks)},
                             DType::Float32, src_c.device());
  Tensor part_idx = emptyMPS({rows, static_cast<int64_t>(num_chunks)},
                             DType::Int32, src_c.device());
  Tensor out = emptyMPS(out_shape, DType::Int64, src_c.device());

  id<MTLBuffer> src_buf = mtlBufferOf(src_c);
  id<MTLBuffer> pval_buf = mtlBufferOf(part_val);
  id<MTLBuffer> pidx_buf = mtlBufferOf(part_idx);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  HostArgSplitParams params{static_cast<uint32_t>(rows),
                            static_cast<uint32_t>(cols),
                            num_chunks, chunk_span};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso_part];
      [encoder setBuffer:pval_buf offset:0 atIndex:0];
      [encoder setBuffer:pidx_buf offset:0 atIndex:1];
      [encoder setBuffer:src_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(num_chunks,
                                                static_cast<NSUInteger>(rows), 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [encoder setComputePipelineState:pso_fin];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:pval_buf offset:0 atIndex:1];
      [encoder setBuffer:pidx_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });
  return out;
}

// Index of the extremum along `dim`, produced by the graph's index
// reduction and reshaped to the requested output shape.
Tensor arg_reduce_impl(const Tensor& self, int64_t dim, bool keepdim,
                       bool is_max) {
  Tensor self_c = self.contiguous();
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const int64_t ndim = self.dim();
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) {
    TP_THROW(IndexError, "Dimension out of range");
  }
  std::vector<int64_t> out_shape;
  if (keepdim) {
    out_shape = in_shape;
    out_shape[dim] = 1;
  } else {
    for (int64_t i = 0; i < ndim; ++i) {
      if (i != dim) out_shape.push_back(in_shape[i]);
    }
  }
  int64_t out_numel = 1;
  for (int64_t size : out_shape) {
    out_numel *= size;
  }
  if (out_numel == 0) {
    return Tensor::empty(out_shape, DType::Int64, self.device());
  }
  // Over the last axis, use two-stage parallel vectorized split reduction for
  // long rows (e.g. vocab argmax) and single-SIMD-group row scan otherwise.
  if (dim == ndim - 1) {
    if (auto result = splitRowArgReduceShader(
            self_c, out_shape, out_numel, in_shape[ndim - 1], is_max)) {
      return *result;
    }
    if (auto result = rowArgReduceShader(self_c, out_shape, is_max)) {
      return *result;
    }
  }
  Tensor indices = Tensor::empty(out_shape, DType::Int64, self.device());
  // The index reduction keeps the rank of its input and leaves a size-1
  // dimension where the axis was, so a partial one is written in that shape.  A
  // rank-1 input reduced over its only axis leaves no rank, so that result is
  // described with a single-element shape.
  const bool reduce_all = (ndim == 1);
  std::vector<int64_t> apparent_shape = in_shape;
  apparent_shape[dim] = 1;
  std::vector<int64_t> graph_shape =
      out_shape.empty() ? std::vector<int64_t>{1} : out_shape;
  if (!reduce_all) {
    graph_shape = apparent_shape;
  }
  const std::string key =
      "argreduce|" + shapeKey(in_shape) + "|" + std::to_string(dim) + "|" +
      shapeKey(graph_shape) + "|" + dtypeKey(self_c.dtype()) + "|" +
      (is_max ? "max" : "min");

  @autoreleasepool {
    MPSShape* inShape = getMPSShape(in_shape);
    const MPSDataType in_dt = getMPSDataType(self_c.dtype());
    const MPSDataType out_dt = MPSDataTypeInt64;

    CachedGraph* entry = findCachedGraph(key);
    if (entry == nullptr) {
      MPSGraph* graph = [[MPSGraph alloc] init];
      MPSGraphTensor* x = [graph placeholderWithShape:inShape
                                            dataType:in_dt
                                                 name:@"x"];
      // The index reduction has no boolean form; a bool input carries the
      // same 0/1 ordering once widened.
      MPSGraphTensor* xc =
          ([x dataType] == MPSDataTypeBool)
          ? [graph castTensor:x toType:MPSDataTypeInt32 name:@"cast_bool"]
          : x;
      MPSGraphTensor* reduced = nil;
      if (is_max) {
        reduced = [graph reductionArgMaximumWithTensor:xc axis:dim name:nil];
      } else {
        reduced = [graph reductionArgMinimumWithTensor:xc axis:dim name:nil];
      }
      MPSGraphTensor* result = reduced;
      if (reduce_all && !out_shape.empty()) {
        result = [graph reshapeTensor:reduced
                            withShape:getMPSShape(out_shape)
                                 name:nil];
      }
      if ([result dataType] != out_dt) {
        result = [graph castTensor:result toType:out_dt name:@"cast_out"];
      }
      entry = new CachedGraph{graph, [x retain], nil, nil, [result retain]};
      storeCachedGraph(key, entry);
      entry = findCachedGraph(key);
    }

    id<MTLBuffer> inBuf = mtlBufferOf(self_c);
    id<MTLBuffer> outBuf = mtlBufferOf(indices);
    MPSGraphTensorData* inData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:inBuf
                                                shape:inShape
                                             dataType:in_dt] autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:outBuf
                                                shape:getMPSShape(graph_shape)
                                             dataType:out_dt] autorelease];
    NSDictionary* feeds = @{entry->input0 : inData};
    NSDictionary* results = @{entry->result : outData};
    getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                          SyncType::COMMIT_ADAPTIVE);
  }
  return indices;
}

// Values and indices of max.dim/min.dim out of one graph, so the pair costs a
// single dispatch instead of a value reduction followed by an index reduction.
// Both branches read the same placeholder, which also means an input only has
// to be brought into graph-ready storage once.
std::tuple<Tensor, Tensor> valueIndexReduce(const Tensor& self, int64_t dim,
                                            bool keepdim, bool is_max) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "MPS reduction requires input on the MPS device");
  }
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  // The same checks the value reduction applies to a requested axis, so an
  // out-of-range dim is rejected the same way here.
  const std::vector<int64_t> axes = normalize_dims({dim}, self.dim());
  const int64_t axis = axes[0];
  const std::vector<int64_t> out_shape =
      compute_out_shape(in_shape, axes, keepdim);

  if (self.numel() == 0) {
    // An input with no elements has no extremum to locate, and the value
    // reduction is the one that says so.
    Tensor values = is_max ? amax_kernel(self, axes, keepdim)
                           : amin_kernel(self, axes, keepdim);
    Tensor indices = arg_reduce_impl(self, axis, keepdim, is_max);
    return std::make_tuple(values, indices);
  }

  // Over the last axis of a float operand one pass answers both halves of the
  // pair, so the value is not reduced once and the position of that value a
  // second time, and the two cannot disagree about which element answered.
  if (axis == self.dim() - 1) {
    if (auto result = rowValueIndexShader(self, out_shape, is_max)) {
      return *result;
    }
  }

  Tensor self_c = materializeForGraph(self);
  const DType value_dtype = self_c.dtype();
  Tensor values = Tensor::empty(out_shape, value_dtype, self.device());
  Tensor indices = Tensor::empty(out_shape, DType::Int64, self.device());
  // The reductions keep the rank of their input and leave a size-1 dimension
  // where the axis was, so a partial one writes in that shape.  A rank-1 input
  // reduced over its only axis leaves no rank, so those results are described
  // with a single-element shape.
  const bool reduce_all = (self.dim() == 1);
  std::vector<int64_t> apparent_shape = in_shape;
  apparent_shape[axis] = 1;
  std::vector<int64_t> graph_shape =
      out_shape.empty() ? std::vector<int64_t>{1} : out_shape;
  if (!reduce_all) {
    graph_shape = apparent_shape;
  }
  const std::string key =
      "valueindexreduce|" + shapeKey(in_shape) + "|" + std::to_string(axis) +
      "|" + shapeKey(graph_shape) + "|" + dtypeKey(value_dtype) + "|" +
      (is_max ? "max" : "min");

  @autoreleasepool {
    // The values come out in the input dtype, so one data type describes both
    // the placeholder and the value output.
    const MPSDataType value_dt = getMPSDataType(value_dtype);
    MPSShape* inShape = getMPSShape(in_shape);

    CachedGraph* entry = findCachedGraph(key);
    if (entry == nullptr) {
      MPSGraph* graph = [[MPSGraph alloc] init];
      MPSGraphTensor* x = [graph placeholderWithShape:inShape
                                             dataType:value_dt
                                                 name:@"x"];
      // The index reduction has no boolean form. Widening once feeds both
      // branches the same values and the extremum is narrowed again with the
      // output cast, so a bool input keeps a bool result.
      MPSGraphTensor* xc =
          ([x dataType] == MPSDataTypeBool)
          ? [graph castTensor:x toType:MPSDataTypeInt32 name:@"cast_bool"]
          : x;
      const NSInteger axisIndex = static_cast<NSInteger>(axis);
      MPSGraphTensor* value_reduced = nil;
      MPSGraphTensor* index_reduced = nil;
      if (is_max) {
        value_reduced =
            [graph reductionMaximumWithTensor:xc axis:axisIndex name:nil];
        index_reduced =
            [graph reductionArgMaximumWithTensor:xc axis:axisIndex name:nil];
      } else {
        // MIN stays -MAX(-x), the same shape the value reductions use; the
        // index reduction has its own minimum selector.
        MPSGraphTensor* negated = [graph negativeWithTensor:xc name:nil];
        value_reduced =
            [graph negativeWithTensor:[graph reductionMaximumWithTensor:negated
                                                                   axis:axisIndex
                                                                   name:nil]
                                 name:nil];
        index_reduced =
            [graph reductionArgMinimumWithTensor:xc axis:axisIndex name:nil];
      }
      MPSGraphTensor* value_out = value_reduced;
      MPSGraphTensor* index_out = index_reduced;
      if (reduce_all && !out_shape.empty()) {
        MPSShape* outMPSShape = getMPSShape(out_shape);
        value_out =
            [graph reshapeTensor:value_out withShape:outMPSShape name:nil];
        index_out =
            [graph reshapeTensor:index_out withShape:outMPSShape name:nil];
      }
      value_out = ([value_out dataType] == value_dt)
          ? value_out
          : [graph castTensor:value_out toType:value_dt name:@"cast_value"];
      if ([index_out dataType] != MPSDataTypeInt64) {
        index_out = [graph castTensor:index_out
                               toType:MPSDataTypeInt64
                                 name:@"cast_index"];
      }
      entry = new CachedGraph{graph, [x retain], nil, nil,
                              [value_out retain], [index_out retain]};
      storeCachedGraph(key, entry);
      entry = findCachedGraph(key);
    }

    id<MTLBuffer> inBuf = mtlBufferOf(self_c);
    id<MTLBuffer> valueBuf = mtlBufferOf(values);
    id<MTLBuffer> indexBuf = mtlBufferOf(indices);
    MPSShape* graphMPSShape = getMPSShape(graph_shape);
    MPSGraphTensorData* inData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:inBuf
                                                shape:inShape
                                             dataType:value_dt] autorelease];
    MPSGraphTensorData* valueData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:valueBuf
                                                shape:graphMPSShape
                                             dataType:value_dt] autorelease];
    MPSGraphTensorData* indexData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:indexBuf
                                                shape:graphMPSShape
                                             dataType:MPSDataTypeInt64]
            autorelease];
    NSDictionary* feeds = @{entry->input0 : inData};
    NSDictionary* results = @{entry->result : valueData,
                              entry->result2 : indexData};
    getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                          SyncType::COMMIT_ADAPTIVE);
  }
  return std::make_tuple(values, indices);
}

} // namespace

Tensor argmax_kernel(const Tensor& self, std::optional<int64_t> dim,
                     bool keepdim) {
  if (!dim.has_value()) {
    // Flatten and scan the whole tensor.
    Tensor flat = self.contiguous().reshape({self.numel()});
    return arg_reduce_impl(flat, 0, false, true);
  }
  return arg_reduce_impl(self, *dim, keepdim, true);
}

Tensor argmin_kernel(const Tensor& self, std::optional<int64_t> dim,
                     bool keepdim) {
  if (!dim.has_value()) {
    Tensor flat = self.contiguous().reshape({self.numel()});
    return arg_reduce_impl(flat, 0, false, false);
  }
  return arg_reduce_impl(self, *dim, keepdim, false);
}

std::tuple<Tensor, Tensor> max_dim_kernel(const Tensor& self, int64_t dim,
                                            bool keepdim) {
  return valueIndexReduce(self, dim, keepdim, true);
}

std::tuple<Tensor, Tensor> min_dim_kernel(const Tensor& self, int64_t dim,
                                            bool keepdim) {
  return valueIndexReduce(self, dim, keepdim, false);
}

Tensor linalg_vector_norm_kernel(
    const Tensor& self, const Scalar& ord,
    const std::optional<std::vector<int64_t>>& dims, bool keepdim,
    std::optional<DType> dtype) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "linalg_vector_norm: input must be on MPS");
  }
  if (ord.isComplex()) {
    TP_THROW(TypeError, "linalg.vector_norm order must be real");
  }
  if (isComplexType(self.dtype())) {
    return linalg_vector_norm_kernel(tensorplay::tpx::ops::abs(self), ord, dims,
                                     keepdim, dtype);
  }
  const DType target_dtype =
      dtype.value_or(isFloatingType(self.dtype()) ? self.dtype() : DType::Float32);
  Tensor working = (self.dtype() == target_dtype) ? self : self.to(target_dtype);
  const double p = ord.toDouble();

  const bool reduce_all = !dims.has_value() || dims->empty();
  const auto in_shape = static_cast<std::vector<int64_t>>(working.shape());
  std::vector<int64_t> axes;
  if (reduce_all) {
    for (int64_t i = 0; i < working.dim(); ++i) {
      axes.push_back(i);
    }
  } else {
    axes = normalize_dims(*dims, working.dim());
  }
  const std::vector<int64_t> out_shape =
      compute_out_shape(in_shape, axes, keepdim);

  if (working.numel() == 0) {
    Tensor out = Tensor(out_shape, target_dtype, working.device());
    if (p == -std::numeric_limits<double>::infinity()) {
      fill_kernel(out, std::numeric_limits<double>::infinity());
    } else if (p < 0.0) {
      fill_kernel(out, std::numeric_limits<double>::infinity());
    } else {
      fill_kernel(out, 0.0);
    }
    return out;
  }

  // Native Metal L2 norm fast path for clip_grad_norm_ (single chunked pass + sqrt).
  if (reduce_all && p == 2.0) {
    if (auto sq = chunkedRowSquareSumShader(working, out_shape)) {
      return sq->sqrt();
    }
  }

  if (p == 0.0) {
    Tensor nz = working.ne(Scalar(0)).to(target_dtype);
    return reduce_all
               ? (keepdim ? sum_dim_kernel(nz, axes, true, target_dtype)
                          : sum_kernel(nz, target_dtype))
               : sum_dim_kernel(nz, axes, keepdim, target_dtype);
  }
  if (p == 1.0) {
    Tensor a = working.abs();
    return reduce_all
               ? (keepdim ? sum_dim_kernel(a, axes, true, target_dtype)
                          : sum_kernel(a, target_dtype))
               : sum_dim_kernel(a, axes, keepdim, target_dtype);
  }
  if (p == 2.0) {
    Tensor sq = working.square();
    Tensor s = reduce_all
                   ? (keepdim ? sum_dim_kernel(sq, axes, true, target_dtype)
                              : sum_kernel(sq, target_dtype))
                   : sum_dim_kernel(sq, axes, keepdim, target_dtype);
    return s.sqrt();
  }
  if (p == std::numeric_limits<double>::infinity()) {
    Tensor a = working.abs();
    return reduce_all && !keepdim ? max_kernel(a)
                                  : amax_kernel(a, axes, keepdim);
  }
  if (p == -std::numeric_limits<double>::infinity()) {
    Tensor a = working.abs();
    return reduce_all && !keepdim ? min_kernel(a)
                                  : amin_kernel(a, axes, keepdim);
  }
  Tensor p_sum = reduce_all && !keepdim
                     ? sum_kernel(working.abs().pow(Scalar(p)), target_dtype)
                     : sum_dim_kernel(working.abs().pow(Scalar(p)), axes,
                                      keepdim, target_dtype);
  return p_sum.pow(Scalar(1.0 / p));
}

Tensor& linalg_vector_norm_out_kernel(
    const Tensor& self, const Scalar& ord,
    const std::optional<std::vector<int64_t>>& dims, bool keepdim,
    std::optional<DType> dtype, Tensor& out) {
  Tensor res = linalg_vector_norm_kernel(self, ord, dims, keepdim, dtype);
  if (out.sizes() != res.sizes()) {
    out.resize_(static_cast<std::vector<int64_t>>(res.shape()));
  }
  out.copy_(res);
  return out;
}

// ---------------------------------------------------------------------------
// Extended MPS reductions: median/nanmedian, aminmax, var_mean/std_mean,
// count_nonzero, diff, renorm, frobenius_norm, histogram, cov/corrcoef,
// sum/mean dim backward, hash_tensor, sum_abs_error, sum_squared_error
// ---------------------------------------------------------------------------

namespace {

namespace ops = tensorplay::tpx::ops;

struct ReduceNoGradGuard {
  bool prev;
  ReduceNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~ReduceNoGradGuard() { GradMode::set_enabled(prev); }
};

Tensor& write_reduce_out(Tensor& out, const Tensor& res) {
  ReduceNoGradGuard ng;
  if (out.sizes() != res.sizes()) {
    out.resize_(static_cast<std::vector<int64_t>>(res.shape()));
  }
  out.copy_(res);
  return out;
}

// Reads a single scalar from an MPS tensor directly via unified memory.
double read_mps_scalar_double(const Tensor& t) {
  ReduceNoGradGuard ng;
  Tensor s = materializeForGraph(t);
  synchronizeHostAccess();
  switch (s.dtype()) {
    case DType::Float32:
      return static_cast<double>(*s.data_ptr<float>());
    case DType::Float16:
      return static_cast<double>(static_cast<float>(*s.data_ptr<Half>()));
    case DType::BFloat16:
      return static_cast<double>(static_cast<float>(*s.data_ptr<BFloat16>()));
    case DType::Int64:
      return static_cast<double>(*s.data_ptr<int64_t>());
    case DType::Int32:
      return static_cast<double>(*s.data_ptr<int32_t>());
    case DType::Int16:
      return static_cast<double>(*s.data_ptr<int16_t>());
    case DType::Int8:
      return static_cast<double>(*s.data_ptr<int8_t>());
    case DType::UInt8:
      return static_cast<double>(*s.data_ptr<uint8_t>());
    case DType::Bool:
      return (*s.data_ptr<bool>()) ? 1.0 : 0.0;
    default:
      TP_THROW(TypeError, "read_mps_scalar_double: unsupported dtype");
  }
}

struct HostNanMedianDimParams {
  uint32_t num_slices;
  uint32_t dim_size;
  uint32_t inner;
};

struct HostHashReduceParams {
  uint32_t rows;
  uint32_t cols;
};

Tensor dispatch_pick_median_1d(const Tensor& sorted_1d, bool ignore_nan) {
  const int64_t n = sorted_1d.numel();
  const DType dt = sorted_1d.dtype();
  Tensor src_c = materializeForGraph(sorted_1d);
  Tensor out = emptyMPS({}, dt, sorted_1d.device());
  id<MTLComputePipelineState> pso = get_cached_reduce_pso(
      "pick_median_1d_" + scalarToMetalTypeString(dt));
  if (!pso) {
    TP_THROW(NotImplementedError, "median: unsupported dtype on MPS: ",
             toString(dt));
  }
  const uint32_t n_u = static_cast<uint32_t>(n);
  const uint32_t ign_u = ignore_nan ? 1u : 0u;
  id<MTLBuffer> src_buf = mtlBufferOf(src_c);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:src_buf offset:0 atIndex:0];
      [encoder setBuffer:out_buf offset:0 atIndex:1];
      [encoder setBytes:&n_u length:sizeof(n_u) atIndex:2];
      [encoder setBytes:&ign_u length:sizeof(ign_u) atIndex:3];
      [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
  });
  return out;
}

Tensor median_kernel_mps(const Tensor& self) {
  const DType dt = self.dtype();
  const int64_t n = self.numel();
  if (n == 0) {
    Tensor out = emptyMPS({}, dt, self.device());
    if (isFloatingType(dt)) {
      fill_kernel(out, Scalar(std::numeric_limits<double>::quiet_NaN()));
    } else if (dt == DType::Bool) {
      fill_kernel(out, Scalar(true));
    } else if (dt == DType::UInt8) {
      fill_kernel(out, Scalar(static_cast<int64_t>(0)));
    } else if (dt == DType::Int8) {
      fill_kernel(out, Scalar(static_cast<int64_t>(std::numeric_limits<int8_t>::lowest())));
    } else if (dt == DType::Int16) {
      fill_kernel(out, Scalar(static_cast<int64_t>(std::numeric_limits<int16_t>::lowest())));
    } else if (dt == DType::Int32) {
      fill_kernel(out, Scalar(static_cast<int64_t>(std::numeric_limits<int32_t>::lowest())));
    } else if (dt == DType::Int64) {
      fill_kernel(out, Scalar(std::numeric_limits<int64_t>::lowest()));
    } else {
      TP_THROW(NotImplementedError, "median: unsupported dtype on MPS");
    }
    return out;
  }
  if (self.dim() == 0) {
    return self.clone();
  }
  ReduceNoGradGuard ng;
  const bool is_bool = (dt == DType::Bool);
  Tensor work = is_bool ? self.to(DType::UInt8) : self;
  Tensor flat = work.contiguous().reshape({n});
  auto sorted_pair = sort_kernel(flat, 0, /*descending=*/false);
  Tensor picked = dispatch_pick_median_1d(std::get<0>(sorted_pair), false);
  return is_bool ? picked.to(DType::Bool) : picked;
}

Tensor nanmedian_kernel_mps(const Tensor& self) {
  const bool floating = isFloatingType(self.dtype());
  const DType out_dtype = floating ? self.dtype() : DType::Int64;
  const int64_t n = self.numel();
  if (n == 0) {
    Tensor out = emptyMPS({}, out_dtype, self.device());
    if (floating) {
      fill_kernel(out, Scalar(std::numeric_limits<double>::quiet_NaN()));
    } else {
      fill_kernel(out, Scalar(std::numeric_limits<int64_t>::min()));
    }
    return out;
  }
  if (self.dim() == 0) {
    return (self.dtype() == out_dtype) ? self.clone() : self.to(out_dtype);
  }
  ReduceNoGradGuard ng;
  const bool is_bool = (self.dtype() == DType::Bool);
  Tensor work = is_bool ? self.to(DType::UInt8) : self;
  Tensor flat = work.contiguous().reshape({n});
  auto sorted_pair = sort_kernel(flat, 0, /*descending=*/false);
  Tensor picked = dispatch_pick_median_1d(std::get<0>(sorted_pair), true);
  return (picked.dtype() == out_dtype) ? picked : picked.to(out_dtype);
}

std::tuple<Tensor, Tensor> nanmedian_dim_kernel_mps(const Tensor& self,
                                                    int64_t dim,
                                                    bool keepdim) {
  const int64_t nd = self.dim();
  TP_CHECK(nd > 0,
           "nanmedian(): expects a tensor with at least one dimension");
  int64_t d = dim < 0 ? dim + nd : dim;
  if (d < 0 || d >= nd) {
    TP_THROW(IndexError, "Dimension out of range");
  }
  TP_CHECK(isFloatingType(self.dtype()),
           "nanmedian(): only floating point dtypes are supported");
  const int64_t d_size = self.size(d);
  TP_CHECK(d_size > 0, "nanmedian(): Expected reduction dim ", dim,
           " to have non-zero size");

  std::vector<int64_t> out_shape;
  for (int64_t i = 0; i < nd; ++i) {
    if (i == d) {
      if (keepdim) out_shape.push_back(1);
    } else {
      out_shape.push_back(self.size(i));
    }
  }
  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t i = 0; i < d; ++i) outer *= self.size(i);
  for (int64_t i = d + 1; i < nd; ++i) inner *= self.size(i);
  const int64_t num_slices = outer * inner;

  Tensor values = emptyMPS(out_shape, self.dtype(), self.device());
  Tensor indices = emptyMPS(out_shape, DType::Int64, self.device());
  if (num_slices == 0) {
    return std::make_tuple(values, indices);
  }

  ReduceNoGradGuard ng;
  auto sorted_pair = sort_kernel(self, d, /*descending=*/false);
  Tensor sv = materializeForGraph(std::get<0>(sorted_pair));
  Tensor si = materializeForGraph(std::get<1>(sorted_pair));
  id<MTLComputePipelineState> pso = get_cached_reduce_pso(
      "pick_nanmedian_dim_" + scalarToMetalTypeString(self.dtype()));
  if (!pso) {
    TP_THROW(NotImplementedError, "nanmedian.dim: unsupported dtype on MPS");
  }
  id<MTLBuffer> sv_buf = mtlBufferOf(sv);
  id<MTLBuffer> si_buf = mtlBufferOf(si);
  id<MTLBuffer> out_v_buf = mtlBufferOf(values);
  id<MTLBuffer> out_i_buf = mtlBufferOf(indices);
  HostNanMedianDimParams params{static_cast<uint32_t>(num_slices),
                                static_cast<uint32_t>(d_size),
                                static_cast<uint32_t>(inner)};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:sv_buf offset:0 atIndex:0];
      [encoder setBuffer:si_buf offset:0 atIndex:1];
      [encoder setBuffer:out_v_buf offset:0 atIndex:2];
      [encoder setBuffer:out_i_buf offset:0 atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(num_slices));
    }
  });
  return std::make_tuple(values, indices);
}

std::tuple<Tensor, Tensor> nanmedian_dim_values_kernel_mps(
    const Tensor& self, int64_t dim, bool keepdim, Tensor& values,
    Tensor& indices) {
  auto res = nanmedian_dim_kernel_mps(self, dim, keepdim);
  write_reduce_out(values, std::get<0>(res));
  write_reduce_out(indices, std::get<1>(res));
  return std::make_tuple(values, indices);
}

std::tuple<Tensor, Tensor> aminmax_kernel_mps(
    const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
  if (self.dim() == 0) {
    for (int64_t d : dim) {
      if (d != 0 && d != -1) {
        TP_THROW(IndexError, "Dimension out of range");
      }
    }
    return std::make_tuple(self.clone(), self.clone());
  }
  Tensor mn = amin_kernel(self, dim, keepdim);
  Tensor mx = amax_kernel(self, dim, keepdim);
  return std::make_tuple(mn, mx);
}

std::tuple<Tensor, Tensor> aminmax_all_kernel_mps(const Tensor& self) {
  return aminmax_kernel_mps(self, {}, false);
}

std::tuple<Tensor, Tensor> aminmax_dim_kernel_mps(const Tensor& self,
                                                  int64_t dim, bool keepdim) {
  return aminmax_kernel_mps(self, std::vector<int64_t>{dim}, keepdim);
}

std::tuple<Tensor, Tensor> var_mean_kernel_mps(const Tensor& self,
                                               const std::vector<int64_t>& dim,
                                               bool unbiased, bool keepdim) {
  const int64_t correction = unbiased ? 1 : 0;
  Tensor v = varStdOp(self, dim, keepdim, correction, /*is_std=*/false);
  Tensor m = mean_dim_kernel(self, dim, keepdim, self.dtype());
  return std::make_tuple(v, m);
}

std::tuple<Tensor, Tensor> std_mean_kernel_mps(const Tensor& self,
                                               const std::vector<int64_t>& dim,
                                               bool unbiased, bool keepdim) {
  const int64_t correction = unbiased ? 1 : 0;
  Tensor s = varStdOp(self, dim, keepdim, correction, /*is_std=*/true);
  Tensor m = mean_dim_kernel(self, dim, keepdim, self.dtype());
  return std::make_tuple(s, m);
}

Tensor count_nonzero_kernel_mps(const Tensor& self,
                                const std::vector<int64_t>& dim) {
  ReduceNoGradGuard ng;
  Tensor nz = isComplexType(self.dtype())
                  ? ops::logical_or(ops::real(self).ne(Scalar(0)),
                                    ops::imag(self).ne(Scalar(0)))
                  : self.ne(Scalar(0));
  if (self.dim() == 0) {
    for (int64_t d : dim) {
      if (d != 0 && d != -1) {
        TP_THROW(IndexError, "Dimension out of range");
      }
    }
    return nz.to(DType::Int64);
  }
  if (dim.empty()) {
    return sum_kernel(nz, DType::Int64);
  }
  return sum_dim_kernel(nz, dim, /*keepdim=*/false, DType::Int64);
}

Tensor diff_kernel_mps(const Tensor& self, int64_t n, int64_t dim,
                       const std::optional<Tensor>& prepend_opt,
                       const std::optional<Tensor>& append_opt) {
  const int64_t nd = self.dim();
  if (nd == 0) {
    TP_THROW(IndexError, "diff expects a tensor with at least 1 dimension");
  }
  int64_t d = dim < 0 ? dim + nd : dim;
  if (d < 0 || d >= nd) {
    TP_THROW(IndexError, "Dimension out of range");
  }
  if (n == 0) {
    return self.clone();
  }
  Tensor work = self;
  const bool has_pre = prepend_opt.has_value() && prepend_opt->defined();
  const bool has_app = append_opt.has_value() && append_opt->defined();
  if (has_pre || has_app) {
    std::vector<Tensor> pieces;
    if (has_pre) pieces.push_back(*prepend_opt);
    pieces.push_back(self);
    if (has_app) pieces.push_back(*append_opt);
    work = Tensor::cat(pieces, d);
  }
  const int64_t steps = std::min<int64_t>(n, work.size(d));
  Tensor result = work;
  for (int64_t i = 0; i < steps; ++i) {
    const int64_t out_len = result.size(d) - 1;
    result = result.slice(d, int64_t{1}, out_len + 1) -
             result.slice(d, int64_t{0}, out_len);
  }
  return result;
}

Tensor renorm_kernel_mps(const Tensor& self, const Scalar& p, int64_t dim,
                         const Scalar& maxnorm) {
  if (p.isComplex()) {
    TP_THROW(TypeError, "renorm: p must be real-valued");
  }
  const double pd = p.toDouble();
  if (!(pd > 0.0)) {
    TP_THROW(ValueError, "renorm: norm order must be positive");
  }
  if (maxnorm.isComplex()) {
    TP_THROW(TypeError, "renorm: maxnorm must be real-valued");
  }
  const double max_norm = maxnorm.toDouble();
  if (!(max_norm >= 0.0)) {
    TP_THROW(ValueError, "renorm: maxnorm must be non-negative");
  }
  if (!isFloatingOrComplexType(self.dtype())) {
    TP_THROW(TypeError, "renorm: input must have a floating or complex dtype");
  }
  const int64_t nd = self.dim();
  if (nd <= 1) {
    TP_THROW(RuntimeError, "renorm: input must have at least 2 dimensions");
  }
  int64_t d = dim < 0 ? dim + nd : dim;
  if (d < 0 || d >= nd) {
    TP_THROW(IndexError, "Dimension out of range");
  }
  if (self.numel() == 0) {
    return self.clone();
  }
  std::vector<int64_t> reduce_dims;
  reduce_dims.reserve(static_cast<size_t>(nd - 1));
  for (int64_t axis = 0; axis < nd; ++axis) {
    if (axis != d) reduce_dims.push_back(axis);
  }
  Tensor norms = linalg_vector_norm_kernel(self, p, reduce_dims,
                                           /*keepdim=*/true, std::nullopt);
  Tensor max_t = Tensor::full_like(norms, Scalar(max_norm), norms.dtype(),
                                   norms.device());
  Tensor eps_t = Tensor::full_like(norms, Scalar(1e-7), norms.dtype(),
                                   norms.device());
  Tensor one_t = Tensor::full_like(norms, Scalar(1.0), norms.dtype(),
                                   norms.device());
  Tensor factors =
      ops::where(norms.gt(Scalar(max_norm)), max_t.div(norms.add(eps_t)), one_t);
  Tensor result = self.mul(factors);
  return (result.dtype() == self.dtype()) ? result : result.to(self.dtype());
}

Tensor& renorm_inplace_kernel_mps(Tensor& self, const Scalar& p, int64_t dim,
                                  const Scalar& maxnorm) {
  Tensor r = renorm_kernel_mps(self, p, dim, maxnorm);
  self.copy_(r);
  return self;
}

Tensor frobenius_norm_dim_kernel_mps(const Tensor& self,
                                     const std::vector<int64_t>& dim,
                                     bool keepdim) {
  if (dim.size() > 2) {
    TP_THROW(ValueError,
             "frobenius_norm: Expected at most 2 dimensions, but got ",
             dim.size());
  }
  std::optional<std::vector<int64_t>> dims_opt;
  if (!dim.empty()) {
    dims_opt = dim;
  }
  return linalg_vector_norm_kernel(self, Scalar(2.0), dims_opt, keepdim,
                                   std::nullopt);
}

Tensor& frobenius_norm_out_kernel_mps(const Tensor& self,
                                      const std::vector<int64_t>& dim,
                                      bool keepdim, Tensor& out) {
  return write_reduce_out(out, frobenius_norm_dim_kernel_mps(self, dim, keepdim));
}

// ---------------------------------------------------------------------------
// histogram.bin_ct & histogram.bins_tensor (native MPS, unified-memory bounds)
// ---------------------------------------------------------------------------

void histogram_check_input_mps(const Tensor& self) {
  if (self.dtype() != DType::Float16 && self.dtype() != DType::BFloat16 &&
      self.dtype() != DType::Float32) {
    TP_THROW(TypeError,
             "histogram(): input tensor must have a floating-point dtype");
  }
}

void histogram_check_weight_mps(const Tensor& self,
                                const std::optional<Tensor>& weight) {
  if (weight && weight->defined()) {
    if (weight->dtype() != self.dtype()) {
      TP_THROW(ValueError,
               "histogramdd: if weight tensor is provided, input "
               "tensor and weight tensor should have the same dtype");
    }
    if (weight->numel() != self.numel()) {
      TP_THROW(ValueError,
               "histogramdd: if weight tensor is provided, it should have "
               "the same number of elements as the input tensor");
    }
  }
}

Tensor histogram_bin_counts_mps(const Tensor& self, const Tensor& edges,
                                const std::optional<Tensor>& weight,
                                bool density) {
  const int64_t nb = edges.numel() - 1;
  if (nb < 1) {
    TP_THROW(ValueError, "histogram(): bins must be > 0, but got ", nb,
             " for dimension 0");
  }
  ReduceNoGradGuard ng;
  Tensor hist = Tensor::zeros({nb}, self.dtype(), self.device());
  if (self.numel() > 0) {
    Tensor v = self.reshape({self.numel()});
    Tensor in_range = Tensor::logical_and(
        v.ge(edges.narrow(0, 0, 1)), v.le(edges.narrow(0, nb, 1)));
    Tensor idx = Tensor::searchsorted(edges, v, false, true)
                     .sub(Scalar(static_cast<int64_t>(1)))
                     .clamp(Scalar(static_cast<int64_t>(0)),
                            Scalar(nb - 1));
    Tensor w = (weight.has_value() && weight->defined())
                   ? weight->reshape({self.numel()})
                   : Tensor::ones_like(v);
    w = w.mul(in_range.to(self.dtype()));
    hist = hist.index_add(0, idx, w);
  }
  if (density) {
    hist = hist.div(hist.sum());
    hist = hist.div(edges.narrow(0, 1, nb).sub(edges.narrow(0, 0, nb)));
  }
  return hist;
}

std::tuple<Tensor, Tensor> histogram_bins_tensor_kernel_mps(
    const Tensor& self, const Tensor& bins,
    const std::optional<Tensor>& weight, bool density) {
  histogram_check_input_mps(self);
  if (bins.dim() != 1) {
    TP_THROW(ValueError,
             "histogramdd: bins tensor should have one dimension, but got ",
             bins.dim(), " dimensions in the bins tensor for dimension 0");
  }
  if (bins.numel() == 0) {
    TP_THROW(ValueError,
             "histogramdd: bins tensor should have at least 1 element, "
             "but got 0 elements in the bins tensor for dimension 0");
  }
  if (bins.dtype() != self.dtype()) {
    TP_THROW(ValueError,
             "histogramdd: input tensor and bins tensors should have the same "
             "dtype, but got input with dtype ",
             toString(self.dtype()), " and bins with dtype ",
             toString(bins.dtype()));
  }
  histogram_check_weight_mps(self, weight);
  Tensor bin_edges = bins.clone();
  Tensor hist = histogram_bin_counts_mps(self, bin_edges, weight, density);
  return std::make_tuple(std::move(hist), std::move(bin_edges));
}

std::tuple<Tensor, Tensor> histogram_bin_ct_kernel_mps(
    const Tensor& self, int64_t bins,
    const std::optional<std::vector<double>>& range,
    const std::optional<Tensor>& weight, bool density) {
  histogram_check_input_mps(self);
  if (bins < 1) {
    TP_THROW(ValueError, "histogram(): bins must be > 0, but got ", bins,
             " for dimension 0");
  }
  histogram_check_weight_mps(self, weight);
  double leftmost = 0.0;
  double rightmost = 1.0;
  if (range.has_value()) {
    if (range->size() != 2) {
      TP_THROW(ValueError,
               "histogramdd: for a 1-dimensional histogram range should have 2 "
               "elements, but got ",
               range->size());
    }
    leftmost = (*range)[0];
    rightmost = (*range)[1];
  } else if (self.numel() > 0) {
    auto mm = aminmax_kernel_mps(self.reshape({self.numel()}), {}, false);
    leftmost = read_mps_scalar_double(std::get<0>(mm));
    rightmost = read_mps_scalar_double(std::get<1>(mm));
  }
  if (!std::isfinite(leftmost) || !std::isfinite(rightmost)) {
    TP_THROW(ValueError, "histogramdd: dimension 0's range [", leftmost, ", ",
             rightmost, "] is not finite");
  }
  if (leftmost > rightmost) {
    TP_THROW(ValueError,
             "histogramdd: min should not exceed max, but got min ", leftmost,
             " max ", rightmost);
  }
  if (leftmost == rightmost) {
    leftmost -= 0.5;
    rightmost += 0.5;
  }
  Tensor bin_edges = Tensor::linspace(Scalar(leftmost), Scalar(rightmost),
                                      bins + 1, self.dtype(), self.device());
  Tensor hist = histogram_bin_counts_mps(self, bin_edges, weight, density);
  return std::make_tuple(std::move(hist), std::move(bin_edges));
}

// ---------------------------------------------------------------------------
// cov / corrcoef & backwards (native MPS, unified-memory scalar validation)
// ---------------------------------------------------------------------------

struct CovPartsMPS {
  Tensor in;
  Tensor w;
  Tensor wsum;
  Tensor fact;
  int64_t num_observations;
  bool had_fw;
  bool had_aw;
};

Tensor cov_scalar_long_mps(int64_t v, const Tensor& like) {
  return Tensor::full({}, Scalar(v), DType::Int64, like.device());
}

CovPartsMPS cov_parts_mps(const Tensor& self, int64_t correction,
                          const std::optional<Tensor>& fweights_opt,
                          const std::optional<Tensor>& aweights_opt) {
  constexpr int64_t kObsDim = 1;
  CovPartsMPS p;
  p.had_fw = fweights_opt.has_value() && fweights_opt->defined();
  p.had_aw = aweights_opt.has_value() && aweights_opt->defined();

  if (self.dim() > 2) {
    TP_THROW(RuntimeError,
             "cov(): expected input to have two or fewer dimensions but got "
             "an input with ",
             self.dim(), " dimensions");
  }
  TP_CHECK_NOT_IMPLEMENTED(self.dtype() != DType::Bool,
                           "cov(): bool dtype is not supported for input");

  Tensor in = self.dim() < 2 ? self.view({1, -1}) : self;
  p.num_observations = in.size(kObsDim);

  Tensor w;
  if (p.had_fw) {
    const Tensor& fwv = *fweights_opt;
    if (fwv.dim() > 1) {
      TP_THROW(RuntimeError,
               "cov(): expected fweights to have one or fewer dimensions");
    }
    TP_CHECK(isIntegralType(fwv.dtype(), /*includeBool=*/false),
             "cov(): expected fweights to have integral dtype");
    TP_CHECK(fwv.numel() == p.num_observations,
             "cov(): expected fweights to have the same numel as observations");
    TP_CHECK(p.num_observations == 0 ||
                 read_mps_scalar_double(min_kernel(fwv)) >= 0.0,
             "cov(): fweights cannot be negative");
    w = fwv;
  }

  if (p.had_aw) {
    const Tensor& aw = *aweights_opt;
    if (aw.dim() > 1) {
      TP_THROW(RuntimeError,
               "cov(): expected aweights to have one or fewer dimensions");
    }
    TP_CHECK(isFloatingType(aw.dtype()),
             "cov(): expected aweights to have floating point dtype");
    TP_CHECK(aw.numel() == p.num_observations,
             "cov(): expected aweights to have the same numel as observations");
    TP_CHECK(p.num_observations == 0 ||
                 read_mps_scalar_double(min_kernel(aw)) >= 0.0,
             "cov(): aweights cannot be negative");
    w = w.defined() ? w.mul(aw) : aw;
  }
  p.w = w;

  p.wsum = w.defined() ? w.sum() : cov_scalar_long_mps(p.num_observations, in);
  TP_CHECK(!w.defined() || read_mps_scalar_double(p.wsum) != 0.0,
           "cov(): weights sum to zero, can't be normalized");

  const Tensor avg = (w.defined() ? in.mul(w) : in)
                         .sum(std::vector<int64_t>{kObsDim})
                         .div(p.wsum);

  if (!w.defined()) {
    p.fact = cov_scalar_long_mps(p.num_observations - correction, in);
  } else if (correction == 0) {
    p.fact = p.wsum;
  } else if (!p.had_aw) {
    p.fact = p.wsum.sub(Scalar(correction));
  } else if (!p.had_fw && p.num_observations == 1 && correction == 1) {
    p.fact = cov_scalar_long_mps(0, in);
  } else {
    p.fact = p.wsum.sub(
        w.mul(*aweights_opt).sum().mul(Scalar(correction)).div(p.wsum));
  }

  if (read_mps_scalar_double(p.fact) <= 0.0) {
    TP_WARN("cov(): degrees of freedom is <= 0. Correction should be strictly "
            "less than the number of observations.");
    p.fact = Tensor::zeros({}, p.fact.dtype(), p.fact.device());
  }

  if (p.num_observations == 1 && p.had_fw != p.had_aw) {
    const DType out_dt =
        isIntegralType(in.dtype(), false) ? DType::Float32 : in.dtype();
    p.in = Tensor::zeros(static_cast<std::vector<int64_t>>(in.shape()), out_dt,
                         in.device());
  } else {
    p.in = in.sub(avg.unsqueeze(1));
  }
  return p;
}

Tensor cov_matrix_from_mps(const CovPartsMPS& p) {
  Tensor rhs = (p.w.defined() ? p.in.mul(p.w) : p.in).t();
  Tensor c = Tensor::mm(p.in, rhs);
  return c.div(p.fact);
}

Tensor cov_apply_grad_mps(const Tensor& H, const CovPartsMPS& p,
                          const Tensor& like) {
  const int64_t n = p.num_observations;
  Tensor GM = H.add(H.t()).mm(p.in).div(p.fact);
  if (p.w.defined()) {
    const Tensor wrow = p.w.reshape({1, n});
    GM = GM.mul(wrow);
    Tensor rowsum = GM.sum(std::vector<int64_t>{1}, true);
    return GM.sub(rowsum.mul(wrow).div(p.wsum))
        .reshape(static_cast<std::vector<int64_t>>(like.shape()));
  }
  Tensor rowsum = GM.sum(std::vector<int64_t>{1}, true);
  Tensor inv_n = Tensor::full({}, Scalar(static_cast<int64_t>(n)), DType::Int64,
                              GM.device());
  return GM.sub(rowsum.div(inv_n))
      .reshape(static_cast<std::vector<int64_t>>(like.shape()));
}

Tensor cov_kernel_mps(const Tensor& self, int64_t correction,
                      const std::optional<Tensor>& fweights_opt,
                      const std::optional<Tensor>& aweights_opt) {
  ReduceNoGradGuard ng;
  CovPartsMPS p = cov_parts_mps(self, correction, fweights_opt, aweights_opt);
  return cov_matrix_from_mps(p).squeeze();
}

Tensor corrcoef_kernel_mps(const Tensor& self) {
  ReduceNoGradGuard ng;
  if (self.dim() > 2) {
    TP_THROW(RuntimeError,
             "corrcoef(): expected input to have two or fewer dimensions");
  }
  Tensor c = cov_kernel_mps(self, 1, std::nullopt, std::nullopt);
  if (c.dim() == 0) {
    return c.div(c);
  }
  const Tensor d = c.diagonal();
  const Tensor stddev = d.sqrt();
  c = c.div(stddev.view({-1, 1}));
  c = c.div(stddev.view({1, -1}));
  return c.clamp(Scalar(-1.0), Scalar(1.0));
}

Tensor cov_backward_kernel_mps(const Tensor& grad, const Tensor& self,
                               int64_t correction,
                               const std::optional<Tensor>& fweights_opt,
                               const std::optional<Tensor>& aweights_opt) {
  ReduceNoGradGuard ng;
  CovPartsMPS p = cov_parts_mps(self, correction, fweights_opt, aweights_opt);
  if (p.num_observations == 1 && p.had_fw != p.had_aw) {
    return Tensor::zeros(static_cast<std::vector<int64_t>>(self.shape()),
                         grad.dtype(), self.device());
  }
  const int64_t k = p.in.size(0);
  return cov_apply_grad_mps(grad.reshape({k, k}), p, self);
}

Tensor corrcoef_backward_kernel_mps(const Tensor& grad, const Tensor& self) {
  ReduceNoGradGuard ng;
  if (self.dim() > 2) {
    TP_THROW(RuntimeError,
             "corrcoef(): expected input to have two or fewer dimensions");
  }
  CovPartsMPS p = cov_parts_mps(self, 1, std::nullopt, std::nullopt);
  if (p.num_observations == 1 && p.had_fw != p.had_aw) {
    return Tensor::zeros(static_cast<std::vector<int64_t>>(self.shape()),
                         grad.dtype(), self.device());
  }
  Tensor C = cov_matrix_from_mps(p);
  const int64_t k = C.size(0);
  if (k == 1 && C.size(1) == 1) {
    return Tensor::zeros(static_cast<std::vector<int64_t>>(self.shape()),
                         grad.dtype(), self.device());
  }
  Tensor H = grad.reshape({k, k});
  const Tensor s = C.diagonal().sqrt();
  const Tensor R = C.div(s.view({-1, 1})).div(s.view({1, -1}));
  Tensor zero_h = Tensor::zeros_like(H);
  Tensor Hp = ops::where(R.gt(Scalar(-1.0)), H, zero_h);
  Hp = ops::where(R.lt(Scalar(1.0)), Hp, zero_h);
  Tensor K = Hp.div(s.view({-1, 1})).div(s.view({1, -1}));
  Tensor crow = K.mul(C).sum(std::vector<int64_t>{1}, false);
  Tensor ccol = K.transpose(0, 1).mul(C).sum(std::vector<int64_t>{1}, false);
  Tensor coef = crow.add(ccol).div(s.mul(Scalar(2.0))).div(s);
  Tensor diagm =
      Tensor::eye(k, k, K.dtype(), K.device()).mul(coef.reshape({1, k}));
  Tensor GC = K.sub(diagm);
  return cov_apply_grad_mps(GC, p, self);
}

// ---------------------------------------------------------------------------
// _sum_dim_backward & mean_dim_backward
// ---------------------------------------------------------------------------

Tensor sum_dim_backward_kernel_mps(const Tensor& grad_output,
                                   const Tensor& self,
                                   const std::vector<int64_t>& dims,
                                   bool keepdim) {
  std::vector<int64_t> normalized;
  normalized.reserve(dims.size());
  for (int64_t d : dims) {
    if (d < 0) d += self.dim();
    if (d < 0 || d >= self.dim()) {
      TP_THROW(IndexError, "sum.dim backward: dimension out of range");
    }
    normalized.push_back(d);
  }
  std::sort(normalized.begin(), normalized.end());
  Tensor expanded = grad_output;
  if (!keepdim) {
    for (int64_t d : normalized) {
      expanded = expanded.unsqueeze(d);
    }
  }
  return expanded.expand(static_cast<std::vector<int64_t>>(self.shape()));
}

Tensor mean_dim_backward_kernel_mps(const Tensor& grad_output,
                                    const Tensor& self,
                                    const std::vector<int64_t>& dims,
                                    bool keepdim) {
  std::vector<int64_t> normalized;
  normalized.reserve(dims.size());
  for (int64_t d : dims) {
    if (d < 0) d += self.dim();
    if (d < 0 || d >= self.dim()) {
      TP_THROW(IndexError, "mean.dim backward: dimension out of range");
    }
    normalized.push_back(d);
  }
  std::sort(normalized.begin(), normalized.end());
  if (std::adjacent_find(normalized.begin(), normalized.end()) !=
      normalized.end()) {
    TP_THROW(RuntimeError, "mean.dim backward: duplicate dimensions");
  }
  Tensor expanded = grad_output;
  if (!keepdim) {
    for (int64_t d : normalized) {
      expanded = expanded.unsqueeze(d);
    }
  }
  int64_t count = 1;
  for (int64_t d : normalized) count *= self.size(d);
  Tensor grad =
      expanded.expand(static_cast<std::vector<int64_t>>(self.shape()))
          .div(Scalar(static_cast<double>(count)));
  return (grad.dtype() == self.dtype()) ? grad : grad.to(self.dtype());
}

// ---------------------------------------------------------------------------
// hash_tensor & hash_tensor.out (native Metal SIMDgroup XOR reduction)
// ---------------------------------------------------------------------------

void hash_tensor_check_mps(const Tensor& self, const std::vector<int64_t>& dims,
                           int64_t mode) {
  if (mode != 0) {
    TP_THROW(RuntimeError, "Unknown hash_tensor mode: ", mode);
  }
  if (self.numel() == 0) {
    TP_CHECK(!dims.empty(),
             "hash_tensor: Expected reduction dim to be specified for "
             "input.numel() == 0. Specify the reduction dim with the "
             "'dim' argument.");
  }
  for (int64_t d : dims) {
    if (self.dim() == 0) {
      TP_CHECK(d == 0 || d == -1,
               "hash_tensor: Expected reduction dim -1 or 0 for scalar "
               "but got ",
               d);
    } else {
      const int64_t wrapped = d < 0 ? d + self.dim() : d;
      TP_CHECK(wrapped >= 0 && wrapped < self.dim(),
               "hash_tensor: dimension out of range");
      TP_CHECK(self.size(wrapped) != 0, "hash_tensor: Expected reduction dim ",
               d, " to have non-zero size.");
    }
  }
}

void hash_tensor_into_mps(const Tensor& self, const std::vector<int64_t>& dims,
                          bool keepdim, int64_t mode, Tensor& result) {
  hash_tensor_check_mps(self, dims, mode);
  if (result.defined() && result.dtype() != DType::UInt64) {
    TP_THROW(RuntimeError,
             "hash_tensor: expected the result to have dtype uint64");
  }
  if (self.numel() == 0) {
    if (result.numel() > 0) {
      result.fill_(Scalar(static_cast<int64_t>(0)));
    }
    return;
  }

  const int64_t ndim = self.dim();
  std::vector<bool> mask(static_cast<size_t>(ndim), false);
  if (dims.empty()) {
    std::fill(mask.begin(), mask.end(), true);
  } else {
    for (int64_t d : dims) {
      const int64_t w = d < 0 ? d + ndim : d;
      if (w >= 0 && w < ndim) mask[static_cast<size_t>(w)] = true;
    }
  }

  std::vector<int64_t> perm;
  perm.reserve(static_cast<size_t>(ndim));
  int64_t rows = 1;
  int64_t cols = 1;
  for (int64_t i = 0; i < ndim; ++i) {
    if (!mask[static_cast<size_t>(i)]) {
      perm.push_back(i);
      rows *= self.size(i);
    }
  }
  for (int64_t i = 0; i < ndim; ++i) {
    if (mask[static_cast<size_t>(i)]) {
      perm.push_back(i);
      cols *= self.size(i);
    }
  }

  ReduceNoGradGuard ng;
  Tensor ordered = self;
  if (ndim > 0) {
    bool is_identity = true;
    for (int64_t i = 0; i < ndim; ++i) {
      if (perm[static_cast<size_t>(i)] != i) {
        is_identity = false;
        break;
      }
    }
    if (!is_identity) {
      ordered = self.permute(perm);
    }
  }
  Tensor src_c = materializeForGraph(ordered);
  id<MTLComputePipelineState> pso = get_cached_reduce_pso(
      "hash_tensor_xor_" + scalarToMetalTypeString(src_c.dtype()));
  if (!pso) {
    TP_THROW(NotImplementedError, "hash_tensor: unsupported input dtype on MPS");
  }

  const bool direct =
      result.is_contiguous() && result.storage_offset() == 0;
  Tensor out_buf_t =
      direct ? result
             : emptyMPS(static_cast<std::vector<int64_t>>(result.shape()),
                        DType::UInt64, self.device());
  id<MTLBuffer> out_buf = mtlBufferOf(out_buf_t);
  id<MTLBuffer> src_buf = mtlBufferOf(src_c);
  HostHashReduceParams params{static_cast<uint32_t>(rows),
                              static_cast<uint32_t>(cols)};
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBuffer:src_buf offset:0 atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows),
                                                1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  if (!direct) {
    result.copy_(out_buf_t);
  }
}

Tensor hash_tensor_kernel_mps(const Tensor& self,
                              const std::vector<int64_t>& dims, bool keepdim,
                              int64_t mode) {
  hash_tensor_check_mps(self, dims, mode);
  const int64_t ndim = self.dim();
  std::vector<int64_t> axes;
  if (dims.empty()) {
    for (int64_t d = 0; d < ndim; ++d) axes.push_back(d);
  } else {
    axes = normalize_dims(dims, ndim);
  }
  const std::vector<int64_t> out_shape =
      (ndim == 0) ? std::vector<int64_t>{}
                  : compute_out_shape(
                        static_cast<std::vector<int64_t>>(self.shape()), axes,
                        keepdim);
  Tensor result = emptyMPS(out_shape, DType::UInt64, self.device());
  hash_tensor_into_mps(self, dims, keepdim, mode, result);
  return result;
}

Tensor& hash_tensor_out_kernel_mps(const Tensor& self,
                                   const std::vector<int64_t>& dims,
                                   bool keepdim, int64_t mode, Tensor& result) {
  if (!result.defined()) {
    write_reduce_out(result, hash_tensor_kernel_mps(self, dims, keepdim, mode));
    return result;
  }
  hash_tensor_check_mps(self, dims, mode);
  const int64_t ndim = self.dim();
  std::vector<int64_t> axes;
  if (dims.empty()) {
    for (int64_t d = 0; d < ndim; ++d) axes.push_back(d);
  } else {
    axes = normalize_dims(dims, ndim);
  }
  const std::vector<int64_t> want =
      (ndim == 0) ? std::vector<int64_t>{}
                  : compute_out_shape(
                        static_cast<std::vector<int64_t>>(self.shape()), axes,
                        keepdim);
  if (static_cast<std::vector<int64_t>>(result.shape()) != want) {
    TP_THROW(RuntimeError,
             "hash_tensor.out: the result shape must match the input "
             "reduced over the requested dims");
  }
  hash_tensor_into_mps(self, dims, keepdim, mode, result);
  return result;
}

// ---------------------------------------------------------------------------
// sum_abs_error & sum_squared_error
// ---------------------------------------------------------------------------

Tensor dual_error_reduce_mps(const Tensor& self, const Tensor& other,
                             const std::vector<int64_t>& dims, bool keepdim,
                             bool squared) {
  if (self.sizes() != other.sizes()) {
    TP_THROW(RuntimeError, "fused reduce: inputs must have the same shape");
  }
  const bool self_float = isFloatingType(self.dtype());
  const bool other_float = isFloatingType(other.dtype());
  DType out_dtype =
      (self_float || other_float)
          ? (self_float ? self.dtype() : other.dtype())
          : (isIntegralType(self.dtype(), true) ? DType::Int64 : self.dtype());
  if (out_dtype == DType::Float16 || out_dtype == DType::BFloat16) {
    out_dtype = DType::Float32;
  }
  ReduceNoGradGuard ng;
  Tensor a = (self.dtype() == out_dtype) ? self : self.to(out_dtype);
  Tensor b = (other.dtype() == out_dtype) ? other : other.to(out_dtype);
  Tensor diff = a - b;
  Tensor elem = squared ? (diff * diff) : diff.abs();
  if (self.dim() == 0) {
    return keepdim ? elem.reshape({1}) : elem;
  }
  if (dims.empty() && !keepdim) {
    return sum_kernel(elem, out_dtype);
  }
  return sum_dim_kernel(elem, dims, keepdim, out_dtype);
}

Tensor sum_abs_error_kernel_mps(const Tensor& self, const Tensor& other,
                                const std::vector<int64_t>& dims,
                                bool keepdim) {
  return dual_error_reduce_mps(self, other, dims, keepdim, /*squared=*/false);
}

Tensor sum_squared_error_kernel_mps(const Tensor& self, const Tensor& other,
                                    const std::vector<int64_t>& dims,
                                    bool keepdim) {
  return dual_error_reduce_mps(self, other, dims, keepdim, /*squared=*/true);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(MPS, ReductionKernels) {
  m.impl("sum", sum_kernel);
  m.impl("sum.dim_IntList", sum_dim_kernel);
  m.impl("mean", mean_kernel);
  m.impl("mean.dim", mean_dim_kernel);
  m.impl("max", max_kernel);
  m.impl("min", min_kernel);
  m.impl("prod", prod_kernel);
  m.impl("prod.dim_IntList", prod_dim_kernel);
  m.impl("amax", amax_kernel);
  m.impl("amin", amin_kernel);
  m.impl("aminmax", aminmax_kernel_mps);
  m.impl("_aminmax", aminmax_all_kernel_mps);
  m.impl("_aminmax.dim", aminmax_dim_kernel_mps);
  m.impl("all", all_kernel);
  m.impl("all.dim", all_dim_int_kernel);
  m.impl("any", any_kernel);
  m.impl("any.dim", any_dim_int_kernel);
  m.impl("var", var_kernel);
  m.impl("var.dim", var_dim_kernel);
  m.impl("std", std_kernel);
  m.impl("std.dim", std_dim_kernel);
  m.impl("var_mean", var_mean_kernel_mps);
  m.impl("std_mean", std_mean_kernel_mps);
  m.impl("argmax", argmax_kernel);
  m.impl("argmin", argmin_kernel);
  m.impl("max.dim", max_dim_kernel);
  m.impl("min.dim", min_dim_kernel);
  m.impl("median", median_kernel_mps);
  m.impl("nanmedian", nanmedian_kernel_mps);
  m.impl("nanmedian.dim", nanmedian_dim_kernel_mps);
  m.impl("nanmedian.dim_values", nanmedian_dim_values_kernel_mps);
  m.impl("count_nonzero", count_nonzero_kernel_mps);
  m.impl("diff", diff_kernel_mps);
  m.impl("renorm", renorm_kernel_mps);
  m.impl("renorm_", renorm_inplace_kernel_mps);
  m.impl("linalg_vector_norm", linalg_vector_norm_kernel);
  m.impl("linalg_vector_norm.out", linalg_vector_norm_out_kernel);
  m.impl("frobenius_norm.dim", frobenius_norm_dim_kernel_mps);
  m.impl("frobenius_norm.out", frobenius_norm_out_kernel_mps);
  m.impl("histogram.bin_ct", histogram_bin_ct_kernel_mps);
  m.impl("histogram.bins_tensor", histogram_bins_tensor_kernel_mps);
  m.impl("cov", cov_kernel_mps);
  m.impl("corrcoef", corrcoef_kernel_mps);
  m.impl("_cov_backward", cov_backward_kernel_mps);
  m.impl("_corrcoef_backward", corrcoef_backward_kernel_mps);
  m.impl("_sum_dim_backward", sum_dim_backward_kernel_mps);
  m.impl("mean_dim_backward", mean_dim_backward_kernel_mps);
  m.impl("hash_tensor", hash_tensor_kernel_mps);
  m.impl("hash_tensor.out", hash_tensor_out_kernel_mps);
  m.impl("sum_abs_error", sum_abs_error_kernel_mps);
  m.impl("sum_squared_error", sum_squared_error_kernel_mps);
}

} // namespace mps
} // namespace tensorplay
