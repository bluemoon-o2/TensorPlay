#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "OperationUtils.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"

#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>
#include <string>
#include <vector>

namespace tensorplay {
namespace mps {

namespace {

void validate_pad_args(const char* op_name, const Tensor& self,
                       const std::vector<int64_t>& pad, bool is_reflect) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, "(): input must be on MPS");
  }
  if (pad.size() % 2 != 0) {
    TP_THROW(ValueError, "Length of pad must be even but instead it equals ",
             pad.size());
  }
  const int64_t l_inp = self.dim();
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
  if (l_inp < l_pad) {
    TP_THROW(ValueError,
             "Length of pad should be no more than twice the number of "
             "dimensions of the input. Pad length is ",
             pad.size(), " while the input has ", l_inp, " dimensions.");
  }
  if (is_reflect) {
    for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
      const int64_t dim = l_inp - 1 - pdim;
      const int64_t left = pad[2 * pdim];
      const int64_t right = pad[2 * pdim + 1];
      if (left >= self.size(dim) || right >= self.size(dim)) {
        TP_THROW(ValueError, op_name,
                 "(): Padding size should be less than the corresponding input "
                 "dimension, got padding (",
                 left, ", ", right, ") for dimension ", dim, " of size ",
                 self.size(dim));
      }
    }
  }
}

std::vector<int64_t> compute_padded_shape(const std::vector<int64_t>& in_shape,
                                          const std::vector<int64_t>& pad) {
  const int64_t l_inp = static_cast<int64_t>(in_shape.size());
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
  std::vector<int64_t> out_shape(in_shape.begin(), in_shape.end());
  for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
    const int64_t dim = l_inp - 1 - pdim;
    const int64_t left = pad[2 * pdim];
    const int64_t right = pad[2 * pdim + 1];
    const int64_t new_dim = in_shape[dim] + left + right;
    if (new_dim < 0) {
      TP_THROW(ValueError, "The input size ", in_shape[dim],
               ", plus negative padding ", left, " and ", right,
               " resulted in a negative output size, which is invalid. Check "
               "dimension ",
               dim, " of your input.");
    }
    out_shape[dim] = new_dim;
  }
  return out_shape;
}

std::string pad_vec_key(const std::vector<int64_t>& pad) {
  std::string out;
  for (size_t i = 0; i < pad.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += std::to_string(pad[i]);
  }
  return out;
}

// Runs cached MPSGraph reflect or replicate padding (forward).
Tensor graph_pad_forward(const char* op_name, const Tensor& self,
                         const std::vector<int64_t>& pad,
                         MPSGraphPaddingMode mode) {
  validate_pad_args(op_name, self, pad, mode == MPSGraphPaddingModeReflect);
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> out_shape = compute_padded_shape(in_shape, pad);

  Tensor output = Tensor(out_shape, self.dtype(), self.device());
  if (output.numel() == 0) {
    return output;
  }
  if (pad.empty()) {
    output.copy_(self);
    return output;
  }

  // Apply any negative padding as a crop first so MPSGraph only receives
  // non-negative left/right pad amounts.
  Tensor cropped = self;
  const int64_t l_inp = self.dim();
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
  bool any_positive = false;
  std::vector<int64_t> pos_pad(pad.size(), 0);
  for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
    const int64_t dim = l_inp - 1 - pdim;
    const int64_t left = pad[2 * pdim];
    const int64_t right = pad[2 * pdim + 1];
    if (left < 0) {
      cropped = cropped.slice(dim, -left, cropped.size(dim));
    } else if (left > 0) {
      pos_pad[2 * pdim] = left;
      any_positive = true;
    }
    if (right < 0) {
      cropped = cropped.slice(dim, 0, cropped.size(dim) + right);
    } else if (right > 0) {
      pos_pad[2 * pdim + 1] = right;
      any_positive = true;
    }
  }
  if (!any_positive) {
    output.copy_(cropped);
    return output;
  }
  if (mode == MPSGraphPaddingModeReflect) {
    for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
      const int64_t dim = l_inp - 1 - pdim;
      if (pos_pad[2 * pdim] >= cropped.size(dim) ||
          pos_pad[2 * pdim + 1] >= cropped.size(dim)) {
        TP_THROW(ValueError, op_name,
                 "(): Reflection padding must be less than cropped dimension "
                 "size ",
                 cropped.size(dim));
      }
    }
  }

  Tensor self_c = materializeForGraph(cropped);
  const std::vector<int64_t> crop_shape =
      static_cast<std::vector<int64_t>>(self_c.shape());
  const int64_t ndims = self_c.dim();
  const std::string key = graphKey(
      op_name,
      {shapeKey(crop_shape), shapeKey(out_shape), dtypeKey(self_c.dtype()),
       pad_vec_key(pos_pad)});

  @autoreleasepool {
    @try {
      MPSShape* inShape = getMPSShape(crop_shape);
      MPSShape* outShape = getMPSShape(out_shape);
      const MPSDataType dt = (self_c.dtype() == DType::Bool)
                                 ? MPSDataTypeInt8
                                 : getMPSDataType(self_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        std::vector<NSNumber*> leftVec(ndims, @(0));
        std::vector<NSNumber*> rightVec(ndims, @(0));
        for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
          const int64_t dim = ndims - 1 - pdim;
          leftVec[dim] = @(pos_pad[2 * pdim]);
          rightVec[dim] = @(pos_pad[2 * pdim + 1]);
        }
        MPSShape* leftPad =
            [NSArray arrayWithObjects:leftVec.data() count:ndims];
        MPSShape* rightPad =
            [NSArray arrayWithObjects:rightVec.data() count:ndims];

        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:inShape dataType:dt name:@"x"];
        MPSGraphTensor* padded = [graph padTensor:xt
                                  withPaddingMode:mode
                                      leftPadding:leftPad
                                     rightPadding:rightPad
                                    constantValue:0.0
                                             name:nil];
        entry = new CachedGraph{graph, [xt retain], nil, nil, [padded retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(self_c)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* outData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(output)
                                                  shape:outShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->input0 : inData};
      NSDictionary* results = @{entry->result : outData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS ", op_name, " failed: ", reason));
    }
  }
  return output;
}

// Runs cached MPSGraph reflect or replicate padding backward.
Tensor graph_pad_backward(const char* op_name, const Tensor& grad_output,
                          const Tensor& self, const std::vector<int64_t>& pad,
                          MPSGraphPaddingMode mode) {
  validate_pad_args(op_name, self, pad, mode == MPSGraphPaddingModeReflect);
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> go_shape =
      static_cast<std::vector<int64_t>>(grad_output.shape());
  const std::vector<int64_t> expected_go = compute_padded_shape(in_shape, pad);
  if (go_shape != expected_go) {
    TP_THROW(ValueError, op_name,
             "(): grad_output shape does not match padded input shape");
  }

  Tensor grad_input = Tensor(in_shape, grad_output.dtype(), grad_output.device());
  if (grad_input.numel() == 0) {
    return grad_input;
  }
  if (grad_output.numel() == 0) {
    grad_input.fill_(Scalar(0));
    return grad_input;
  }
  if (pad.empty()) {
    grad_input.copy_(grad_output);
    return grad_input;
  }

  // Pure-crop backward (no positive padding): zero canvas + copy grad_output
  // into the uncropped interior slice without MPSGraph.
  bool any_positive = false;
  for (int64_t v : pad) {
    if (v > 0) {
      any_positive = true;
      break;
    }
  }
  if (!any_positive) {
    grad_input.fill_(Scalar(0));
    Tensor interior = grad_input;
    const int64_t l_inp = grad_input.dim();
    const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
    for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
      const int64_t dim = l_inp - 1 - pdim;
      const int64_t left = pad[2 * pdim];
      const int64_t right = pad[2 * pdim + 1];
      if (left < 0) {
        interior = interior.slice(dim, -left, interior.size(dim));
      }
      if (right < 0) {
        interior = interior.slice(dim, 0, interior.size(dim) + right);
      }
    }
    interior.copy_(grad_output);
    return grad_input;
  }

  Tensor dy_c = materializeForGraph(grad_output);
  Tensor x_c = materializeForGraph(self);
  const int64_t ndims = x_c.dim();
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
  const std::string key = graphKey(
      op_name,
      {shapeKey(go_shape), shapeKey(in_shape), dtypeKey(dy_c.dtype()),
       pad_vec_key(pad)});

  @autoreleasepool {
    @try {
      MPSShape* goShape = getMPSShape(go_shape);
      MPSShape* inShape = getMPSShape(in_shape);
      const MPSDataType dt = getMPSDataType(dy_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        const uint32_t dims_mask = (1U << ndims) - 1U;
        uint32_t start_mask = dims_mask;
        uint32_t end_mask = dims_mask;
        std::vector<NSNumber*> leftVec(ndims, @(0));
        std::vector<NSNumber*> rightVec(ndims, @(0));
        std::vector<NSNumber*> startsVec(ndims, @(0));
        std::vector<NSNumber*> endsVec(ndims, @(0));
        std::vector<NSNumber*> stridesVec(ndims, @(1));

        for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
          const int64_t dim = ndims - 1 - pdim;
          const int64_t left = pad[2 * pdim];
          const int64_t right = pad[2 * pdim + 1];
          if (left < 0) {
            leftVec[dim] = @(0);
            startsVec[dim] = @(-left);
            start_mask &= ~(1U << dim);
          } else {
            leftVec[dim] = @(left);
          }
          if (right < 0) {
            rightVec[dim] = @(0);
            endsVec[dim] = @(in_shape[dim] + right);
            end_mask &= ~(1U << dim);
          } else {
            rightVec[dim] = @(right);
          }
        }
        MPSShape* leftPad =
            [NSArray arrayWithObjects:leftVec.data() count:ndims];
        MPSShape* rightPad =
            [NSArray arrayWithObjects:rightVec.data() count:ndims];
        const bool needs_slice =
            (start_mask != dims_mask) || (end_mask != dims_mask);

        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* dyt =
            [graph placeholderWithShape:goShape dataType:dt name:@"dy"];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:inShape dataType:dt name:@"x"];

        // When mixed negative+positive padding is present, slice `xt` first so
        // `sourceTensor` matches the cropped pre-pad shape expected by
        // `padGradientWithIncomingGradientTensor`, then scatter via
        // `sliceGradientTensor` back to the original input shape.
        MPSGraphTensor* pad_src = xt;
        NSArray<NSNumber*>* startsArr = nil;
        NSArray<NSNumber*>* endsArr = nil;
        NSArray<NSNumber*>* stridesArr = nil;
        if (needs_slice) {
          startsArr = [NSArray arrayWithObjects:startsVec.data() count:ndims];
          endsArr = [NSArray arrayWithObjects:endsVec.data() count:ndims];
          stridesArr = [NSArray arrayWithObjects:stridesVec.data() count:ndims];
          pad_src = [graph sliceTensor:xt
                                starts:startsArr
                                  ends:endsArr
                               strides:stridesArr
                             startMask:start_mask
                               endMask:end_mask
                           squeezeMask:0
                                  name:nil];
        }
        MPSGraphTensor* pad_grad =
            [graph padGradientWithIncomingGradientTensor:dyt
                                            sourceTensor:pad_src
                                             paddingMode:mode
                                             leftPadding:leftPad
                                            rightPadding:rightPad
                                                    name:nil];
        MPSGraphTensor* result = pad_grad;
        if (needs_slice) {
          MPSGraphTensor* fwdInShape = [graph shapeOfTensor:xt name:nil];
          result = [graph sliceGradientTensor:pad_grad
                             fwdInShapeTensor:fwdInShape
                                       starts:startsArr
                                         ends:endsArr
                                      strides:stridesArr
                                    startMask:start_mask
                                      endMask:end_mask
                                  squeezeMask:0
                                         name:nil];
        }
        entry = new CachedGraph{graph, [dyt retain], [xt retain], nil,
                                [result retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* dyData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(dy_c)
                                                  shape:goShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* xData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* dxData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(grad_input)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->input0 : dyData, entry->input1 : xData};
      NSDictionary* results = @{entry->result : dxData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS ", op_name, " failed: ", reason));
    }
  }
  return grad_input;
}

} // namespace

// ---------------------------------------------------------------------------
// constant_pad_nd & constant_pad_nd_backward
//
// Negative padding crops the input. Positive padding fills an output
// canvas and copies the retained input into its interior. Pure-crop paths
// skip fill_ and clone the sliced view directly.
// ---------------------------------------------------------------------------

Tensor constant_pad_nd_kernel(const Tensor& self,
                              const std::vector<int64_t>& pad,
                              const Scalar& value) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "constant_pad_nd(): input must be on MPS");
  }
  const std::vector<int64_t> input_sizes =
      static_cast<std::vector<int64_t>>(self.shape());
  const int64_t l_inp = self.dim();
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;

  if (pad.size() % 2 != 0) {
    TP_THROW(ValueError, "Length of pad must be even but instead it equals ",
             pad.size());
  }
  if (l_inp < l_pad) {
    TP_THROW(ValueError,
             "Length of pad should be no more than twice the number of "
             "dimensions of the input. Pad length is ",
             pad.size(), " while the input has ", l_inp, " dimensions.");
  }

  bool all_pads_non_positive = true;
  Tensor cropped = self;
  for (int64_t i = 0; i < l_pad; ++i) {
    const int64_t dim = l_inp - l_pad + i;
    const int64_t pad_idx = 2 * (l_pad - i - 1);
    const int64_t left = pad[pad_idx];
    const int64_t right = pad[pad_idx + 1];
    const int64_t new_dim = input_sizes[dim] + left + right;
    if (new_dim < 0) {
      TP_THROW(ValueError, "The input size ", input_sizes[dim],
               ", plus negative padding ", left, " and ", right,
               " resulted in a negative output size, which is invalid. Check "
               "dimension ",
               dim, " of your input.");
    }
    if (left < 0) {
      cropped = cropped.slice(dim, -left, cropped.size(dim));
    } else if (left > 0) {
      all_pads_non_positive = false;
    }
    if (right < 0) {
      cropped = cropped.slice(dim, 0, cropped.size(dim) + right);
    } else if (right > 0) {
      all_pads_non_positive = false;
    }
  }

  // Pure crop (including every backward pass of positive constant padding):
  // single copy without pre-filling an output canvas.
  if (all_pads_non_positive) {
    return cropped.clone();
  }

  std::vector<int64_t> new_shape = compute_padded_shape(input_sizes, pad);
  Tensor output = Tensor(new_shape, self.dtype(), self.device());
  if (output.numel() == 0) {
    return output;
  }

  Tensor interior = output;
  for (int64_t i = 0; i < l_pad; ++i) {
    const int64_t dim = l_inp - l_pad + i;
    const int64_t pad_idx = 2 * (l_pad - i - 1);
    const int64_t left = pad[pad_idx];
    const int64_t right = pad[pad_idx + 1];
    if (left > 0) {
      interior = interior.slice(dim, left, interior.size(dim));
    }
    if (right > 0) {
      interior = interior.slice(dim, 0, interior.size(dim) - right);
    }
  }
  output.fill_(value);
  interior.copy_(cropped);
  return output;
}

Tensor constant_pad_nd_backward_kernel(const Tensor& grad_output,
                                       const std::vector<int64_t>& pad) {
  std::vector<int64_t> negated_pad(pad.size());
  for (size_t i = 0; i < pad.size(); ++i) {
    negated_pad[i] = -pad[i];
  }
  return constant_pad_nd_kernel(grad_output, negated_pad, Scalar(0));
}

// ---------------------------------------------------------------------------
// reflection_pad_* and replication_pad_* (1D / 2D / 3D / ND, fwd + bwd)
// ---------------------------------------------------------------------------

Tensor reflection_pad_nd_kernel(const Tensor& self,
                                const std::vector<int64_t>& pad) {
  return graph_pad_forward("reflection_pad_nd", self, pad,
                           MPSGraphPaddingModeReflect);
}

Tensor reflection_pad_nd_backward_kernel(const Tensor& grad_output,
                                         const Tensor& self,
                                         const std::vector<int64_t>& pad) {
  return graph_pad_backward("reflection_pad_nd_backward", grad_output, self,
                            pad, MPSGraphPaddingModeReflect);
}

Tensor replication_pad_nd_kernel(const Tensor& self,
                                 const std::vector<int64_t>& pad) {
  return graph_pad_forward("replication_pad_nd", self, pad,
                           MPSGraphPaddingModeClampToEdge);
}

Tensor replication_pad_nd_backward_kernel(const Tensor& grad_output,
                                          const Tensor& self,
                                          const std::vector<int64_t>& pad) {
  return graph_pad_backward("replication_pad_nd_backward", grad_output, self,
                            pad, MPSGraphPaddingModeClampToEdge);
}

// ---------------------------------------------------------------------------
// circular_pad_nd & circular_pad_nd_backward (native Metal)
// ---------------------------------------------------------------------------

namespace {

struct CircularPadParamsHost {
  uint32_t ndim;
  uint32_t k_padded;
  int32_t pad_pairs[8];
  int32_t src_sizes[8];
  int64_t src_strides[8];
  int32_t dst_sizes[8];
  int64_t dst_strides[8];
  uint64_t total;
};

void validate_circular_pad_args(const char* op_name, const Tensor& self,
                                const std::vector<int64_t>& pad) {
  validate_pad_args(op_name, self, pad, /*is_reflect=*/false);
  const int64_t ndim = self.dim();
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
  if (ndim > 8 || l_pad > 4) {
    TP_THROW(ValueError, op_name,
             "(): circular padding supports up to 8D tensors and 4 padded "
             "dimensions");
  }
  for (int64_t pdim = 0; pdim < l_pad; ++pdim) {
    const int64_t dim = ndim - 1 - pdim;
    const int64_t sz = self.size(dim);
    const int64_t left = pad[static_cast<size_t>(2 * pdim)];
    const int64_t right = pad[static_cast<size_t>(2 * pdim + 1)];
    if (left > sz || right > sz) {
      TP_THROW(ValueError, op_name,
               "(): padding value causes wrapping around more than once");
    }
  }
}

CircularPadParamsHost build_circular_pad_params(
    const std::vector<int64_t>& src_shape,
    const std::vector<int64_t>& dst_shape,
    const std::vector<int64_t>& pad) {
  CircularPadParamsHost p{};
  const int64_t ndim = static_cast<int64_t>(src_shape.size());
  const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
  p.ndim = static_cast<uint32_t>(ndim);
  p.k_padded = static_cast<uint32_t>(l_pad);
  for (int64_t i = 0; i < l_pad; ++i) {
    p.pad_pairs[2 * i] = static_cast<int32_t>(pad[static_cast<size_t>(2 * i)]);
    p.pad_pairs[2 * i + 1] =
        static_cast<int32_t>(pad[static_cast<size_t>(2 * i + 1)]);
  }
  int64_t s_stride = 1;
  int64_t d_stride = 1;
  for (int64_t d = ndim - 1; d >= 0; --d) {
    p.src_sizes[d] = static_cast<int32_t>(src_shape[static_cast<size_t>(d)]);
    p.dst_sizes[d] = static_cast<int32_t>(dst_shape[static_cast<size_t>(d)]);
    p.src_strides[d] = s_stride;
    p.dst_strides[d] = d_stride;
    s_stride *= src_shape[static_cast<size_t>(d)];
    d_stride *= dst_shape[static_cast<size_t>(d)];
  }
  p.total = static_cast<uint64_t>(d_stride);
  return p;
}

} // namespace

Tensor circular_pad_nd_kernel(const Tensor& self,
                              const std::vector<int64_t>& pad) {
  validate_circular_pad_args("circular_pad_nd", self, pad);
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> out_shape = compute_padded_shape(in_shape, pad);
  Tensor output = Tensor::empty(out_shape, self.dtype(), self.device());
  if (output.numel() == 0) {
    return output;
  }
  if (pad.empty()) {
    output.copy_(self);
    return output;
  }

  Tensor self_c = materializeForGraph(self);
  CircularPadParamsHost params =
      build_circular_pad_params(in_shape, out_shape, pad);
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "circular_pad_fwd_" + scalarToMetalTypeString(self_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, self_c, output, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total));
    }
  });
  return output;
}

Tensor circular_pad_nd_backward_kernel(const Tensor& grad_output,
                                       const Tensor& self,
                                       const std::vector<int64_t>& pad) {
  validate_circular_pad_args("circular_pad_nd_backward", self, pad);
  const std::vector<int64_t> in_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> go_shape =
      static_cast<std::vector<int64_t>>(grad_output.shape());
  const std::vector<int64_t> expected_go = compute_padded_shape(in_shape, pad);
  if (go_shape != expected_go) {
    TP_THROW(ValueError,
             "circular_pad_nd_backward(): grad_output shape does not match "
             "padded input shape");
  }
  const DType go_dt = grad_output.dtype();
  Tensor grad_input = Tensor::zeros(in_shape, go_dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  if (pad.empty()) {
    grad_input.copy_(grad_output);
    return grad_input;
  }
  if (go_dt != DType::Float32 && go_dt != DType::Float16 &&
      go_dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "circular_pad_nd_backward on MPS supports float32/float16/bfloat16");
  }

  Tensor go_c = materializeForGraph(grad_output);
  Tensor gi_f32 = (go_dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(in_shape, DType::Float32, grad_output.device());
  CircularPadParamsHost params =
      build_circular_pad_params(in_shape, go_shape, pad);
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "circular_pad_bwd_f32_" + scalarToMetalTypeString(go_dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total));
    }
  });
  return (go_dt == DType::Float32) ? gi_f32 : gi_f32.to(go_dt);
}

TENSORPLAY_LIBRARY_IMPL(MPS, PadKernels) {
  m.impl("constant_pad_nd", constant_pad_nd_kernel);
  m.impl("constant_pad_nd_backward", constant_pad_nd_backward_kernel);
  m.impl("reflection_pad_nd", reflection_pad_nd_kernel);
  m.impl("reflection_pad_nd_backward", reflection_pad_nd_backward_kernel);
  m.impl("reflection_pad1d", reflection_pad_nd_kernel);
  m.impl("reflection_pad2d", reflection_pad_nd_kernel);
  m.impl("reflection_pad3d", reflection_pad_nd_kernel);
  m.impl("reflection_pad1d_backward", reflection_pad_nd_backward_kernel);
  m.impl("reflection_pad2d_backward", reflection_pad_nd_backward_kernel);
  m.impl("reflection_pad3d_backward", reflection_pad_nd_backward_kernel);
  m.impl("replication_pad_nd", replication_pad_nd_kernel);
  m.impl("replication_pad_nd_backward", replication_pad_nd_backward_kernel);
  m.impl("replication_pad1d", replication_pad_nd_kernel);
  m.impl("replication_pad2d", replication_pad_nd_kernel);
  m.impl("replication_pad3d", replication_pad_nd_kernel);
  m.impl("replication_pad1d_backward", replication_pad_nd_backward_kernel);
  m.impl("replication_pad2d_backward", replication_pad_nd_backward_kernel);
  m.impl("replication_pad3d_backward", replication_pad_nd_backward_kernel);
  m.impl("circular_pad_nd", circular_pad_nd_kernel);
  m.impl("circular_pad_nd_backward", circular_pad_nd_backward_kernel);
}

} // namespace mps
} // namespace tensorplay
