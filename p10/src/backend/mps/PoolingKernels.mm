#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "OperationUtils.h"
#include "OutWrite.h"
#include "Scalar.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"

#include <Metal/Metal.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace mps {

namespace {

int64_t floor_div(int64_t a, int64_t b) {
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) {
    --q;
  }
  return q;
}

int64_t ceil_div(int64_t a, int64_t b) {
  return -floor_div(-a, b);
}

int64_t pool_output_size(int64_t input, int64_t kernel, int64_t stride,
                         int64_t pad, int64_t dilation, bool ceil_mode) {
  const int64_t d = input + 2 * pad - dilation * (kernel - 1) - 1;
  int64_t out =
      ceil_mode ? ceil_div(d, stride) + 1 : floor_div(d, stride) + 1;
  if (ceil_mode && ((out - 1) * stride >= input + pad)) {
    --out;
  }
  return out;
}

void normalize_pool_params(const std::vector<int64_t>& kernel,
                           const std::vector<int64_t>& stride,
                           const std::vector<int64_t>& padding,
                           int64_t& kH, int64_t& kW, int64_t& dH, int64_t& dW,
                           int64_t& padH, int64_t& padW) {
  kH = kernel[0];
  kW = kernel.size() == 2 ? kernel[1] : kernel[0];
  dH = stride.empty() ? kH : stride[0];
  dW = stride.empty() ? kW : (stride.size() == 2 ? stride[1] : stride[0]);
  padH = padding.empty() ? 0 : padding[0];
  padW = padding.empty() ? 0 : (padding.size() == 2 ? padding[1] : padding[0]);
}

void normalize_dilation(const std::vector<int64_t>& dilation,
                        int64_t& dilH, int64_t& dilW) {
  dilH = dilation.empty() ? 1 : dilation[0];
  dilW = dilation.empty() ? 1 : (dilation.size() == 2 ? dilation[1] : dilation[0]);
}

MPSGraphPooling2DOpDescriptor* poolingDescriptor(
    int64_t kH, int64_t kW, int64_t dH, int64_t dW, int64_t padH,
    int64_t padW, int64_t dilH, int64_t dilW, bool ceil_mode,
    bool count_include_pad) {
  MPSGraphPooling2DOpDescriptor* desc = [MPSGraphPooling2DOpDescriptor
      descriptorWithKernelWidth:kW
                   kernelHeight:kH
                      strideInX:dW
                      strideInY:dH
                dilationRateInX:dilW
                dilationRateInY:dilH
                    paddingLeft:padW
                   paddingRight:(ceil_mode && padW > 0) ? (padW * dW) : padW
                     paddingTop:padH
                  paddingBottom:(ceil_mode && padH > 0) ? (padH * dH) : padH
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:MPSGraphTensorNamedDataLayoutNCHW];
  desc.ceilMode = (padW == 0 && padH == 0) ? ceil_mode : false;
  desc.includeZeroPadToAverage = count_include_pad;
  return desc;
}

} // namespace

// ---------------------------------------------------------------------------
// avg_pool2d & avg_pool2d_backward
// ---------------------------------------------------------------------------

Tensor avg_pool2d_kernel(const Tensor& input,
                         const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& padding, bool ceil_mode,
                         bool count_include_pad,
                         std::optional<int64_t> divisor_override) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "avg_pool2d(): input must be on the MPS device");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(RuntimeError, "avg_pool2d(): Expected 3D or 4D input");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);

  int64_t kH = 0, kW = 0, dH = 0, dW = 0, padH = 0, padW = 0;
  normalize_pool_params(kernel_size, stride, padding, kH, kW, dH, dW, padH,
                        padW);
  const int64_t outH = pool_output_size(H, kH, dH, padH, 1, ceil_mode);
  const int64_t outW = pool_output_size(W, kW, dW, padW, 1, ceil_mode);

  const bool use_divisor = divisor_override.has_value() &&
                           divisor_override.value() != 0;
  const double divisor_scale =
      use_divisor
          ? static_cast<double>(kH * kW) / static_cast<double>(*divisor_override)
          : 1.0;

  std::vector<int64_t> out_shape = {N, C, outH, outW};
  Tensor output = Tensor(out_shape, x.dtype(), x.device());
  if (output.numel() == 0) {
    return batched ? output : output.squeeze(0);
  }

  Tensor x_c = materializeForGraph(x);
  const std::vector<int64_t> x_shape =
      static_cast<std::vector<int64_t>>(x_c.shape());
  const bool explicit_pad = count_include_pad && ceil_mode && (padH > 0 || padW > 0);
  const std::string key = graphKey(
      "avg_pool2d",
      {shapeKey(x_shape), dtypeKey(x_c.dtype()),
       std::to_string(kH), std::to_string(kW), std::to_string(dH),
       std::to_string(dW), std::to_string(padH), std::to_string(padW),
       std::string(ceil_mode ? "ceil" : "floor"),
       std::string(count_include_pad ? "pad" : "nopad"),
       std::string(use_divisor ? "div" : "nodiv"),
       scalarKey(Scalar(divisor_scale))});
  @autoreleasepool {
    @try {
      MPSShape* inShape = getMPSShape(x_shape);
      MPSShape* outShape = getMPSShape(out_shape);
      const MPSDataType dt = getMPSDataType(x_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt = [graph placeholderWithShape:inShape
                                                dataType:dt
                                                    name:@"x"];
        MPSGraphTensor* src = xt;
        int64_t desc_padH = padH;
        int64_t desc_padW = padW;
        if (explicit_pad) {
          MPSShape* padShape = @[ @0, @0, @(padH), @(padW) ];
          src = [graph padTensor:xt
                 withPaddingMode:MPSGraphPaddingModeZero
                     leftPadding:padShape
                    rightPadding:padShape
                   constantValue:0.0
                            name:nil];
          src = [graph identityWithTensor:src name:nil];
          desc_padH = 0;
          desc_padW = 0;
        }
        MPSGraphPooling2DOpDescriptor* desc = poolingDescriptor(
            kH, kW, dH, dW, desc_padH, desc_padW, 1, 1, ceil_mode,
            use_divisor ? true : (explicit_pad ? false : count_include_pad));
        MPSGraphTensor* pooled =
            [graph avgPooling2DWithSourceTensor:src descriptor:desc name:nil];
        MPSGraphTensor* result = pooled;
        if (use_divisor) {
          MPSGraphTensor* scaleTensor =
              [graph constantWithScalar:divisor_scale dataType:dt];
          result = [graph multiplicationWithPrimaryTensor:pooled
                                          secondaryTensor:scaleTensor
                                                     name:nil];
        }
        entry = new CachedGraph{graph, [xt retain], nil, nil, [result retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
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
          tensorplay::detail::format_msg("MPS avg_pool2d failed: ", reason));
    }
  }
  return batched ? output : output.squeeze(0);
}

Tensor avg_pool2d_backward_kernel(const Tensor& grad_output,
                                  const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  bool ceil_mode, bool count_include_pad,
                                  std::optional<int64_t> divisor_override) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "avg_pool2d_backward(): input and grad_output must be on MPS");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(RuntimeError, "avg_pool2d_backward(): Expected 3D or 4D input");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  Tensor dy = batched ? grad_output : grad_output.unsqueeze(0);
  const std::vector<int64_t> x_shape =
      static_cast<std::vector<int64_t>>(x.shape());

  int64_t kH = 0, kW = 0, dH = 0, dW = 0, padH = 0, padW = 0;
  normalize_pool_params(kernel_size, stride, padding, kH, kW, dH, dW, padH,
                        padW);

  const bool use_divisor = divisor_override.has_value() &&
                           divisor_override.value() != 0;
  const double divisor_scale =
      use_divisor
          ? static_cast<double>(kH * kW) / static_cast<double>(*divisor_override)
          : 1.0;

  Tensor grad_input = Tensor(x_shape, x.dtype(), x.device());
  if (grad_input.numel() == 0) {
    return batched ? grad_input : grad_input.squeeze(0);
  }
  if (dy.numel() == 0) {
    grad_input.fill_(Scalar(0));
    return batched ? grad_input : grad_input.squeeze(0);
  }

  Tensor x_c = materializeForGraph(x);
  Tensor dy_c = materializeForGraph(dy.dtype() == x_c.dtype() ? dy : dy.to(x_c.dtype()));
  const std::vector<int64_t> dy_shape =
      static_cast<std::vector<int64_t>>(dy_c.shape());
  const bool explicit_pad = count_include_pad && ceil_mode && (padH > 0 || padW > 0);
  const std::string key = graphKey(
      "avg_pool2d_backward",
      {shapeKey(dy_shape), shapeKey(x_shape), dtypeKey(x_c.dtype()),
       std::to_string(kH), std::to_string(kW), std::to_string(dH),
       std::to_string(dW), std::to_string(padH), std::to_string(padW),
       std::string(ceil_mode ? "ceil" : "floor"),
       std::string(count_include_pad ? "pad" : "nopad"),
       std::string(use_divisor ? "div" : "nodiv"),
       scalarKey(Scalar(divisor_scale))});
  @autoreleasepool {
    @try {
      MPSShape* dyShape = getMPSShape(dy_shape);
      MPSShape* inShape = getMPSShape(x_shape);
      const MPSDataType dt = getMPSDataType(x_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* dyt = [graph placeholderWithShape:dyShape
                                                 dataType:dt
                                                     name:@"dy"];
        MPSGraphTensor* xt = [graph placeholderWithShape:inShape
                                                dataType:dt
                                                    name:@"x"];
        MPSGraphTensor* src = xt;
        MPSShape* padShape = nil;
        int64_t desc_padH = padH;
        int64_t desc_padW = padW;
        if (explicit_pad) {
          padShape = @[ @0, @0, @(padH), @(padW) ];
          src = [graph padTensor:xt
                 withPaddingMode:MPSGraphPaddingModeZero
                     leftPadding:padShape
                    rightPadding:padShape
                   constantValue:0.0
                            name:nil];
          src = [graph identityWithTensor:src name:nil];
          desc_padH = 0;
          desc_padW = 0;
        }
        MPSGraphPooling2DOpDescriptor* desc = poolingDescriptor(
            kH, kW, dH, dW, desc_padH, desc_padW, 1, 1, ceil_mode,
            use_divisor ? true : (explicit_pad ? false : count_include_pad));
        MPSGraphTensor* scaled_dy = dyt;
        if (use_divisor) {
          MPSGraphTensor* scaleTensor =
              [graph constantWithScalar:divisor_scale dataType:dt];
          scaled_dy = [graph multiplicationWithPrimaryTensor:dyt
                                             secondaryTensor:scaleTensor
                                                        name:nil];
        }
        MPSGraphTensor* grad_in =
            [graph avgPooling2DGradientWithGradientTensor:scaled_dy
                                             sourceTensor:src
                                               descriptor:desc
                                                     name:nil];
        if (explicit_pad) {
          grad_in = [graph padGradientWithIncomingGradientTensor:grad_in
                                                    sourceTensor:xt
                                                     paddingMode:MPSGraphPaddingModeZero
                                                     leftPadding:padShape
                                                    rightPadding:padShape
                                                            name:nil];
        }
        entry = new CachedGraph{graph, [dyt retain], [xt retain], nil,
                                [grad_in retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* dyData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(dy_c)
                                                  shape:dyShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* dxData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(grad_input)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->input0 : dyData, entry->input1 : inData};
      NSDictionary* results = @{entry->result : dxData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS avg_pool2d_backward failed: ",
                                         reason));
    }
  }
  return batched ? grad_input : grad_input.squeeze(0);
}

// ---------------------------------------------------------------------------
// max_pool2d, max_pool2d_with_indices, and backward kernels
// ---------------------------------------------------------------------------

Tensor max_pool2d_kernel(const Tensor& input,
                         const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& padding,
                         const std::vector<int64_t>& dilation,
                         bool ceil_mode) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "max_pool2d(): input must be on the MPS device");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(RuntimeError, "max_pool2d(): Expected 3D or 4D input");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);

  int64_t kH = 0, kW = 0, dH = 0, dW = 0, padH = 0, padW = 0;
  int64_t dilH = 1, dilW = 1;
  normalize_pool_params(kernel_size, stride, padding, kH, kW, dH, dW, padH,
                        padW);
  normalize_dilation(dilation, dilH, dilW);
  const int64_t outH = pool_output_size(H, kH, dH, padH, dilH, ceil_mode);
  const int64_t outW = pool_output_size(W, kW, dW, padW, dilW, ceil_mode);

  std::vector<int64_t> out_shape = {N, C, outH, outW};
  Tensor output = Tensor(out_shape, x.dtype(), x.device());
  if (output.numel() == 0) {
    return batched ? output : output.squeeze(0);
  }

  Tensor x_c = materializeForGraph(x);
  const std::vector<int64_t> x_shape =
      static_cast<std::vector<int64_t>>(x_c.shape());
  const std::string key = graphKey(
      "max_pool2d_values",
      {shapeKey(x_shape), dtypeKey(x_c.dtype()),
       std::to_string(kH), std::to_string(kW), std::to_string(dH),
       std::to_string(dW), std::to_string(dilH), std::to_string(dilW),
       std::to_string(padH), std::to_string(padW),
       std::string(ceil_mode ? "ceil" : "floor")});
  @autoreleasepool {
    @try {
      MPSShape* inShape = getMPSShape(x_shape);
      MPSShape* outShape = getMPSShape(out_shape);
      const MPSDataType dt = getMPSDataType(x_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt = [graph placeholderWithShape:inShape
                                                dataType:dt
                                                    name:@"x"];
        MPSGraphPooling2DOpDescriptor* desc = poolingDescriptor(
            kH, kW, dH, dW, padH, padW, dilH, dilW, ceil_mode, false);
        MPSGraphTensor* pooled =
            [graph maxPooling2DWithSourceTensor:xt descriptor:desc name:nil];
        entry = new CachedGraph{graph, [xt retain], nil, nil, [pooled retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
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
          tensorplay::detail::format_msg("MPS max_pool2d failed: ", reason));
    }
  }
  return batched ? output : output.squeeze(0);
}

std::tuple<Tensor, Tensor> max_pool2d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError,
             "max_pool2d_with_indices(): input must be on the MPS device");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(RuntimeError, "max_pool2d_with_indices(): Expected 3D or 4D input");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);

  int64_t kH = 0, kW = 0, dH = 0, dW = 0, padH = 0, padW = 0;
  int64_t dilH = 1, dilW = 1;
  normalize_pool_params(kernel_size, stride, padding, kH, kW, dH, dW, padH,
                        padW);
  normalize_dilation(dilation, dilH, dilW);
  const int64_t outH = pool_output_size(H, kH, dH, padH, dilH, ceil_mode);
  const int64_t outW = pool_output_size(W, kW, dW, padW, dilW, ceil_mode);

  std::vector<int64_t> out_shape = {N, C, outH, outW};
  Tensor values = Tensor(out_shape, x.dtype(), x.device());
  Tensor indices = Tensor(out_shape, DType::Int64, x.device());
  if (values.numel() == 0) {
    return batched ? std::make_tuple(values, indices)
                   : std::make_tuple(values.squeeze(0), indices.squeeze(0));
  }

  Tensor x_c = materializeForGraph(x);
  const std::vector<int64_t> x_shape =
      static_cast<std::vector<int64_t>>(x_c.shape());
  const std::string key = graphKey(
      "max_pool2d",
      {shapeKey(x_shape), dtypeKey(x_c.dtype()),
       std::to_string(kH), std::to_string(kW), std::to_string(dH),
       std::to_string(dW), std::to_string(dilH), std::to_string(dilW),
       std::to_string(padH), std::to_string(padW),
       std::string(ceil_mode ? "ceil" : "floor")});
  @autoreleasepool {
    @try {
      MPSShape* inShape = getMPSShape(x_shape);
      MPSShape* outShape = getMPSShape(out_shape);
      const MPSDataType dt = getMPSDataType(x_c.dtype());
      const MPSDataType idx_dt = getMPSDataType(DType::Int64);

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt = [graph placeholderWithShape:inShape
                                                dataType:dt
                                                    name:@"x"];
        MPSGraphPooling2DOpDescriptor* desc = poolingDescriptor(
            kH, kW, dH, dW, padH, padW, dilH, dilW, ceil_mode, false);
        desc.returnIndicesMode = MPSGraphPoolingReturnIndicesGlobalFlatten2D;
        desc.returnIndicesDataType = MPSDataTypeInt32;
        NSArray<MPSGraphTensor*>* poolOutputs =
            [graph maxPooling2DReturnIndicesWithSourceTensor:xt
                                                  descriptor:desc
                                                        name:nil];
        MPSGraphTensor* idx32 = poolOutputs[1];
        MPSGraphTensor* idx64 = ([idx32 dataType] == idx_dt)
            ? idx32
            : [graph castTensor:idx32 toType:idx_dt name:@"cast_idx"];
        entry = new CachedGraph{graph, [xt retain], nil, nil,
                                [poolOutputs[0] retain], [idx64 retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* valData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(values)
                                                  shape:outShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* idxData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(indices)
                                                  shape:outShape
                                               dataType:idx_dt] autorelease];
      NSDictionary* feeds = @{entry->input0 : inData};
      NSDictionary* results = @{entry->result : valData,
                                entry->result2 : idxData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS max_pool2d_with_indices failed: ",
                                         reason));
    }
  }
  return batched ? std::make_tuple(values, indices)
                 : std::make_tuple(values.squeeze(0), indices.squeeze(0));
}

Tensor max_pool2d_backward_kernel(const Tensor& grad_output,
                                  const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation,
                                  bool ceil_mode) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "max_pool2d_backward(): input and grad_output must be on MPS");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(RuntimeError, "max_pool2d_backward(): Expected 3D or 4D input");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  Tensor dy = batched ? grad_output : grad_output.unsqueeze(0);
  const std::vector<int64_t> x_shape =
      static_cast<std::vector<int64_t>>(x.shape());

  int64_t kH = 0, kW = 0, dH = 0, dW = 0, padH = 0, padW = 0;
  int64_t dilH = 1, dilW = 1;
  normalize_pool_params(kernel_size, stride, padding, kH, kW, dH, dW, padH,
                        padW);
  normalize_dilation(dilation, dilH, dilW);

  Tensor grad_input = Tensor(x_shape, x.dtype(), x.device());
  if (grad_input.numel() == 0) {
    return batched ? grad_input : grad_input.squeeze(0);
  }
  if (dy.numel() == 0) {
    grad_input.fill_(Scalar(0));
    return batched ? grad_input : grad_input.squeeze(0);
  }

  Tensor x_c = materializeForGraph(x);
  Tensor dy_c = materializeForGraph(dy.dtype() == x_c.dtype() ? dy : dy.to(x_c.dtype()));
  const std::vector<int64_t> dy_shape =
      static_cast<std::vector<int64_t>>(dy_c.shape());
  const std::string key = graphKey(
      "max_pool2d_backward",
      {shapeKey(dy_shape), shapeKey(x_shape), dtypeKey(x_c.dtype()),
       std::to_string(kH), std::to_string(kW), std::to_string(dH),
       std::to_string(dW), std::to_string(dilH), std::to_string(dilW),
       std::to_string(padH), std::to_string(padW),
       std::string(ceil_mode ? "ceil" : "floor")});
  @autoreleasepool {
    @try {
      MPSShape* dyShape = getMPSShape(dy_shape);
      MPSShape* inShape = getMPSShape(x_shape);
      const MPSDataType dt = getMPSDataType(x_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* dyt = [graph placeholderWithShape:dyShape
                                                 dataType:dt
                                                     name:@"dy"];
        MPSGraphTensor* xt = [graph placeholderWithShape:inShape
                                                dataType:dt
                                                    name:@"x"];
        MPSGraphPooling2DOpDescriptor* desc = poolingDescriptor(
            kH, kW, dH, dW, padH, padW, dilH, dilW, ceil_mode, false);
        MPSGraphTensor* grad_in =
            [graph maxPooling2DGradientWithGradientTensor:dyt
                                             sourceTensor:xt
                                               descriptor:desc
                                                     name:nil];
        entry = new CachedGraph{graph, [dyt retain], [xt retain], nil,
                                [grad_in retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* dyData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(dy_c)
                                                  shape:dyShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* dxData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(grad_input)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->input0 : dyData, entry->input1 : inData};
      NSDictionary* results = @{entry->result : dxData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS max_pool2d_backward failed: ",
                                         reason));
    }
  }
  return batched ? grad_input : grad_input.squeeze(0);
}

Tensor max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode,
    const std::optional<Tensor>& indices_opt) {
  if (indices_opt.has_value() && indices_opt->defined()) {
    const Tensor& idx = *indices_opt;
    if (idx.dim() != grad_output.dim() ||
        static_cast<std::vector<int64_t>>(idx.shape()) !=
            static_cast<std::vector<int64_t>>(grad_output.shape())) {
      TP_THROW(RuntimeError,
               "max_pool2d_with_indices_backward(): grad_output and indices "
               "must have the same shape");
    }
  }
  return max_pool2d_backward_kernel(grad_output, input, kernel_size, stride,
                                    padding, dilation, ceil_mode);
}

// ---------------------------------------------------------------------------
// adaptive_avg_pool2d & adaptive_avg_pool2d_backward
//
// Global average pooling (output_size == (1, 1)) bypasses MPSGraph completely
// and runs on native Metal kernels:
//   - Forward: single-pass SIMD-group rowSumShader over the flattened (H*W)
//     spatial axis with divisor = H*W.
//   - Backward: scalar multiply by 1/(H*W) followed by broadcast expand copy.
// Other divisible output sizes delegate to cached avg_pool2d(_backward).
// ---------------------------------------------------------------------------

Tensor adaptive_avg_pool2d_kernel(const Tensor& input,
                                  const std::vector<int64_t>& output_size) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError,
             "adaptive_avg_pool2d(): input must be on the MPS device");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(RuntimeError, "adaptive_avg_pool2d(): Expected 3D or 4D input");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0);
  const int64_t C = x.size(1);
  const int64_t isizeH = x.size(2);
  const int64_t isizeW = x.size(3);
  const int64_t osizeH = output_size[0];
  const int64_t osizeW = output_size[1];

  if (osizeH == isizeH && osizeW == isizeW) {
    return input.clone();
  }

  std::vector<int64_t> out_shape = {N, C, osizeH, osizeW};
  if (N == 0 || C == 0 || osizeH == 0 || osizeW == 0) {
    Tensor empty_out = Tensor(out_shape, x.dtype(), x.device());
    return batched ? empty_out : empty_out.squeeze(0);
  }

  // Native Metal fast path for global average pooling (1, 1).
  if (osizeH == 1 && osizeW == 1 && isizeH > 0 && isizeW > 0) {
    Tensor x_c = materializeForGraph(x);
    Tensor x_flat = x_c.reshape({N, C, isizeH * isizeW});
    if (auto pooled =
            rowSumShader(x_flat, out_shape,
                         static_cast<float>(isizeH * isizeW))) {
      return batched ? *pooled : pooled->squeeze(0);
    }
  }

  // Native Metal adaptive average pooling handles ALL spatial size ratios
  // (both divisible and non-divisible) via VisionOps.metal.
  if (x.dtype() != DType::Float32 && x.dtype() != DType::Float16 &&
      x.dtype() != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "adaptive_avg_pool2d on MPS supports float32/float16/bfloat16");
  }
  Tensor x_c = materializeForGraph(x);
  Tensor output = Tensor::empty(out_shape, x_c.dtype(), x_c.device());
  struct AdaptivePoolNDParamsHost {
    uint32_t NC;
    uint32_t D_in;
    uint32_t H_in;
    uint32_t W_in;
    uint32_t D_out;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t pad0;
    uint64_t total_out;
    uint64_t total_in;
  };
  AdaptivePoolNDParamsHost params{
      static_cast<uint32_t>(N * C),
      1u,
      static_cast<uint32_t>(isizeH),
      static_cast<uint32_t>(isizeW),
      1u,
      static_cast<uint32_t>(osizeH),
      static_cast<uint32_t>(osizeW),
      0u,
      static_cast<uint64_t>(N * C * osizeH * osizeW),
      static_cast<uint64_t>(N * C * isizeH * isizeW)};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "adaptive_avg_pool_nd_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, output, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? output : output.squeeze(0);
}

Tensor adaptive_avg_pool2d_backward_kernel(const Tensor& grad_output,
                                           const Tensor& input) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "adaptive_avg_pool2d_backward(): input and grad_output must be on MPS");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(RuntimeError,
             "adaptive_avg_pool2d_backward(): Expected 3D or 4D input");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  Tensor go = batched ? grad_output : grad_output.unsqueeze(0);
  const int64_t N = x.size(0);
  const int64_t C = x.size(1);
  const int64_t isizeH = x.size(2);
  const int64_t isizeW = x.size(3);
  const int64_t osizeH = go.size(2);
  const int64_t osizeW = go.size(3);

  std::vector<int64_t> in_shape = {N, C, isizeH, isizeW};
  if (N == 0 || C == 0 || isizeH == 0 || isizeW == 0) {
    Tensor empty_in = Tensor(in_shape, x.dtype(), x.device());
    return batched ? empty_in : empty_in.squeeze(0);
  }
  if (go.dtype() != x.dtype()) {
    go = go.to(x.dtype());
  }
  if (osizeH == isizeH && osizeW == isizeW) {
    Tensor cloned = go.clone();
    return batched ? cloned : cloned.squeeze(0);
  }

  // Native Metal fast path for global average pooling (1, 1) backward:
  // each spatial position receives grad_output / (H * W) without MPSGraph.
  if (osizeH == 1 && osizeW == 1) {
    const double inv_area = 1.0 / static_cast<double>(isizeH * isizeW);
    Tensor scaled = go.mul(Scalar(inv_area));
    Tensor grad_in = scaled.expand(in_shape).contiguous();
    return batched ? grad_in : grad_in.squeeze(0);
  }

  if (x.dtype() != DType::Float32 && x.dtype() != DType::Float16 &&
      x.dtype() != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "adaptive_avg_pool2d_backward on MPS supports "
             "float32/float16/bfloat16");
  }
  Tensor go_c = materializeForGraph(go);
  Tensor grad_in = Tensor::empty(in_shape, x.dtype(), x.device());
  struct AdaptivePoolNDParamsHost {
    uint32_t NC;
    uint32_t D_in;
    uint32_t H_in;
    uint32_t W_in;
    uint32_t D_out;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t pad0;
    uint64_t total_out;
    uint64_t total_in;
  };
  AdaptivePoolNDParamsHost params{
      static_cast<uint32_t>(N * C),
      1u,
      static_cast<uint32_t>(isizeH),
      static_cast<uint32_t>(isizeW),
      1u,
      static_cast<uint32_t>(osizeH),
      static_cast<uint32_t>(osizeW),
      0u,
      static_cast<uint64_t>(N * C * osizeH * osizeW),
      static_cast<uint64_t>(N * C * isizeH * isizeW)};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "adaptive_avg_pool_nd_bwd_" + scalarToMetalTypeString(go_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, grad_in, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_in));
    }
  });
  return batched ? grad_in : grad_in.squeeze(0);
}

// ---------------------------------------------------------------------------
// Shared VisionOps.metal host helpers for 1D/2D/3D Pooling, Unpooling,
// Adaptive Pooling, and Fractional Max Pooling
// ---------------------------------------------------------------------------

namespace {

namespace ops = tpx::ops;

struct AvgPool3DParamsHost {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t kD;
  uint32_t kH;
  uint32_t kW;
  uint32_t sD;
  uint32_t sH;
  uint32_t sW;
  uint32_t pD;
  uint32_t pH;
  uint32_t pW;
  uint32_t count_include_pad;
  int32_t divisor_override;
  uint64_t total_out;
};

struct MaxPool3DParamsHost {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t kD;
  uint32_t kH;
  uint32_t kW;
  uint32_t sD;
  uint32_t sH;
  uint32_t sW;
  uint32_t pD;
  uint32_t pH;
  uint32_t pW;
  uint32_t dD;
  uint32_t dH;
  uint32_t dW;
  uint32_t pad0;
  uint64_t total_out;
};

struct AdaptivePoolNDParamsHost {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t pad0;
  uint64_t total_out;
  uint64_t total_in;
};

struct PoolIndexScatterParamsHost {
  uint64_t total_out;
  uint64_t out_vol;
  uint64_t in_vol;
};

struct FractionalPoolParamsHost {
  uint32_t num_batch;
  uint32_t num_planes;
  uint32_t in_d;
  uint32_t in_h;
  uint32_t in_w;
  uint32_t out_d;
  uint32_t out_h;
  uint32_t out_w;
  uint32_t pool_d;
  uint32_t pool_h;
  uint32_t pool_w;
  uint32_t pad0;
  uint64_t total_out;
};

bool is_mps_pool_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

std::array<int64_t, 3> expand_pool3d_param(const std::vector<int64_t>& v,
                                           const char* op, const char* name,
                                           int64_t def, bool allow_empty) {
  if (v.empty()) {
    if (!allow_empty) {
      TP_THROW(ValueError, op, ": ", name, " must have 1 or 3 elements");
    }
    return {def, def, def};
  }
  if (v.size() == 1) {
    return {v[0], v[0], v[0]};
  }
  if (v.size() == 3) {
    return {v[0], v[1], v[2]};
  }
  TP_THROW(ValueError, op, ": ", name, " must have 1 or 3 elements");
}

void check_pool1d_dim(const Tensor& self, const char* fn) {
  if (self.dim() != 2 && self.dim() != 3) {
    TP_THROW(RuntimeError, fn, ": Expected 2D or 3D input, got ", self.dim(),
             "D");
  }
}

int64_t check_pool1d_elem(const std::vector<int64_t>& v, const char* fn,
                          const char* arg, bool allow_empty, int64_t def) {
  if (allow_empty && v.empty()) {
    return def;
  }
  if (v.size() != 1) {
    TP_THROW(RuntimeError, fn, "() argument '", arg,
             "' must have 1 element, got ", v.size());
  }
  return v[0];
}

Tensor dispatch_pool_indices_bwd(const Tensor& grad_output,
                                 const Tensor& indices,
                                 const std::vector<int64_t>& in_shape,
                                 int64_t in_vol, int64_t out_vol,
                                 DType target_dt, const char* op_name) {
  if (!is_mps_pool_float(target_dt)) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16");
  }
  Tensor grad_input = Tensor::zeros(in_shape, target_dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0 || out_vol == 0) {
    return grad_input;
  }
  Tensor go_cast = (grad_output.dtype() == target_dt)
                       ? grad_output
                       : grad_output.to(target_dt);
  Tensor go_c = materializeForGraph(go_cast);
  Tensor idx_c = materializeForGraph(
      indices.dtype() == DType::Int64 ? indices : indices.to(DType::Int64));
  Tensor gi_f32 = (target_dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(in_shape, DType::Float32, grad_output.device());

  PoolIndexScatterParamsHost params{
      static_cast<uint64_t>(go_c.numel()), static_cast<uint64_t>(out_vol),
      static_cast<uint64_t>(in_vol)};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "pool_indices_bwd_f32_" + scalarToMetalTypeString(target_dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, idx_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (target_dt == DType::Float32) ? gi_f32 : gi_f32.to(target_dt);
}

} // namespace

// ---------------------------------------------------------------------------
// 1D pooling wrappers (preserve autograd via ops:: dispatch)
// ---------------------------------------------------------------------------

Tensor avg_pool1d_kernel(const Tensor& self,
                         const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& padding, bool ceil_mode,
                         bool count_include_pad) {
  check_pool1d_dim(self, "avg_pool1d");
  const std::vector<int64_t> def_stride = stride.empty() ? kernel_size : stride;
  const int64_t k = check_pool1d_elem(kernel_size, "avg_pool1d", "kernel_size",
                                      false, 0);
  const int64_t s =
      check_pool1d_elem(def_stride, "avg_pool1d", "stride", false, 0);
  const int64_t p =
      check_pool1d_elem(padding, "avg_pool1d", "padding", true, 0);
  return ops::squeeze(ops::avg_pool2d(ops::unsqueeze(self, -2), {1, k}, {1, s},
                                      {0, p}, ceil_mode, count_include_pad,
                                      std::nullopt),
                      -2);
}

Tensor adaptive_avg_pool1d_kernel(const Tensor& self,
                                  const std::vector<int64_t>& output_size) {
  check_pool1d_dim(self, "adaptive_avg_pool1d");
  const int64_t out = check_pool1d_elem(output_size, "adaptive_avg_pool1d",
                                        "output_size", false, 0);
  return ops::squeeze(
      ops::adaptive_avg_pool2d(ops::unsqueeze(self, -2), {1, out}), -2);
}

std::tuple<Tensor, Tensor> adaptive_max_pool1d_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size) {
  check_pool1d_dim(self, "adaptive_max_pool1d");
  const int64_t out = check_pool1d_elem(output_size, "adaptive_max_pool1d",
                                        "output_size", false, 0);
  for (int64_t d = 1; d < self.dim(); ++d) {
    if (self.size(d) == 0) {
      TP_THROW(RuntimeError,
               "adaptive_max_pool1d(): Expected non-zero non-batch dimensions");
    }
  }
  std::tuple<Tensor, Tensor> pooled = ops::adaptive_max_pool2d_with_indices(
      ops::unsqueeze(self, -2), {1, out});
  return std::make_tuple(ops::squeeze(std::get<0>(pooled), -2),
                         ops::squeeze(std::get<1>(pooled), -2));
}

// ---------------------------------------------------------------------------
// avg_pool3d & avg_pool3d_backward (+ .out / .grad_input)
// ---------------------------------------------------------------------------

Tensor avg_pool3d_kernel(const Tensor& input,
                         const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& padding, bool ceil_mode,
                         bool count_include_pad,
                         std::optional<int64_t> divisor_override) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "avg_pool3d(): input must be on MPS");
  }
  if (input.dim() != 4 && input.dim() != 5) {
    TP_THROW(ValueError, "avg_pool3d(): expected 4D or 5D input");
  }
  if (!is_mps_pool_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "avg_pool3d on MPS supports float32/float16/bfloat16");
  }
  const auto k =
      expand_pool3d_param(kernel_size, "avg_pool3d", "kernel_size", 0, false);
  const auto s = stride.empty()
      ? k
      : expand_pool3d_param(stride, "avg_pool3d", "stride", 0, false);
  const auto p =
      expand_pool3d_param(padding, "avg_pool3d", "padding", 0, true);
  for (int i = 0; i < 3; ++i) {
    if (k[i] <= 0 || s[i] <= 0) {
      TP_THROW(ValueError, "avg_pool3d: kernel_size and stride must be > 0");
    }
    if (p[i] < 0 || p[i] > k[i] / 2) {
      TP_THROW(ValueError,
               "avg_pool3d: padding must be >= 0 and <= kernel_size / 2");
    }
  }
  const bool batched = input.dim() == 5;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1);
  const int64_t D = x.size(2), H = x.size(3), W = x.size(4);
  const int64_t outD = pool_output_size(D, k[0], s[0], p[0], 1, ceil_mode);
  const int64_t outH = pool_output_size(H, k[1], s[1], p[1], 1, ceil_mode);
  const int64_t outW = pool_output_size(W, k[2], s[2], p[2], 1, ceil_mode);
  if (outD <= 0 || outH <= 0 || outW <= 0) {
    TP_THROW(ValueError, "avg_pool3d: calculated output size is too small");
  }

  std::vector<int64_t> out_shape = {N, C, outD, outH, outW};
  Tensor output = Tensor::empty(out_shape, x.dtype(), x.device());
  if (output.numel() == 0) {
    return batched ? output : output.squeeze(0);
  }
  Tensor x_c = materializeForGraph(x);
  AvgPool3DParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(outD),
      static_cast<uint32_t>(outH),
      static_cast<uint32_t>(outW),
      static_cast<uint32_t>(k[0]),
      static_cast<uint32_t>(k[1]),
      static_cast<uint32_t>(k[2]),
      static_cast<uint32_t>(s[0]),
      static_cast<uint32_t>(s[1]),
      static_cast<uint32_t>(s[2]),
      static_cast<uint32_t>(p[0]),
      static_cast<uint32_t>(p[1]),
      static_cast<uint32_t>(p[2]),
      count_include_pad ? 1u : 0u,
      static_cast<int32_t>(divisor_override.value_or(0)),
      static_cast<uint64_t>(output.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "avg_pool3d_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, output, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? output : output.squeeze(0);
}

Tensor avg_pool3d_backward_kernel(const Tensor& grad_output,
                                  const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  bool ceil_mode, bool count_include_pad,
                                  std::optional<int64_t> divisor_override) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError, "avg_pool3d_backward(): inputs must be on MPS");
  }
  if (input.dim() != 4 && input.dim() != 5) {
    TP_THROW(ValueError, "avg_pool3d_backward(): expected 4D or 5D input");
  }
  if (!is_mps_pool_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "avg_pool3d_backward on MPS supports float32/float16/bfloat16");
  }
  const auto k = expand_pool3d_param(kernel_size, "avg_pool3d_backward",
                                     "kernel_size", 0, false);
  const auto s = stride.empty()
      ? k
      : expand_pool3d_param(stride, "avg_pool3d_backward", "stride", 0, false);
  const auto p = expand_pool3d_param(padding, "avg_pool3d_backward", "padding",
                                     0, true);
  (void)ceil_mode;
  const bool batched = input.dim() == 5;
  Tensor x = batched ? input : input.unsqueeze(0);
  Tensor dy = batched ? grad_output : grad_output.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1);
  const int64_t D = x.size(2), H = x.size(3), W = x.size(4);
  const int64_t outD = dy.size(2), outH = dy.size(3), outW = dy.size(4);

  const DType dt = x.dtype();
  std::vector<int64_t> in_shape = {N, C, D, H, W};
  Tensor grad_input = Tensor::zeros(in_shape, dt, x.device());
  if (grad_input.numel() == 0 || dy.numel() == 0) {
    return batched ? grad_input : grad_input.squeeze(0);
  }
  Tensor dy_c = materializeForGraph(dy.dtype() == dt ? dy : dy.to(dt));
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(in_shape, DType::Float32, x.device());

  AvgPool3DParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(outD),
      static_cast<uint32_t>(outH),
      static_cast<uint32_t>(outW),
      static_cast<uint32_t>(k[0]),
      static_cast<uint32_t>(k[1]),
      static_cast<uint32_t>(k[2]),
      static_cast<uint32_t>(s[0]),
      static_cast<uint32_t>(s[1]),
      static_cast<uint32_t>(s[2]),
      static_cast<uint32_t>(p[0]),
      static_cast<uint32_t>(p[1]),
      static_cast<uint32_t>(p[2]),
      count_include_pad ? 1u : 0u,
      static_cast<int32_t>(divisor_override.value_or(0)),
      static_cast<uint64_t>(dy_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "avg_pool3d_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, dy_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  Tensor res = (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
  return batched ? res : res.squeeze(0);
}

Tensor& avg_pool3d_out_kernel(const Tensor& self,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& stride,
                              const std::vector<int64_t>& padding,
                              bool ceil_mode, bool count_include_pad,
                              std::optional<int64_t> divisor_override,
                              Tensor& out) {
  write_out(out, avg_pool3d_kernel(self, kernel_size, stride, padding,
                                   ceil_mode, count_include_pad,
                                   divisor_override));
  return out;
}

Tensor& avg_pool3d_backward_grad_input_kernel(
    const Tensor& grad_output, const Tensor& self,
    const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, bool ceil_mode, bool count_include_pad,
    std::optional<int64_t> divisor_override, Tensor& grad_input) {
  write_out(grad_input,
            avg_pool3d_backward_kernel(grad_output, self, kernel_size, stride,
                                       padding, ceil_mode, count_include_pad,
                                       divisor_override));
  return grad_input;
}

// ---------------------------------------------------------------------------
// max_pool3d_with_indices & backward (+ .out / .grad_input)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> max_pool3d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "max_pool3d_with_indices(): input must be on MPS");
  }
  if (input.dim() != 4 && input.dim() != 5) {
    TP_THROW(ValueError, "max_pool3d_with_indices(): expected 4D or 5D input");
  }
  if (!is_mps_pool_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "max_pool3d_with_indices on MPS supports float32/float16/bfloat16");
  }
  const auto k = expand_pool3d_param(kernel_size, "max_pool3d_with_indices",
                                     "kernel_size", 0, false);
  const auto s = stride.empty()
      ? k
      : expand_pool3d_param(stride, "max_pool3d_with_indices", "stride", 0,
                            false);
  const auto p = expand_pool3d_param(padding, "max_pool3d_with_indices",
                                     "padding", 0, true);
  const auto d = expand_pool3d_param(dilation, "max_pool3d_with_indices",
                                     "dilation", 1, true);
  for (int i = 0; i < 3; ++i) {
    if (k[i] <= 0 || s[i] <= 0 || d[i] <= 0) {
      TP_THROW(ValueError,
               "max_pool3d_with_indices: kernel_size, stride, dilation must be > 0");
    }
    if (p[i] < 0 || p[i] > k[i] / 2) {
      TP_THROW(ValueError,
               "max_pool3d_with_indices: padding must be >= 0 and <= kernel/2");
    }
  }
  const bool batched = input.dim() == 5;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1);
  const int64_t D = x.size(2), H = x.size(3), W = x.size(4);
  const int64_t outD = pool_output_size(D, k[0], s[0], p[0], d[0], ceil_mode);
  const int64_t outH = pool_output_size(H, k[1], s[1], p[1], d[1], ceil_mode);
  const int64_t outW = pool_output_size(W, k[2], s[2], p[2], d[2], ceil_mode);
  if (outD <= 0 || outH <= 0 || outW <= 0) {
    TP_THROW(ValueError,
             "max_pool3d_with_indices: calculated output size is too small");
  }

  std::vector<int64_t> out_shape = {N, C, outD, outH, outW};
  Tensor values = Tensor::empty(out_shape, x.dtype(), x.device());
  Tensor indices = Tensor::empty(out_shape, DType::Int64, x.device());
  if (values.numel() == 0) {
    return batched ? std::make_tuple(values, indices)
                   : std::make_tuple(values.squeeze(0), indices.squeeze(0));
  }
  Tensor x_c = materializeForGraph(x);
  MaxPool3DParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(outD),
      static_cast<uint32_t>(outH),
      static_cast<uint32_t>(outW),
      static_cast<uint32_t>(k[0]),
      static_cast<uint32_t>(k[1]),
      static_cast<uint32_t>(k[2]),
      static_cast<uint32_t>(s[0]),
      static_cast<uint32_t>(s[1]),
      static_cast<uint32_t>(s[2]),
      static_cast<uint32_t>(p[0]),
      static_cast<uint32_t>(p[1]),
      static_cast<uint32_t>(p[2]),
      static_cast<uint32_t>(d[0]),
      static_cast<uint32_t>(d[1]),
      static_cast<uint32_t>(d[2]),
      0u,
      static_cast<uint64_t>(values.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "max_pool3d_with_indices_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, values, indices, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? std::make_tuple(values, indices)
                 : std::make_tuple(values.squeeze(0), indices.squeeze(0));
}

Tensor max_pool3d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation,
    bool ceil_mode, const std::optional<Tensor>& indices_opt) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "max_pool3d_with_indices_backward(): inputs must be on MPS");
  }
  if (input.dim() != 4 && input.dim() != 5) {
    TP_THROW(ValueError,
             "max_pool3d_with_indices_backward(): expected 4D or 5D input");
  }
  Tensor idx;
  if (indices_opt.has_value() && indices_opt->defined()) {
    idx = *indices_opt;
  } else {
    idx = std::get<1>(max_pool3d_with_indices_kernel(
        input, kernel_size, stride, padding, dilation, ceil_mode));
  }
  const int64_t in_vol =
      input.size(-3) * input.size(-2) * input.size(-1);
  const int64_t out_vol =
      grad_output.size(-3) * grad_output.size(-2) * grad_output.size(-1);
  return dispatch_pool_indices_bwd(
      grad_output, idx, static_cast<std::vector<int64_t>>(input.shape()),
      in_vol, out_vol, input.dtype(), "max_pool3d_with_indices_backward");
}

Tensor max_pool3d_backward_kernel(const Tensor& grad_output,
                                  const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation,
                                  bool ceil_mode) {
  return max_pool3d_with_indices_backward_kernel(
      grad_output, input, kernel_size, stride, padding, dilation, ceil_mode,
      std::nullopt);
}

std::tuple<Tensor, Tensor> max_pool3d_with_indices_out_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode, Tensor& out,
    Tensor& indices) {
  std::tuple<Tensor, Tensor> res = max_pool3d_with_indices_kernel(
      self, kernel_size, stride, padding, dilation, ceil_mode);
  write_out(out, std::get<0>(res));
  write_out(indices, std::get<1>(res));
  return std::make_tuple(out, indices);
}

Tensor& max_pool3d_with_indices_backward_grad_input_kernel(
    const Tensor& grad_output, const Tensor& self,
    const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation,
    bool ceil_mode, const Tensor& indices, Tensor& grad_input) {
  write_out(grad_input,
            max_pool3d_with_indices_backward_kernel(
                grad_output, self, kernel_size, stride, padding, dilation,
                ceil_mode, std::make_optional(indices)));
  return grad_input;
}

// ---------------------------------------------------------------------------
// adaptive_avg_pool3d & adaptive_avg_pool3d_backward
// ---------------------------------------------------------------------------

Tensor adaptive_avg_pool3d_kernel(const Tensor& input,
                                  const std::vector<int64_t>& output_size) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "adaptive_avg_pool3d(): input must be on MPS");
  }
  if (input.dim() != 4 && input.dim() != 5) {
    TP_THROW(ValueError, "adaptive_avg_pool3d(): expected 4D or 5D input");
  }
  if (output_size.size() != 3 || output_size[0] <= 0 || output_size[1] <= 0 ||
      output_size[2] <= 0) {
    TP_THROW(ValueError,
             "adaptive_avg_pool3d(): output_size must have 3 positive values");
  }
  if (!is_mps_pool_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "adaptive_avg_pool3d on MPS supports float32/float16/bfloat16");
  }
  const bool batched = input.dim() == 5;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1);
  const int64_t D = x.size(2), H = x.size(3), W = x.size(4);
  const int64_t oD = output_size[0], oH = output_size[1], oW = output_size[2];
  std::vector<int64_t> out_shape = {N, C, oD, oH, oW};
  if (D == oD && H == oH && W == oW) {
    return input.clone();
  }
  Tensor output = Tensor::empty(out_shape, x.dtype(), x.device());
  if (output.numel() == 0) {
    return batched ? output : output.squeeze(0);
  }
  Tensor x_c = materializeForGraph(x);
  AdaptivePoolNDParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(oD),
      static_cast<uint32_t>(oH),
      static_cast<uint32_t>(oW),
      0u,
      static_cast<uint64_t>(output.numel()),
      static_cast<uint64_t>(x_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "adaptive_avg_pool_nd_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, output, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? output : output.squeeze(0);
}

Tensor adaptive_avg_pool3d_backward_kernel(const Tensor& grad_output,
                                           const Tensor& input) {
  if (!input.device().is_mps() || !grad_output.device().is_mps()) {
    TP_THROW(RuntimeError,
             "adaptive_avg_pool3d_backward(): inputs must be on MPS");
  }
  if (input.dim() != 4 && input.dim() != 5) {
    TP_THROW(ValueError,
             "adaptive_avg_pool3d_backward(): expected 4D or 5D input");
  }
  if (!is_mps_pool_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "adaptive_avg_pool3d_backward on MPS supports "
             "float32/float16/bfloat16");
  }
  const bool batched = input.dim() == 5;
  Tensor x = batched ? input : input.unsqueeze(0);
  Tensor go = batched ? grad_output : grad_output.unsqueeze(0);
  if (go.dtype() != x.dtype()) {
    go = go.to(x.dtype());
  }
  const int64_t N = x.size(0), C = x.size(1);
  const int64_t D = x.size(2), H = x.size(3), W = x.size(4);
  const int64_t oD = go.size(2), oH = go.size(3), oW = go.size(4);
  std::vector<int64_t> in_shape = {N, C, D, H, W};
  Tensor grad_in = Tensor::empty(in_shape, x.dtype(), x.device());
  if (grad_in.numel() == 0) {
    return batched ? grad_in : grad_in.squeeze(0);
  }
  Tensor go_c = materializeForGraph(go);
  AdaptivePoolNDParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(oD),
      static_cast<uint32_t>(oH),
      static_cast<uint32_t>(oW),
      0u,
      static_cast<uint64_t>(go_c.numel()),
      static_cast<uint64_t>(grad_in.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "adaptive_avg_pool_nd_bwd_" + scalarToMetalTypeString(go_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, grad_in, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_in));
    }
  });
  return batched ? grad_in : grad_in.squeeze(0);
}

// ---------------------------------------------------------------------------
// adaptive_max_pool2d & adaptive_max_pool3d (+ indices, .out, backward)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> adaptive_max_pool2d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& output_size) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError,
             "adaptive_max_pool2d_with_indices(): input must be on MPS");
  }
  if (input.dim() != 3 && input.dim() != 4) {
    TP_THROW(ValueError,
             "adaptive_max_pool2d_with_indices(): expected 3D or 4D input");
  }
  if (output_size.size() != 1 && output_size.size() != 2) {
    TP_THROW(ValueError,
             "adaptive_max_pool2d: output_size must have 1 or 2 elements");
  }
  if (!is_mps_pool_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "adaptive_max_pool2d on MPS supports float32/float16/bfloat16");
  }
  const int64_t oH = output_size[0];
  const int64_t oW = (output_size.size() == 2) ? output_size[1] : output_size[0];
  if (oH <= 0 || oW <= 0) {
    TP_THROW(ValueError, "adaptive_max_pool2d: output_size must be positive");
  }
  const bool batched = input.dim() == 4;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  std::vector<int64_t> out_shape = {N, C, oH, oW};
  Tensor values = Tensor::empty(out_shape, x.dtype(), x.device());
  Tensor indices = Tensor::empty(out_shape, DType::Int64, x.device());
  if (values.numel() == 0) {
    return batched ? std::make_tuple(values, indices)
                   : std::make_tuple(values.squeeze(0), indices.squeeze(0));
  }
  Tensor x_c = materializeForGraph(x);
  AdaptivePoolNDParamsHost params{
      static_cast<uint32_t>(N * C),
      1u,
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      1u,
      static_cast<uint32_t>(oH),
      static_cast<uint32_t>(oW),
      0u,
      static_cast<uint64_t>(values.numel()),
      static_cast<uint64_t>(x_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "adaptive_max_pool_nd_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, values, indices, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? std::make_tuple(values, indices)
                 : std::make_tuple(values.squeeze(0), indices.squeeze(0));
}

Tensor adaptive_max_pool2d_kernel(const Tensor& input,
                                  const std::vector<int64_t>& output_size) {
  return std::get<0>(adaptive_max_pool2d_with_indices_kernel(input, output_size));
}

std::tuple<Tensor, Tensor> adaptive_max_pool2d_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size, Tensor& out,
    Tensor& indices) {
  std::tuple<Tensor, Tensor> res =
      adaptive_max_pool2d_with_indices_kernel(self, output_size);
  write_out(out, std::get<0>(res));
  write_out(indices, std::get<1>(res));
  return std::make_tuple(out, indices);
}

Tensor adaptive_max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& output_size, const Tensor& indices) {
  (void)output_size;
  const int64_t in_vol = input.size(-2) * input.size(-1);
  const int64_t out_vol = grad_output.size(-2) * grad_output.size(-1);
  return dispatch_pool_indices_bwd(
      grad_output, indices, static_cast<std::vector<int64_t>>(input.shape()),
      in_vol, out_vol, input.dtype(),
      "adaptive_max_pool2d_with_indices_backward");
}

Tensor adaptive_max_pool2d_backward_kernel(const Tensor& grad_output,
                                           const Tensor& input) {
  const std::vector<int64_t> out_sz = {grad_output.size(-2),
                                       grad_output.size(-1)};
  Tensor indices =
      std::get<1>(adaptive_max_pool2d_with_indices_kernel(input, out_sz));
  return adaptive_max_pool2d_with_indices_backward_kernel(grad_output, input,
                                                          out_sz, indices);
}

Tensor& adaptive_max_pool2d_backward_grad_input_kernel(
    const Tensor& grad_output, const Tensor& self, const Tensor& indices,
    Tensor& grad_input) {
  const std::vector<int64_t> out_sz = {grad_output.size(-2),
                                       grad_output.size(-1)};
  write_out(grad_input,
            adaptive_max_pool2d_with_indices_backward_kernel(
                grad_output, self, out_sz, indices));
  return grad_input;
}

std::tuple<Tensor, Tensor> adaptive_max_pool3d_kernel(
    const Tensor& input, const std::vector<int64_t>& output_size) {
  if (!input.device().is_mps()) {
    TP_THROW(RuntimeError, "adaptive_max_pool3d(): input must be on MPS");
  }
  if (input.dim() != 4 && input.dim() != 5) {
    TP_THROW(ValueError, "adaptive_max_pool3d(): expected 4D or 5D input");
  }
  if (output_size.size() != 1 && output_size.size() != 3) {
    TP_THROW(ValueError,
             "adaptive_max_pool3d: output_size must have 1 or 3 elements");
  }
  if (!is_mps_pool_float(input.dtype())) {
    TP_THROW(NotImplementedError,
             "adaptive_max_pool3d on MPS supports float32/float16/bfloat16");
  }
  const int64_t oD = output_size[0];
  const int64_t oH = (output_size.size() == 3) ? output_size[1] : output_size[0];
  const int64_t oW = (output_size.size() == 3) ? output_size[2] : output_size[0];
  if (oD <= 0 || oH <= 0 || oW <= 0) {
    TP_THROW(ValueError, "adaptive_max_pool3d: output_size must be positive");
  }
  const bool batched = input.dim() == 5;
  Tensor x = batched ? input : input.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1);
  const int64_t D = x.size(2), H = x.size(3), W = x.size(4);
  std::vector<int64_t> out_shape = {N, C, oD, oH, oW};
  Tensor values = Tensor::empty(out_shape, x.dtype(), x.device());
  Tensor indices = Tensor::empty(out_shape, DType::Int64, x.device());
  if (values.numel() == 0) {
    return batched ? std::make_tuple(values, indices)
                   : std::make_tuple(values.squeeze(0), indices.squeeze(0));
  }
  Tensor x_c = materializeForGraph(x);
  AdaptivePoolNDParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(oD),
      static_cast<uint32_t>(oH),
      static_cast<uint32_t>(oW),
      0u,
      static_cast<uint64_t>(values.numel()),
      static_cast<uint64_t>(x_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "adaptive_max_pool_nd_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, values, indices, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? std::make_tuple(values, indices)
                 : std::make_tuple(values.squeeze(0), indices.squeeze(0));
}

std::tuple<Tensor, Tensor> adaptive_max_pool3d_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size, Tensor& out,
    Tensor& indices) {
  std::tuple<Tensor, Tensor> res =
      adaptive_max_pool3d_kernel(self, output_size);
  write_out(out, std::get<0>(res));
  write_out(indices, std::get<1>(res));
  return std::make_tuple(out, indices);
}

Tensor adaptive_max_pool3d_backward_kernel(const Tensor& grad_output,
                                           const Tensor& input,
                                           const Tensor& indices) {
  const int64_t in_vol = input.size(-3) * input.size(-2) * input.size(-1);
  const int64_t out_vol =
      grad_output.size(-3) * grad_output.size(-2) * grad_output.size(-1);
  return dispatch_pool_indices_bwd(
      grad_output, indices, static_cast<std::vector<int64_t>>(input.shape()),
      in_vol, out_vol, input.dtype(), "adaptive_max_pool3d_backward");
}

Tensor& adaptive_max_pool3d_backward_grad_input_kernel(
    const Tensor& grad_output, const Tensor& self, const Tensor& indices,
    Tensor& grad_input) {
  write_out(grad_input,
            adaptive_max_pool3d_backward_kernel(grad_output, self, indices));
  return grad_input;
}

// ---------------------------------------------------------------------------
// max_unpool2d & max_unpool3d (+ .out & backward)
// ---------------------------------------------------------------------------

namespace {

Tensor max_unpool_nd_fwd(const Tensor& self, const Tensor& indices,
                         const std::vector<int64_t>& output_size,
                         int64_t spatial_dims, const char* op_name) {
  if (!self.device().is_mps() || !indices.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": inputs must be on MPS");
  }
  if (indices.dtype() != DType::Int64) {
    TP_THROW(RuntimeError, op_name, ": indices must be Int64");
  }
  if (static_cast<std::vector<int64_t>>(self.shape()) !=
      static_cast<std::vector<int64_t>>(indices.shape())) {
    TP_THROW(RuntimeError, op_name,
             ": self and indices must have matching shapes");
  }
  if (!is_mps_pool_float(self.dtype())) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16");
  }
  std::vector<int64_t> out_shape;
  for (int64_t d = 0; d < self.dim() - spatial_dims; ++d) {
    out_shape.push_back(self.size(d));
  }
  int64_t out_vol = 1;
  for (int64_t s : output_size) {
    if (s < 0) {
      TP_THROW(RuntimeError, op_name, ": output_size must be non-negative");
    }
    out_shape.push_back(s);
    out_vol *= s;
  }
  int64_t in_vol = 1;
  for (int64_t d = 0; d < spatial_dims; ++d) {
    in_vol *= self.size(self.dim() - spatial_dims + d);
  }
  Tensor output = Tensor::zeros(out_shape, self.dtype(), self.device());
  if (self.numel() == 0 || out_vol == 0) {
    return output;
  }
  Tensor x_c = materializeForGraph(self);
  Tensor idx_c = materializeForGraph(indices);
  PoolIndexScatterParamsHost params{
      static_cast<uint64_t>(x_c.numel()), static_cast<uint64_t>(in_vol),
      static_cast<uint64_t>(out_vol)};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "max_unpool_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, idx_c, output, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return output;
}

Tensor max_unpool_nd_bwd(const Tensor& grad_output, const Tensor& indices,
                         const std::vector<int64_t>& output_size,
                         int64_t spatial_dims, const char* op_name) {
  if (!grad_output.device().is_mps() || !indices.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": inputs must be on MPS");
  }
  if (indices.dtype() != DType::Int64) {
    TP_THROW(RuntimeError, op_name, ": indices must be Int64");
  }
  if (grad_output.dim() != indices.dim()) {
    TP_THROW(RuntimeError, op_name,
             ": grad_output and indices must have the same rank");
  }
  for (int64_t d = 0; d < spatial_dims; ++d) {
    if (grad_output.size(grad_output.dim() - spatial_dims + d) !=
        output_size[static_cast<size_t>(d)]) {
      TP_THROW(RuntimeError, op_name,
               ": grad_output spatial size does not match output_size");
    }
  }
  if (!is_mps_pool_float(grad_output.dtype())) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16");
  }
  Tensor grad_input = Tensor::zeros(
      static_cast<std::vector<int64_t>>(indices.shape()), grad_output.dtype(),
      grad_output.device());
  if (indices.numel() == 0) {
    return grad_input;
  }
  int64_t in_vol = 1;
  int64_t out_vol = 1;
  for (int64_t d = 0; d < spatial_dims; ++d) {
    in_vol *= indices.size(indices.dim() - spatial_dims + d);
    out_vol *= grad_output.size(grad_output.dim() - spatial_dims + d);
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor idx_c = materializeForGraph(indices);
  PoolIndexScatterParamsHost params{
      static_cast<uint64_t>(idx_c.numel()), static_cast<uint64_t>(in_vol),
      static_cast<uint64_t>(out_vol)};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "max_unpool_bwd_" + scalarToMetalTypeString(go_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, idx_c, grad_input, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return grad_input;
}

} // namespace

Tensor max_unpool2d_kernel(const Tensor& self, const Tensor& indices,
                           const std::vector<int64_t>& output_size) {
  if (output_size.size() != 2 || (self.dim() != 3 && self.dim() != 4)) {
    TP_THROW(RuntimeError, "max_unpool2d: invalid input rank or output_size");
  }
  return max_unpool_nd_fwd(self, indices, output_size, 2, "max_unpool2d");
}

Tensor max_unpool2d_backward_kernel(const Tensor& grad_output,
                                    const Tensor& indices,
                                    const std::vector<int64_t>& output_size) {
  if (output_size.size() != 2 ||
      (grad_output.dim() != 3 && grad_output.dim() != 4)) {
    TP_THROW(RuntimeError,
             "max_unpool2d_backward: invalid input rank or output_size");
  }
  return max_unpool_nd_bwd(grad_output, indices, output_size, 2,
                           "max_unpool2d_backward");
}

Tensor& max_unpool2d_out_kernel(const Tensor& self, const Tensor& indices,
                                const std::vector<int64_t>& output_size,
                                Tensor& out) {
  write_out(out, max_unpool2d_kernel(self, indices, output_size));
  return out;
}

Tensor max_unpool3d_kernel(const Tensor& self, const Tensor& indices,
                           const std::vector<int64_t>& output_size,
                           const std::vector<int64_t>& stride,
                           const std::vector<int64_t>& padding) {
  if (output_size.size() != 3 || stride.size() != 3 || padding.size() != 3 ||
      (self.dim() != 4 && self.dim() != 5)) {
    TP_THROW(RuntimeError,
             "max_unpool3d: invalid input rank or output_size/stride/padding");
  }
  if (stride[0] <= 0 || stride[1] <= 0 || stride[2] <= 0) {
    TP_THROW(RuntimeError, "max_unpool3d: strides must be > 0");
  }
  return max_unpool_nd_fwd(self, indices, output_size, 3, "max_unpool3d");
}

Tensor max_unpool3d_backward_kernel(const Tensor& grad_output,
                                    const Tensor& indices,
                                    const std::vector<int64_t>& output_size) {
  if (output_size.size() != 3 ||
      (grad_output.dim() != 4 && grad_output.dim() != 5)) {
    TP_THROW(RuntimeError,
             "max_unpool3d_backward: invalid input rank or output_size");
  }
  return max_unpool_nd_bwd(grad_output, indices, output_size, 3,
                           "max_unpool3d_backward");
}

Tensor& max_unpool3d_out_kernel(const Tensor& self, const Tensor& indices,
                                const std::vector<int64_t>& output_size,
                                const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                Tensor& out) {
  write_out(out,
            max_unpool3d_kernel(self, indices, output_size, stride, padding));
  return out;
}

// ---------------------------------------------------------------------------
// fractional_max_pool2d & fractional_max_pool3d (+ backward)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> fractional_max_pool2d_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& output_size, const Tensor& random_samples) {
  if (!self.device().is_mps() || !random_samples.device().is_mps()) {
    TP_THROW(RuntimeError, "fractional_max_pool2d: inputs must be on MPS");
  }
  if (kernel_size.size() != 2 || output_size.size() != 2 ||
      (self.dim() != 3 && self.dim() != 4)) {
    TP_THROW(RuntimeError, "fractional_max_pool2d: invalid dimensions");
  }
  if (!is_mps_pool_float(self.dtype())) {
    TP_THROW(NotImplementedError,
             "fractional_max_pool2d on MPS supports float32/float16/bfloat16");
  }
  const bool batched = self.dim() == 4;
  Tensor x = batched ? self : self.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t oH = output_size[0], oW = output_size[1];
  const int64_t kH = kernel_size[0], kW = kernel_size[1];
  if (kH <= 0 || kW <= 0 || oH + kH - 1 > H || oW + kW - 1 > W) {
    TP_THROW(RuntimeError,
             "fractional_max_pool2d: kernel too large relative to input");
  }
  if (random_samples.dim() != 3 || random_samples.size(0) < N ||
      random_samples.size(1) != C || random_samples.size(2) != 2) {
    TP_THROW(RuntimeError, "fractional_max_pool2d: invalid random_samples shape");
  }

  std::vector<int64_t> out_shape = {N, C, oH, oW};
  Tensor output = Tensor::empty(out_shape, x.dtype(), x.device());
  Tensor indices = Tensor::empty(out_shape, DType::Int64, x.device());
  if (output.numel() == 0) {
    return batched ? std::make_tuple(output, indices)
                   : std::make_tuple(output.squeeze(0), indices.squeeze(0));
  }
  Tensor x_c = materializeForGraph(x);
  Tensor s_c = materializeForGraph(random_samples.dtype() == x_c.dtype()
                                       ? random_samples
                                       : random_samples.to(x_c.dtype()));
  FractionalPoolParamsHost params{
      static_cast<uint32_t>(N),  static_cast<uint32_t>(C),
      1u,                        static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),  1u,
      static_cast<uint32_t>(oH), static_cast<uint32_t>(oW),
      1u,                        static_cast<uint32_t>(kH),
      static_cast<uint32_t>(kW), 0u,
      static_cast<uint64_t>(output.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "fractional_max_pool2d_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, s_c, output, indices, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? std::make_tuple(output, indices)
                 : std::make_tuple(output.squeeze(0), indices.squeeze(0));
}

Tensor fractional_max_pool2d_backward_kernel(
    const Tensor& grad_output, const Tensor& self,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& output_size, const Tensor& indices) {
  (void)kernel_size;
  (void)output_size;
  const int64_t in_vol = self.size(-2) * self.size(-1);
  const int64_t out_vol = grad_output.size(-2) * grad_output.size(-1);
  return dispatch_pool_indices_bwd(
      grad_output, indices, static_cast<std::vector<int64_t>>(self.shape()),
      in_vol, out_vol, self.dtype(), "fractional_max_pool2d_backward");
}

std::tuple<Tensor, Tensor> fractional_max_pool3d_kernel(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& output_size, const Tensor& random_samples) {
  if (!self.device().is_mps() || !random_samples.device().is_mps()) {
    TP_THROW(RuntimeError, "fractional_max_pool3d: inputs must be on MPS");
  }
  if (kernel_size.size() != 3 || output_size.size() != 3 ||
      (self.dim() != 4 && self.dim() != 5)) {
    TP_THROW(RuntimeError, "fractional_max_pool3d: invalid dimensions");
  }
  if (!is_mps_pool_float(self.dtype())) {
    TP_THROW(NotImplementedError,
             "fractional_max_pool3d on MPS supports float32/float16/bfloat16");
  }
  const bool batched = self.dim() == 5;
  Tensor x = batched ? self : self.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1);
  const int64_t D = x.size(2), H = x.size(3), W = x.size(4);
  const int64_t oD = output_size[0], oH = output_size[1], oW = output_size[2];
  const int64_t kD = kernel_size[0], kH = kernel_size[1], kW = kernel_size[2];
  if (kD <= 0 || kH <= 0 || kW <= 0 || oD + kD - 1 > D || oH + kH - 1 > H ||
      oW + kW - 1 > W) {
    TP_THROW(RuntimeError,
             "fractional_max_pool3d: kernel too large relative to input");
  }
  if (random_samples.dim() != 3 || random_samples.size(0) < N ||
      random_samples.size(1) != C || random_samples.size(2) != 3) {
    TP_THROW(RuntimeError, "fractional_max_pool3d: invalid random_samples shape");
  }

  std::vector<int64_t> out_shape = {N, C, oD, oH, oW};
  Tensor output = Tensor::empty(out_shape, x.dtype(), x.device());
  Tensor indices = Tensor::empty(out_shape, DType::Int64, x.device());
  if (output.numel() == 0) {
    return batched ? std::make_tuple(output, indices)
                   : std::make_tuple(output.squeeze(0), indices.squeeze(0));
  }
  Tensor x_c = materializeForGraph(x);
  Tensor s_c = materializeForGraph(random_samples.dtype() == x_c.dtype()
                                       ? random_samples
                                       : random_samples.to(x_c.dtype()));
  FractionalPoolParamsHost params{
      static_cast<uint32_t>(N),  static_cast<uint32_t>(C),
      static_cast<uint32_t>(D),  static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),  static_cast<uint32_t>(oD),
      static_cast<uint32_t>(oH), static_cast<uint32_t>(oW),
      static_cast<uint32_t>(kD), static_cast<uint32_t>(kH),
      static_cast<uint32_t>(kW), 0u,
      static_cast<uint64_t>(output.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "fractional_max_pool3d_fwd_" + scalarToMetalTypeString(x_c.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, s_c, output, indices, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return batched ? std::make_tuple(output, indices)
                 : std::make_tuple(output.squeeze(0), indices.squeeze(0));
}

Tensor fractional_max_pool3d_backward_kernel(
    const Tensor& grad_output, const Tensor& self,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& output_size, const Tensor& indices) {
  (void)kernel_size;
  (void)output_size;
  const int64_t in_vol = self.size(-3) * self.size(-2) * self.size(-1);
  const int64_t out_vol =
      grad_output.size(-3) * grad_output.size(-2) * grad_output.size(-1);
  return dispatch_pool_indices_bwd(
      grad_output, indices, static_cast<std::vector<int64_t>>(self.shape()),
      in_vol, out_vol, self.dtype(), "fractional_max_pool3d_backward");
}

// ---------------------------------------------------------------------------
// Upsampling (Nearest 1D/3D, Nearest-Exact 1D/2D/3D, Linear 1D, Trilinear 3D,
// Anti-Aliased Bilinear 2D & Bicubic 2D), GridSampler 3D, RoI / PSRoI / NMS /
// BoxIoU
// ---------------------------------------------------------------------------

namespace {

struct UpsampleNearestNDParamsHost {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t exact;
  float scale_d;
  float scale_h;
  float scale_w;
  uint32_t pad0;
  uint64_t total_out;
};

struct UpsampleLinear1DParamsHost {
  uint32_t NC;
  uint32_t W_in;
  uint32_t W_out;
  uint32_t align_corners;
  float rwidth;
  uint32_t pad0;
  uint64_t total_out;
};

struct UpsampleTrilinear3DParamsHost {
  uint32_t NC;
  uint32_t D_in;
  uint32_t H_in;
  uint32_t W_in;
  uint32_t D_out;
  uint32_t H_out;
  uint32_t W_out;
  uint32_t align_corners;
  float rdepth;
  float rheight;
  float rwidth;
  uint32_t pad0;
  uint64_t total_out;
};

struct AaBuildTableParamsHost {
  uint32_t in_size;
  uint32_t out_size;
  uint32_t max_taps;
  uint32_t is_cubic;
  float scale;
  float support;
  float invscale;
  uint32_t pad0;
};

struct Aa2DParamsHost {
  uint32_t NC;
  uint32_t H1;
  uint32_t W1;
  uint32_t H2;
  uint32_t W2;
  uint32_t max_taps_h;
  uint32_t max_taps_w;
  uint32_t pad0;
  uint64_t total;
};

struct GridSampler3DParamsHost {
  uint32_t N;
  uint32_t C;
  uint32_t inp_D;
  uint32_t inp_H;
  uint32_t inp_W;
  uint32_t out_D;
  uint32_t out_H;
  uint32_t out_W;
  uint32_t interp_mode;
  uint32_t pad_mode;
  uint32_t align_corners;
  uint32_t flags;
  uint64_t total_pts;
};

struct RoiParamsHost {
  uint32_t N;
  uint32_t C;
  uint32_t H;
  uint32_t W;
  uint32_t R;
  uint32_t out_C;
  uint32_t pooled_h;
  uint32_t pooled_w;
  int32_t sampling_ratio;
  uint32_t aligned;
  float spatial_scale;
  uint32_t pad0;
  uint64_t total_out;
};

struct NmsParamsHost {
  uint32_t N;
  uint32_t words_per_row;
  float iou_threshold;
  uint32_t pad0;
  uint64_t total;
};

struct BoxIouParamsHost {
  uint32_t N1;
  uint32_t N2;
  uint64_t total;
};

float compute_upsample_scale(int64_t in_sz, int64_t out_sz, bool align_corners,
                             const std::optional<double>& scale) {
  if (align_corners) {
    return (out_sz > 1)
        ? static_cast<float>(static_cast<double>(in_sz - 1) /
                             static_cast<double>(out_sz - 1))
        : 0.0f;
  }
  if (scale.has_value() && *scale > 0.0) {
    return static_cast<float>(1.0 / *scale);
  }
  return static_cast<float>(static_cast<double>(in_sz) /
                            static_cast<double>(out_sz));
}

Tensor upsample_nearest_nd_fwd_impl(const Tensor& self, int64_t spatial_dims,
                                    const std::vector<int64_t>& output_size,
                                    const std::optional<double>& sd,
                                    const std::optional<double>& sh,
                                    const std::optional<double>& sw, bool exact,
                                    const char* op_name) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": input must be on MPS");
  }
  if (self.dim() != spatial_dims + 2 ||
      static_cast<int64_t>(output_size.size()) != spatial_dims) {
    TP_THROW(ValueError, op_name, ": invalid input rank or output_size");
  }
  const DType dt = self.dtype();
  if (!is_mps_pool_float(dt) && dt != DType::UInt8) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16/uint8");
  }
  const int64_t N = self.size(0);
  const int64_t C = self.size(1);
  const int64_t D_in = (spatial_dims == 3) ? self.size(2) : 1;
  const int64_t H_in = (spatial_dims >= 2) ? self.size(self.dim() - 2) : 1;
  const int64_t W_in = self.size(self.dim() - 1);
  const int64_t D_out = (spatial_dims == 3) ? output_size[0] : 1;
  const int64_t H_out =
      (spatial_dims >= 2) ? output_size[static_cast<size_t>(spatial_dims - 2)] : 1;
  const int64_t W_out = output_size[static_cast<size_t>(spatial_dims - 1)];

  std::vector<int64_t> out_shape = {N, C};
  out_shape.insert(out_shape.end(), output_size.begin(), output_size.end());
  Tensor out = Tensor::empty(out_shape, dt, self.device());
  if (out.numel() == 0 || self.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(self);
  UpsampleNearestNDParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D_in),
      static_cast<uint32_t>(H_in),
      static_cast<uint32_t>(W_in),
      static_cast<uint32_t>(D_out),
      static_cast<uint32_t>(H_out),
      static_cast<uint32_t>(W_out),
      exact ? 1u : 0u,
      (spatial_dims == 3) ? compute_upsample_scale(D_in, D_out, false, sd) : 1.0f,
      (spatial_dims >= 2) ? compute_upsample_scale(H_in, H_out, false, sh) : 1.0f,
      compute_upsample_scale(W_in, W_out, false, sw),
      0u,
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "upsample_nearest_nd_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return out;
}

Tensor upsample_nearest_nd_bwd_impl(const Tensor& grad_output,
                                    int64_t spatial_dims,
                                    const std::vector<int64_t>& output_size,
                                    const std::vector<int64_t>& input_size,
                                    const std::optional<double>& sd,
                                    const std::optional<double>& sh,
                                    const std::optional<double>& sw, bool exact,
                                    const char* op_name) {
  if (!grad_output.device().is_mps()) {
    TP_THROW(RuntimeError, op_name, ": grad_output must be on MPS");
  }
  if (static_cast<int64_t>(input_size.size()) != spatial_dims + 2 ||
      static_cast<int64_t>(output_size.size()) != spatial_dims) {
    TP_THROW(ValueError, op_name, ": invalid input_size or output_size");
  }
  const DType dt = grad_output.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input_size[0];
  const int64_t C = input_size[1];
  const int64_t D_in = (spatial_dims == 3) ? input_size[2] : 1;
  const int64_t H_in =
      (spatial_dims >= 2) ? input_size[static_cast<size_t>(spatial_dims)] : 1;
  const int64_t W_in = input_size[static_cast<size_t>(spatial_dims + 1)];
  const int64_t D_out = (spatial_dims == 3) ? output_size[0] : 1;
  const int64_t H_out =
      (spatial_dims >= 2) ? output_size[static_cast<size_t>(spatial_dims - 2)] : 1;
  const int64_t W_out = output_size[static_cast<size_t>(spatial_dims - 1)];

  Tensor grad_input = Tensor::zeros(input_size, dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(input_size, DType::Float32, grad_output.device());
  UpsampleNearestNDParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D_in),
      static_cast<uint32_t>(H_in),
      static_cast<uint32_t>(W_in),
      static_cast<uint32_t>(D_out),
      static_cast<uint32_t>(H_out),
      static_cast<uint32_t>(W_out),
      exact ? 1u : 0u,
      (spatial_dims == 3) ? compute_upsample_scale(D_in, D_out, false, sd) : 1.0f,
      (spatial_dims >= 2) ? compute_upsample_scale(H_in, H_out, false, sh) : 1.0f,
      compute_upsample_scale(W_in, W_out, false, sw),
      0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "upsample_nearest_nd_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

struct AaTableMps {
  int64_t max_taps = 0;
  Tensor begins;
  Tensor taps;
  Tensor weights;
};

AaTableMps build_aa_table_mps(const Device& dev, int64_t in_sz, int64_t out_sz,
                              double scale, int taps_half, bool is_cubic) {
  const double support = (scale >= 1.0)
      ? static_cast<double>(taps_half) * scale
      : static_cast<double>(taps_half);
  const int64_t max_taps = static_cast<int64_t>(std::ceil(support)) * 2 + 1;
  const double invscale = (scale >= 1.0) ? (1.0 / scale) : 1.0;
  AaTableMps tbl;
  tbl.max_taps = max_taps;
  tbl.begins = Tensor::empty({out_sz}, DType::Int64, dev);
  tbl.taps = Tensor::empty({out_sz}, DType::Int64, dev);
  tbl.weights = Tensor::empty({out_sz * max_taps}, DType::Float32, dev);
  if (out_sz == 0) {
    return tbl;
  }
  AaBuildTableParamsHost params{
      static_cast<uint32_t>(in_sz),   static_cast<uint32_t>(out_sz),
      static_cast<uint32_t>(max_taps), is_cubic ? 1u : 0u,
      static_cast<float>(scale),       static_cast<float>(support),
      static_cast<float>(invscale),    0u};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso =
      lib.getPipelineStateForFunc("aa_build_tables_f32");
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, tbl.begins, tbl.taps, tbl.weights, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(out_sz));
    }
  });
  return tbl;
}

Tensor aa_2d_fwd_mps(const Tensor& self,
                     const std::vector<int64_t>& output_size,
                     bool align_corners, const std::optional<double>& scales_h,
                     const std::optional<double>& scales_w, int taps_half,
                     bool is_cubic, const char* op_name) {
  if (!self.device().is_mps() || self.dim() != 4 || output_size.size() != 2) {
    TP_THROW(ValueError, op_name, ": expected 4D MPS tensor and 2D output_size");
  }
  const DType dt = self.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16");
  }
  const int64_t N = self.size(0), C = self.size(1);
  const int64_t H1 = self.size(2), W1 = self.size(3);
  const int64_t H2 = output_size[0], W2 = output_size[1];
  Tensor out = Tensor::empty({N, C, H2, W2}, dt, self.device());
  if (self.numel() == 0 || out.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(self);
  Tensor scratch = Tensor::empty({N * C * H1 * W2}, dt, self.device());
  const double sh = align_corners
      ? (H2 > 1 ? static_cast<double>(H1 - 1) / static_cast<double>(H2 - 1) : 0.0)
      : ((scales_h.has_value() && *scales_h > 0.0)
             ? 1.0 / *scales_h
             : static_cast<double>(H1) / static_cast<double>(H2));
  const double sw = align_corners
      ? (W2 > 1 ? static_cast<double>(W1 - 1) / static_cast<double>(W2 - 1) : 0.0)
      : ((scales_w.has_value() && *scales_w > 0.0)
             ? 1.0 / *scales_w
             : static_cast<double>(W1) / static_cast<double>(W2));

  AaTableMps th = build_aa_table_mps(self.device(), H1, H2, sh, taps_half, is_cubic);
  AaTableMps tw = build_aa_table_mps(self.device(), W1, W2, sw, taps_half, is_cubic);
  Aa2DParamsHost p_h{
      static_cast<uint32_t>(N * C),       static_cast<uint32_t>(H1),
      static_cast<uint32_t>(W1),          static_cast<uint32_t>(H2),
      static_cast<uint32_t>(W2),          static_cast<uint32_t>(th.max_taps),
      static_cast<uint32_t>(tw.max_taps), 0u,
      static_cast<uint64_t>(N * C * H1 * W2)};
  Aa2DParamsHost p_v = p_h;
  p_v.total = static_cast<uint64_t>(N * C * H2 * W2);

  auto& lib = MetalShaderLibrary::getBundledLibrary();
  const std::string dt_s = scalarToMetalTypeString(dt);
  id<MTLComputePipelineState> pso_h =
      lib.getPipelineStateForFunc("aa_2d_horizontal_" + dt_s);
  id<MTLComputePipelineState> pso_v =
      lib.getPipelineStateForFunc("aa_2d_vertical_" + dt_s);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso_h];
      mtl_setArgs(encoder, in_c, tw.begins, tw.taps, tw.weights, scratch, p_h);
      mtl_dispatch1DJob(encoder, pso_h, static_cast<NSUInteger>(p_h.total));

      [encoder setComputePipelineState:pso_v];
      mtl_setArgs(encoder, scratch, th.begins, th.taps, th.weights, out, p_v);
      mtl_dispatch1DJob(encoder, pso_v, static_cast<NSUInteger>(p_v.total));
    }
  });
  return out;
}

Tensor aa_2d_bwd_mps(const Tensor& grad_output,
                     const std::vector<int64_t>& output_size,
                     const std::vector<int64_t>& input_size, bool align_corners,
                     const std::optional<double>& scales_h,
                     const std::optional<double>& scales_w, int taps_half,
                     bool is_cubic, const char* op_name) {
  if (!grad_output.device().is_mps() || input_size.size() != 4 ||
      output_size.size() != 2) {
    TP_THROW(ValueError, op_name, ": invalid input_size or output_size");
  }
  const DType dt = grad_output.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError, op_name,
             ": MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input_size[0], C = input_size[1];
  const int64_t H1 = input_size[2], W1 = input_size[3];
  const int64_t H2 = output_size[0], W2 = output_size[1];
  Tensor grad_input = Tensor::zeros(input_size, dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(input_size, DType::Float32, grad_output.device());
  const double sh = align_corners
      ? (H2 > 1 ? static_cast<double>(H1 - 1) / static_cast<double>(H2 - 1) : 0.0)
      : ((scales_h.has_value() && *scales_h > 0.0)
             ? 1.0 / *scales_h
             : static_cast<double>(H1) / static_cast<double>(H2));
  const double sw = align_corners
      ? (W2 > 1 ? static_cast<double>(W1 - 1) / static_cast<double>(W2 - 1) : 0.0)
      : ((scales_w.has_value() && *scales_w > 0.0)
             ? 1.0 / *scales_w
             : static_cast<double>(W1) / static_cast<double>(W2));

  AaTableMps th =
      build_aa_table_mps(grad_output.device(), H1, H2, sh, taps_half, is_cubic);
  AaTableMps tw =
      build_aa_table_mps(grad_output.device(), W1, W2, sw, taps_half, is_cubic);
  Aa2DParamsHost params{
      static_cast<uint32_t>(N * C),       static_cast<uint32_t>(H1),
      static_cast<uint32_t>(W1),          static_cast<uint32_t>(H2),
      static_cast<uint32_t>(W2),          static_cast<uint32_t>(th.max_taps),
      static_cast<uint32_t>(tw.max_taps), 0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "aa_2d_backward_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, th.begins, th.taps, th.weights, tw.begins,
                  tw.taps, tw.weights, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

std::vector<int64_t> resolve_aa_vec_output_size(
    const Tensor& input,
    const std::optional<std::vector<int64_t>>& output_size,
    const std::optional<std::vector<double>>& scale_factors) {
  if (output_size.has_value()) {
    if (output_size->size() != 2) {
      TP_THROW(RuntimeError, "_upsample_aa: vec output_size must have 2 entries");
    }
    return *output_size;
  }
  if (!scale_factors.has_value() || scale_factors->size() != 2) {
    TP_THROW(RuntimeError,
             "_upsample_aa: vec form requires 2-entry output_size or "
             "scale_factors");
  }
  return {static_cast<int64_t>(std::floor(
              static_cast<double>(input.size(2)) * (*scale_factors)[0])),
          static_cast<int64_t>(std::floor(
              static_cast<double>(input.size(3)) * (*scale_factors)[1]))};
}

} // namespace

// --- Upsample Nearest 1D / 3D & Nearest-Exact 1D / 2D / 3D ---

Tensor upsample_nearest1d_kernel(const Tensor& self,
                                 const std::vector<int64_t>& output_size,
                                 std::optional<double> scales) {
  return upsample_nearest_nd_fwd_impl(self, 1, output_size, std::nullopt,
                                      std::nullopt, scales, false,
                                      "upsample_nearest1d");
}
Tensor& upsample_nearest1d_out_kernel(const Tensor& self,
                                      const std::vector<int64_t>& output_size,
                                      std::optional<double> scales,
                                      Tensor& out) {
  write_out(out, upsample_nearest1d_kernel(self, output_size, scales));
  return out;
}
Tensor upsample_nearest1d_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales) {
  return upsample_nearest_nd_bwd_impl(grad_output, 1, output_size, input_size,
                                      std::nullopt, std::nullopt, scales, false,
                                      "upsample_nearest1d_backward");
}
Tensor& upsample_nearest1d_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales,
    Tensor& grad_input) {
  write_out(grad_input, upsample_nearest1d_backward_kernel(
                            grad_output, output_size, input_size, scales));
  return grad_input;
}

Tensor upsample_nearest3d_kernel(const Tensor& self,
                                 const std::vector<int64_t>& output_size,
                                 std::optional<double> scales_d,
                                 std::optional<double> scales_h,
                                 std::optional<double> scales_w) {
  return upsample_nearest_nd_fwd_impl(self, 3, output_size, scales_d, scales_h,
                                      scales_w, false, "upsample_nearest3d");
}
Tensor& upsample_nearest3d_out_kernel(const Tensor& self,
                                      const std::vector<int64_t>& output_size,
                                      std::optional<double> scales_d,
                                      std::optional<double> scales_h,
                                      std::optional<double> scales_w,
                                      Tensor& out) {
  write_out(out, upsample_nearest3d_kernel(self, output_size, scales_d,
                                           scales_h, scales_w));
  return out;
}
Tensor upsample_nearest3d_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_d,
    std::optional<double> scales_h, std::optional<double> scales_w) {
  return upsample_nearest_nd_bwd_impl(grad_output, 3, output_size, input_size,
                                      scales_d, scales_h, scales_w, false,
                                      "upsample_nearest3d_backward");
}
Tensor& upsample_nearest3d_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_d,
    std::optional<double> scales_h, std::optional<double> scales_w,
    Tensor& grad_input) {
  write_out(grad_input,
            upsample_nearest3d_backward_kernel(grad_output, output_size,
                                               input_size, scales_d, scales_h,
                                               scales_w));
  return grad_input;
}

Tensor upsample_nearest_exact1d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales) {
  return upsample_nearest_nd_fwd_impl(self, 1, output_size, std::nullopt,
                                      std::nullopt, scales, true,
                                      "_upsample_nearest_exact1d");
}
Tensor& upsample_nearest_exact1d_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size,
    std::optional<double> scales, Tensor& out) {
  write_out(out, upsample_nearest_exact1d_kernel(self, output_size, scales));
  return out;
}
Tensor upsample_nearest_exact1d_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales) {
  return upsample_nearest_nd_bwd_impl(grad_output, 1, output_size, input_size,
                                      std::nullopt, std::nullopt, scales, true,
                                      "_upsample_nearest_exact1d_backward");
}
Tensor& upsample_nearest_exact1d_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales,
    Tensor& grad_input) {
  write_out(grad_input, upsample_nearest_exact1d_backward_kernel(
                            grad_output, output_size, input_size, scales));
  return grad_input;
}

Tensor upsample_nearest_exact2d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w) {
  return upsample_nearest_nd_fwd_impl(self, 2, output_size, std::nullopt,
                                      scales_h, scales_w, true,
                                      "_upsample_nearest_exact2d");
}
Tensor& upsample_nearest_exact2d_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size,
    std::optional<double> scales_h, std::optional<double> scales_w,
    Tensor& out) {
  write_out(out, upsample_nearest_exact2d_kernel(self, output_size, scales_h,
                                                 scales_w));
  return out;
}
Tensor upsample_nearest_exact2d_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_h,
    std::optional<double> scales_w) {
  return upsample_nearest_nd_bwd_impl(grad_output, 2, output_size, input_size,
                                      std::nullopt, scales_h, scales_w, true,
                                      "_upsample_nearest_exact2d_backward");
}
Tensor& upsample_nearest_exact2d_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_h,
    std::optional<double> scales_w, Tensor& grad_input) {
  write_out(grad_input,
            upsample_nearest_exact2d_backward_kernel(
                grad_output, output_size, input_size, scales_h, scales_w));
  return grad_input;
}

Tensor upsample_nearest_exact3d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales_d,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w) {
  return upsample_nearest_nd_fwd_impl(self, 3, output_size, scales_d, scales_h,
                                      scales_w, true,
                                      "_upsample_nearest_exact3d");
}
Tensor& upsample_nearest_exact3d_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size,
    std::optional<double> scales_d, std::optional<double> scales_h,
    std::optional<double> scales_w, Tensor& out) {
  write_out(out, upsample_nearest_exact3d_kernel(self, output_size, scales_d,
                                                 scales_h, scales_w));
  return out;
}
Tensor upsample_nearest_exact3d_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_d,
    std::optional<double> scales_h, std::optional<double> scales_w) {
  return upsample_nearest_nd_bwd_impl(grad_output, 3, output_size, input_size,
                                      scales_d, scales_h, scales_w, true,
                                      "_upsample_nearest_exact3d_backward");
}
Tensor& upsample_nearest_exact3d_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, std::optional<double> scales_d,
    std::optional<double> scales_h, std::optional<double> scales_w,
    Tensor& grad_input) {
  write_out(grad_input,
            upsample_nearest_exact3d_backward_kernel(grad_output, output_size,
                                                     input_size, scales_d,
                                                     scales_h, scales_w));
  return grad_input;
}

// --- Upsample Linear 1D & Trilinear 3D ---

Tensor upsample_linear1d_kernel(const Tensor& self,
                                const std::vector<int64_t>& output_size,
                                bool align_corners,
                                std::optional<double> scales) {
  if (!self.device().is_mps() || self.dim() != 3 || output_size.size() != 1) {
    TP_THROW(ValueError, "upsample_linear1d: expected 3D MPS tensor");
  }
  const DType dt = self.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "upsample_linear1d on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = self.size(0), C = self.size(1), W1 = self.size(2);
  const int64_t W2 = output_size[0];
  Tensor out = Tensor::empty({N, C, W2}, dt, self.device());
  if (out.numel() == 0 || self.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(self);
  UpsampleLinear1DParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(W1),
      static_cast<uint32_t>(W2),
      align_corners ? 1u : 0u,
      compute_upsample_scale(W1, W2, align_corners, scales),
      0u,
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "upsample_linear1d_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return out;
}

Tensor& upsample_linear1d_out_kernel(const Tensor& self,
                                     const std::vector<int64_t>& output_size,
                                     bool align_corners,
                                     std::optional<double> scales,
                                     Tensor& out) {
  write_out(out,
            upsample_linear1d_kernel(self, output_size, align_corners, scales));
  return out;
}

Tensor upsample_linear1d_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales) {
  if (!grad_output.device().is_mps() || input_size.size() != 3 ||
      output_size.size() != 1) {
    TP_THROW(ValueError, "upsample_linear1d_backward: invalid dimensions");
  }
  const DType dt = grad_output.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "upsample_linear1d_backward on MPS supports "
             "float32/float16/bfloat16");
  }
  const int64_t N = input_size[0], C = input_size[1], W1 = input_size[2];
  const int64_t W2 = output_size[0];
  Tensor grad_input = Tensor::zeros(input_size, dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(input_size, DType::Float32, grad_output.device());
  UpsampleLinear1DParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(W1),
      static_cast<uint32_t>(W2),
      align_corners ? 1u : 0u,
      compute_upsample_scale(W1, W2, align_corners, scales),
      0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "upsample_linear1d_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

Tensor& upsample_linear1d_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales, Tensor& grad_input) {
  write_out(grad_input,
            upsample_linear1d_backward_kernel(grad_output, output_size,
                                              input_size, align_corners, scales));
  return grad_input;
}

Tensor upsample_trilinear3d_kernel(const Tensor& self,
                                   const std::vector<int64_t>& output_size,
                                   bool align_corners,
                                   std::optional<double> scales_d,
                                   std::optional<double> scales_h,
                                   std::optional<double> scales_w) {
  if (!self.device().is_mps() || self.dim() != 5 || output_size.size() != 3) {
    TP_THROW(ValueError, "upsample_trilinear3d: expected 5D MPS tensor");
  }
  const DType dt = self.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "upsample_trilinear3d on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = self.size(0), C = self.size(1);
  const int64_t D1 = self.size(2), H1 = self.size(3), W1 = self.size(4);
  const int64_t D2 = output_size[0], H2 = output_size[1], W2 = output_size[2];
  Tensor out = Tensor::empty({N, C, D2, H2, W2}, dt, self.device());
  if (out.numel() == 0 || self.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(self);
  UpsampleTrilinear3DParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D1),
      static_cast<uint32_t>(H1),
      static_cast<uint32_t>(W1),
      static_cast<uint32_t>(D2),
      static_cast<uint32_t>(H2),
      static_cast<uint32_t>(W2),
      align_corners ? 1u : 0u,
      compute_upsample_scale(D1, D2, align_corners, scales_d),
      compute_upsample_scale(H1, H2, align_corners, scales_h),
      compute_upsample_scale(W1, W2, align_corners, scales_w),
      0u,
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "upsample_trilinear3d_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return out;
}

Tensor& upsample_trilinear3d_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size,
    bool align_corners, std::optional<double> scales_d,
    std::optional<double> scales_h, std::optional<double> scales_w,
    Tensor& out) {
  write_out(out, upsample_trilinear3d_kernel(self, output_size, align_corners,
                                             scales_d, scales_h, scales_w));
  return out;
}

Tensor upsample_trilinear3d_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_d, std::optional<double> scales_h,
    std::optional<double> scales_w) {
  if (!grad_output.device().is_mps() || input_size.size() != 5 ||
      output_size.size() != 3) {
    TP_THROW(ValueError, "upsample_trilinear3d_backward: invalid dimensions");
  }
  const DType dt = grad_output.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "upsample_trilinear3d_backward on MPS supports "
             "float32/float16/bfloat16");
  }
  const int64_t N = input_size[0], C = input_size[1];
  const int64_t D1 = input_size[2], H1 = input_size[3], W1 = input_size[4];
  const int64_t D2 = output_size[0], H2 = output_size[1], W2 = output_size[2];
  Tensor grad_input = Tensor::zeros(input_size, dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(input_size, DType::Float32, grad_output.device());
  UpsampleTrilinear3DParamsHost params{
      static_cast<uint32_t>(N * C),
      static_cast<uint32_t>(D1),
      static_cast<uint32_t>(H1),
      static_cast<uint32_t>(W1),
      static_cast<uint32_t>(D2),
      static_cast<uint32_t>(H2),
      static_cast<uint32_t>(W2),
      align_corners ? 1u : 0u,
      compute_upsample_scale(D1, D2, align_corners, scales_d),
      compute_upsample_scale(H1, H2, align_corners, scales_h),
      compute_upsample_scale(W1, W2, align_corners, scales_w),
      0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "upsample_trilinear3d_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

Tensor& upsample_trilinear3d_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_d, std::optional<double> scales_h,
    std::optional<double> scales_w, Tensor& grad_input) {
  write_out(grad_input,
            upsample_trilinear3d_backward_kernel(grad_output, output_size,
                                                 input_size, align_corners,
                                                 scales_d, scales_h, scales_w));
  return grad_input;
}

// --- Anti-Aliased Bilinear 2D & Bicubic 2D ---

Tensor upsample_bilinear2d_aa_kernel(const Tensor& self,
                                     const std::vector<int64_t>& output_size,
                                     bool align_corners,
                                     std::optional<double> scales_h,
                                     std::optional<double> scales_w) {
  return aa_2d_fwd_mps(self, output_size, align_corners, scales_h, scales_w, 1,
                       false, "_upsample_bilinear2d_aa");
}
Tensor& upsample_bilinear2d_aa_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size,
    bool align_corners, std::optional<double> scales_h,
    std::optional<double> scales_w, Tensor& out) {
  write_out(out, upsample_bilinear2d_aa_kernel(self, output_size, align_corners,
                                               scales_h, scales_w));
  return out;
}
Tensor upsample_bilinear2d_aa_vec_kernel(
    const Tensor& input, const std::optional<std::vector<int64_t>>& output_size,
    bool align_corners,
    const std::optional<std::vector<double>>& scale_factors) {
  return ops::_upsample_bilinear2d_aa(
      input, resolve_aa_vec_output_size(input, output_size, scale_factors),
      align_corners, std::nullopt, std::nullopt);
}
Tensor upsample_bilinear2d_aa_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w) {
  return aa_2d_bwd_mps(grad_output, output_size, input_size, align_corners,
                       scales_h, scales_w, 1, false,
                       "_upsample_bilinear2d_aa_backward");
}
Tensor& upsample_bilinear2d_aa_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w,
    Tensor& grad_input) {
  write_out(grad_input, upsample_bilinear2d_aa_backward_kernel(
                            grad_output, output_size, input_size, align_corners,
                            scales_h, scales_w));
  return grad_input;
}

Tensor upsample_bicubic2d_aa_kernel(const Tensor& self,
                                    const std::vector<int64_t>& output_size,
                                    bool align_corners,
                                    std::optional<double> scales_h,
                                    std::optional<double> scales_w) {
  return aa_2d_fwd_mps(self, output_size, align_corners, scales_h, scales_w, 2,
                       true, "_upsample_bicubic2d_aa");
}
Tensor& upsample_bicubic2d_aa_out_kernel(
    const Tensor& self, const std::vector<int64_t>& output_size,
    bool align_corners, std::optional<double> scales_h,
    std::optional<double> scales_w, Tensor& out) {
  write_out(out, upsample_bicubic2d_aa_kernel(self, output_size, align_corners,
                                              scales_h, scales_w));
  return out;
}
Tensor upsample_bicubic2d_aa_vec_kernel(
    const Tensor& input, const std::optional<std::vector<int64_t>>& output_size,
    bool align_corners,
    const std::optional<std::vector<double>>& scale_factors) {
  return ops::_upsample_bicubic2d_aa(
      input, resolve_aa_vec_output_size(input, output_size, scale_factors),
      align_corners, std::nullopt, std::nullopt);
}
Tensor upsample_bicubic2d_aa_backward_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w) {
  return aa_2d_bwd_mps(grad_output, output_size, input_size, align_corners,
                       scales_h, scales_w, 2, true,
                       "_upsample_bicubic2d_aa_backward");
}
Tensor& upsample_bicubic2d_aa_backward_grad_input_kernel(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w,
    Tensor& grad_input) {
  write_out(grad_input, upsample_bicubic2d_aa_backward_kernel(
                            grad_output, output_size, input_size, align_corners,
                            scales_h, scales_w));
  return grad_input;
}

// --- GridSampler 3D ---

Tensor grid_sampler_3d_kernel(const Tensor& input, const Tensor& grid,
                              int64_t interpolation_mode, int64_t padding_mode,
                              bool align_corners) {
  if (!input.device().is_mps() || !grid.device().is_mps()) {
    TP_THROW(RuntimeError, "grid_sampler_3d: inputs must be on MPS");
  }
  if (input.dim() != 5 || grid.dim() != 5 || grid.size(4) != 3 ||
      input.size(0) != grid.size(0)) {
    TP_THROW(ValueError, "grid_sampler_3d: expected 5D input and (N,D,H,W,3) grid");
  }
  if (interpolation_mode != 0 && interpolation_mode != 1) {
    TP_THROW(ValueError,
             "grid_sampler_3d: interpolation_mode must be 0 (bilinear) or 1 "
             "(nearest)");
  }
  const DType dt = input.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "grid_sampler_3d on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input.size(0), C = input.size(1);
  const int64_t inp_D = input.size(2), inp_H = input.size(3), inp_W = input.size(4);
  const int64_t out_D = grid.size(1), out_H = grid.size(2), out_W = grid.size(3);
  Tensor out = Tensor::empty({N, C, out_D, out_H, out_W}, dt, input.device());
  const uint64_t total_pts = static_cast<uint64_t>(N * out_D * out_H * out_W);
  if (total_pts == 0 || C == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(input);
  Tensor g_c = materializeForGraph(grid.dtype() == dt ? grid : grid.to(dt));
  GridSampler3DParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(inp_D),
      static_cast<uint32_t>(inp_H),
      static_cast<uint32_t>(inp_W),
      static_cast<uint32_t>(out_D),
      static_cast<uint32_t>(out_H),
      static_cast<uint32_t>(out_W),
      static_cast<uint32_t>(interpolation_mode),
      static_cast<uint32_t>(padding_mode),
      align_corners ? 1u : 0u,
      0u,
      total_pts};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "grid_sampler_3d_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, g_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total_pts));
    }
  });
  return out;
}

std::tuple<Tensor, Tensor> grid_sampler_3d_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid,
    int64_t interpolation_mode, int64_t padding_mode, bool align_corners,
    const std::vector<bool>& output_mask) {
  if (!grad_output.device().is_mps() || !input.device().is_mps() ||
      !grid.device().is_mps()) {
    TP_THROW(RuntimeError, "grid_sampler_3d_backward: inputs must be on MPS");
  }
  const DType dt = input.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "grid_sampler_3d_backward on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input.size(0), C = input.size(1);
  const int64_t inp_D = input.size(2), inp_H = input.size(3), inp_W = input.size(4);
  const int64_t out_D = grid.size(1), out_H = grid.size(2), out_W = grid.size(3);
  const bool need_gi = output_mask.size() > 0 && output_mask[0];
  const bool need_gg = output_mask.size() > 1 && output_mask[1];

  std::vector<int64_t> in_shape = {N, C, inp_D, inp_H, inp_W};
  std::vector<int64_t> grid_shape = {N, out_D, out_H, out_W, 3};
  Tensor grad_input = need_gi
      ? Tensor::zeros(in_shape, dt, input.device())
      : Tensor::empty(in_shape, dt, input.device());
  Tensor grad_grid = need_gg
      ? Tensor::empty(grid_shape, dt, grid.device())
      : Tensor::zeros(grid_shape, dt, grid.device());
  const uint64_t total_pts = static_cast<uint64_t>(N * out_D * out_H * out_W);
  if (total_pts == 0 || (!need_gi && !need_gg)) {
    return std::make_tuple(grad_input, grad_grid);
  }
  Tensor go_c = materializeForGraph(
      grad_output.dtype() == dt ? grad_output : grad_output.to(dt));
  Tensor in_c = materializeForGraph(input);
  Tensor g_c = materializeForGraph(grid.dtype() == dt ? grid : grid.to(dt));
  Tensor gi_f32 = (need_gi && dt != DType::Float32)
      ? Tensor::zeros(in_shape, DType::Float32, input.device())
      : (need_gi ? grad_input : Tensor::empty({1}, DType::Float32, input.device()));

  GridSampler3DParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(inp_D),
      static_cast<uint32_t>(inp_H),
      static_cast<uint32_t>(inp_W),
      static_cast<uint32_t>(out_D),
      static_cast<uint32_t>(out_H),
      static_cast<uint32_t>(out_W),
      static_cast<uint32_t>(interpolation_mode),
      static_cast<uint32_t>(padding_mode),
      align_corners ? 1u : 0u,
      (need_gi ? 1u : 0u) | (need_gg ? 2u : 0u),
      total_pts};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "grid_sampler_3d_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, in_c, g_c, gi_f32, grad_grid, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total_pts));
    }
  });
  if (need_gi && dt != DType::Float32) {
    grad_input = gi_f32.to(dt);
  }
  return std::make_tuple(grad_input, grad_grid);
}

// --- Detection / RoI / PSRoI / NMS / BoxIoU ---

Tensor roi_align_kernel(const Tensor& input, const Tensor& rois,
                        double spatial_scale, int64_t pooled_height,
                        int64_t pooled_width, int64_t sampling_ratio,
                        bool aligned) {
  if (!input.device().is_mps() || !rois.device().is_mps() || input.dim() != 4 ||
      rois.dim() != 2 || rois.size(1) != 5) {
    TP_THROW(RuntimeError, "roi_align: expected 4D MPS input and (R, 5) rois");
  }
  const DType dt = input.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "roi_align on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input.size(0), C = input.size(1);
  const int64_t H = input.size(2), W = input.size(3);
  const int64_t R = rois.size(0);
  Tensor out = Tensor::empty({R, C, pooled_height, pooled_width}, dt, input.device());
  if (out.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(input);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  RoiParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(R),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      static_cast<int32_t>(sampling_ratio),
      aligned ? 1u : 0u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso =
      lib.getPipelineStateForFunc("roi_align_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, r_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return out;
}

Tensor roi_align_backward_kernel(const Tensor& grad_output, const Tensor& rois,
                                 double spatial_scale, int64_t pooled_height,
                                 int64_t pooled_width, int64_t sampling_ratio,
                                 bool aligned,
                                 const std::vector<int64_t>& input_size) {
  if (!grad_output.device().is_mps() || !rois.device().is_mps() ||
      input_size.size() != 4) {
    TP_THROW(RuntimeError, "roi_align_backward: invalid inputs");
  }
  const DType dt = grad_output.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "roi_align_backward on MPS supports float32/float16/bfloat16");
  }
  Tensor grad_input = Tensor::zeros(input_size, dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(input_size, DType::Float32, grad_output.device());
  RoiParamsHost params{
      static_cast<uint32_t>(input_size[0]),
      static_cast<uint32_t>(input_size[1]),
      static_cast<uint32_t>(input_size[2]),
      static_cast<uint32_t>(input_size[3]),
      static_cast<uint32_t>(rois.size(0)),
      static_cast<uint32_t>(input_size[1]),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      static_cast<int32_t>(sampling_ratio),
      aligned ? 1u : 0u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "roi_align_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, r_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

Tensor roi_pool_kernel(const Tensor& input, const Tensor& rois,
                       double spatial_scale, int64_t pooled_height,
                       int64_t pooled_width) {
  if (!input.device().is_mps() || !rois.device().is_mps() || input.dim() != 4 ||
      rois.dim() != 2 || rois.size(1) != 5) {
    TP_THROW(RuntimeError, "roi_pool: expected 4D MPS input and (R, 5) rois");
  }
  const DType dt = input.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "roi_pool on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input.size(0), C = input.size(1);
  const int64_t H = input.size(2), W = input.size(3);
  const int64_t R = rois.size(0);
  Tensor out = Tensor::empty({R, C, pooled_height, pooled_width}, dt, input.device());
  if (out.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(input);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  RoiParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(R),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      0,
      0u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso =
      lib.getPipelineStateForFunc("roi_pool_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, r_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return out;
}

Tensor roi_pool_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& rois, double spatial_scale,
                                int64_t pooled_height, int64_t pooled_width) {
  if (!grad_output.device().is_mps() || !input.device().is_mps() ||
      !rois.device().is_mps() || input.dim() != 4) {
    TP_THROW(RuntimeError, "roi_pool_backward: invalid inputs");
  }
  const DType dt = input.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "roi_pool_backward on MPS supports float32/float16/bfloat16");
  }
  std::vector<int64_t> in_shape = static_cast<std::vector<int64_t>>(input.shape());
  Tensor grad_input = Tensor::zeros(in_shape, dt, input.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(
      grad_output.dtype() == dt ? grad_output : grad_output.to(dt));
  Tensor in_c = materializeForGraph(input);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(in_shape, DType::Float32, input.device());
  RoiParamsHost params{
      static_cast<uint32_t>(input.size(0)),
      static_cast<uint32_t>(input.size(1)),
      static_cast<uint32_t>(input.size(2)),
      static_cast<uint32_t>(input.size(3)),
      static_cast<uint32_t>(rois.size(0)),
      static_cast<uint32_t>(input.size(1)),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      0,
      0u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "roi_pool_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, in_c, r_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

Tensor ps_roi_align_kernel(const Tensor& input, const Tensor& rois,
                           double spatial_scale, int64_t pooled_height,
                           int64_t pooled_width, int64_t sampling_ratio) {
  if (!input.device().is_mps() || !rois.device().is_mps() || input.dim() != 4 ||
      rois.dim() != 2 || rois.size(1) != 5 ||
      input.size(1) % (pooled_height * pooled_width) != 0) {
    TP_THROW(RuntimeError, "ps_roi_align: invalid inputs or channel count");
  }
  const DType dt = input.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "ps_roi_align on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input.size(0), C = input.size(1);
  const int64_t H = input.size(2), W = input.size(3);
  const int64_t R = rois.size(0);
  const int64_t out_C = C / (pooled_height * pooled_width);
  Tensor out =
      Tensor::empty({R, out_C, pooled_height, pooled_width}, dt, input.device());
  if (out.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(input);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  RoiParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(R),
      static_cast<uint32_t>(out_C),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      static_cast<int32_t>(sampling_ratio),
      1u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "ps_roi_align_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, r_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return out;
}

Tensor ps_roi_align_backward_kernel(const Tensor& grad_output,
                                    const Tensor& rois, double spatial_scale,
                                    int64_t pooled_height, int64_t pooled_width,
                                    int64_t sampling_ratio,
                                    const std::vector<int64_t>& input_size) {
  if (!grad_output.device().is_mps() || !rois.device().is_mps() ||
      input_size.size() != 4 ||
      input_size[1] % (pooled_height * pooled_width) != 0) {
    TP_THROW(RuntimeError, "ps_roi_align_backward: invalid inputs");
  }
  const DType dt = grad_output.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "ps_roi_align_backward on MPS supports float32/float16/bfloat16");
  }
  Tensor grad_input = Tensor::zeros(input_size, dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(input_size, DType::Float32, grad_output.device());
  const int64_t out_C = input_size[1] / (pooled_height * pooled_width);
  RoiParamsHost params{
      static_cast<uint32_t>(input_size[0]),
      static_cast<uint32_t>(input_size[1]),
      static_cast<uint32_t>(input_size[2]),
      static_cast<uint32_t>(input_size[3]),
      static_cast<uint32_t>(rois.size(0)),
      static_cast<uint32_t>(out_C),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      static_cast<int32_t>(sampling_ratio),
      1u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "ps_roi_align_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, r_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

Tensor ps_roi_pool_kernel(const Tensor& input, const Tensor& rois,
                          double spatial_scale, int64_t pooled_height,
                          int64_t pooled_width) {
  if (!input.device().is_mps() || !rois.device().is_mps() || input.dim() != 4 ||
      rois.dim() != 2 || rois.size(1) != 5 ||
      input.size(1) % (pooled_height * pooled_width) != 0) {
    TP_THROW(RuntimeError, "ps_roi_pool: invalid inputs or channel count");
  }
  const DType dt = input.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "ps_roi_pool on MPS supports float32/float16/bfloat16");
  }
  const int64_t N = input.size(0), C = input.size(1);
  const int64_t H = input.size(2), W = input.size(3);
  const int64_t R = rois.size(0);
  const int64_t out_C = C / (pooled_height * pooled_width);
  Tensor out =
      Tensor::empty({R, out_C, pooled_height, pooled_width}, dt, input.device());
  if (out.numel() == 0) {
    return out;
  }
  Tensor in_c = materializeForGraph(input);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  RoiParamsHost params{
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(C),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(W),
      static_cast<uint32_t>(R),
      static_cast<uint32_t>(out_C),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      0,
      0u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "ps_roi_pool_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, in_c, r_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return out;
}

Tensor ps_roi_pool_backward_kernel(const Tensor& grad_output,
                                   const Tensor& rois, double spatial_scale,
                                   int64_t pooled_height, int64_t pooled_width,
                                   const std::vector<int64_t>& input_size) {
  if (!grad_output.device().is_mps() || !rois.device().is_mps() ||
      input_size.size() != 4 ||
      input_size[1] % (pooled_height * pooled_width) != 0) {
    TP_THROW(RuntimeError, "ps_roi_pool_backward: invalid inputs");
  }
  const DType dt = grad_output.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "ps_roi_pool_backward on MPS supports float32/float16/bfloat16");
  }
  Tensor grad_input = Tensor::zeros(input_size, dt, grad_output.device());
  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return grad_input;
  }
  Tensor go_c = materializeForGraph(grad_output);
  Tensor r_c = materializeForGraph(rois.dtype() == dt ? rois : rois.to(dt));
  Tensor gi_f32 = (dt == DType::Float32)
      ? grad_input
      : Tensor::zeros(input_size, DType::Float32, grad_output.device());
  const int64_t out_C = input_size[1] / (pooled_height * pooled_width);
  RoiParamsHost params{
      static_cast<uint32_t>(input_size[0]),
      static_cast<uint32_t>(input_size[1]),
      static_cast<uint32_t>(input_size[2]),
      static_cast<uint32_t>(input_size[3]),
      static_cast<uint32_t>(rois.size(0)),
      static_cast<uint32_t>(out_C),
      static_cast<uint32_t>(pooled_height),
      static_cast<uint32_t>(pooled_width),
      0,
      0u,
      static_cast<float>(spatial_scale),
      0u,
      static_cast<uint64_t>(go_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "ps_roi_pool_bwd_f32_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, go_c, r_c, gi_f32, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_out));
    }
  });
  return (dt == DType::Float32) ? gi_f32 : gi_f32.to(dt);
}

Tensor nms_kernel(const Tensor& boxes, const Tensor& scores,
                  double iou_threshold) {
  if (!boxes.device().is_mps() || !scores.device().is_mps()) {
    TP_THROW(RuntimeError, "nms: boxes and scores must be on MPS");
  }
  if (boxes.dim() != 2 || boxes.size(1) != 4) {
    TP_THROW(RuntimeError, "nms: boxes must have shape (N, 4)");
  }
  if (scores.dim() != 1 || scores.size(0) != boxes.size(0)) {
    TP_THROW(RuntimeError, "nms: scores must have shape (N,)");
  }
  const int64_t n = boxes.size(0);
  if (n == 0) {
    return Tensor::empty({0}, DType::Int64, boxes.device());
  }
  const DType dt = boxes.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "nms on MPS supports float32/float16/bfloat16");
  }
  Tensor bc = materializeForGraph(boxes);
  Tensor sc = materializeForGraph(scores.dtype() == dt ? scores : scores.to(dt));
  std::tuple<Tensor, Tensor> ranked =
      ops::sort(sc, /*stable=*/true, /*dim=*/0, /*descending=*/true);
  Tensor order_c = materializeForGraph(std::get<1>(ranked));

  Tensor sorted_boxes = Tensor::empty({n, 4}, dt, boxes.device());
  const int64_t words_per_row = (n + 63) / 64;
  Tensor mask = Tensor::empty({n * words_per_row}, DType::Int64, boxes.device());

  const uint32_t n_u32 = static_cast<uint32_t>(n);
  NmsParamsHost params{
      n_u32, static_cast<uint32_t>(words_per_row),
      static_cast<float>(iou_threshold), 0u,
      static_cast<uint64_t>(n * words_per_row)};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  const std::string dt_s = scalarToMetalTypeString(dt);
  id<MTLComputePipelineState> pso_gather =
      lib.getPipelineStateForFunc("nms_gather_boxes_" + dt_s);
  id<MTLComputePipelineState> pso_mask =
      lib.getPipelineStateForFunc("nms_suppression_mask_" + dt_s);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso_gather];
      mtl_setArgs(encoder, bc, order_c, sorted_boxes, n_u32);
      mtl_dispatch1DJob(encoder, pso_gather, static_cast<NSUInteger>(n * 4));

      [encoder setComputePipelineState:pso_mask];
      mtl_setArgs(encoder, sorted_boxes, mask, params);
      mtl_dispatch1DJob(encoder, pso_mask, static_cast<NSUInteger>(params.total));
    }
  });

  // Read unified-memory bitmask and ranked indices directly without CPU copies.
  synchronizeHostAccess();
  const auto* host_mask =
      static_cast<const uint64_t*>([mtlBufferOf(mask) contents]);
  const auto* host_order =
      static_cast<const int64_t*>([mtlBufferOf(order_c) contents]);
  std::vector<uint64_t> alive(static_cast<size_t>(words_per_row), ~uint64_t(0));
  if ((n % 64) != 0) {
    alive.back() = (uint64_t(1) << (n % 64)) - 1;
  }
  std::vector<int64_t> keep;
  keep.reserve(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    if (((alive[static_cast<size_t>(i >> 6)] >> (i & 63)) & 1u) == 0u) {
      continue;
    }
    keep.push_back(host_order[i]);
    const uint64_t* row = host_mask + i * words_per_row;
    const uint64_t after = ~uint64_t(0) << ((i + 1) & 63);
    const int64_t first = (i + 1) >> 6;
    for (int64_t w = first; w < words_per_row; ++w) {
      uint64_t bits = row[w] & alive[static_cast<size_t>(w)];
      if (w == (i >> 6)) {
        bits &= after;
      }
      alive[static_cast<size_t>(w)] &= ~bits;
    }
  }
  Tensor result = Tensor::empty({static_cast<int64_t>(keep.size())},
                                DType::Int64, boxes.device());
  if (!keep.empty()) {
    std::memcpy([mtlBufferOf(result) contents], keep.data(),
                keep.size() * sizeof(int64_t));
  }
  return result;
}

Tensor box_iou_kernel(const Tensor& boxes1, const Tensor& boxes2) {
  if (!boxes1.device().is_mps() || !boxes2.device().is_mps()) {
    TP_THROW(RuntimeError, "box_iou: inputs must be on MPS");
  }
  if (boxes1.dim() != 2 || boxes1.size(1) != 4 || boxes2.dim() != 2 ||
      boxes2.size(1) != 4) {
    TP_THROW(RuntimeError, "box_iou: expected (N, 4) and (M, 4) boxes");
  }
  const DType dt = boxes1.dtype();
  if (!is_mps_pool_float(dt)) {
    TP_THROW(NotImplementedError,
             "box_iou on MPS supports float32/float16/bfloat16");
  }
  const int64_t N1 = boxes1.size(0);
  const int64_t N2 = boxes2.size(0);
  Tensor out = Tensor::empty({N1, N2}, dt, boxes1.device());
  if (out.numel() == 0) {
    return out;
  }
  Tensor b1 = materializeForGraph(boxes1);
  Tensor b2 = materializeForGraph(boxes2.dtype() == dt ? boxes2 : boxes2.to(dt));
  BoxIouParamsHost params{static_cast<uint32_t>(N1), static_cast<uint32_t>(N2),
                          static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso =
      lib.getPipelineStateForFunc("box_iou_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, b1, b2, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total));
    }
  });
  return out;
}

TENSORPLAY_LIBRARY_IMPL(MPS, PoolingKernels) {
  m.impl("avg_pool1d", avg_pool1d_kernel);
  m.impl("avg_pool2d", avg_pool2d_kernel);
  m.impl("avg_pool2d_backward", avg_pool2d_backward_kernel);
  m.impl("avg_pool3d", avg_pool3d_kernel);
  m.impl("avg_pool3d_backward", avg_pool3d_backward_kernel);
  m.impl("avg_pool3d.out", avg_pool3d_out_kernel);
  m.impl("avg_pool3d_backward.grad_input",
         avg_pool3d_backward_grad_input_kernel);
  m.impl("max_pool2d", max_pool2d_kernel);
  m.impl("max_pool2d_backward", max_pool2d_backward_kernel);
  m.impl("max_pool2d_with_indices", max_pool2d_with_indices_kernel);
  m.impl("max_pool2d_with_indices_backward",
         max_pool2d_with_indices_backward_kernel);
  m.impl("max_pool3d_with_indices", max_pool3d_with_indices_kernel);
  m.impl("max_pool3d_backward", max_pool3d_backward_kernel);
  m.impl("max_pool3d_with_indices_backward",
         max_pool3d_with_indices_backward_kernel);
  m.impl("max_pool3d_with_indices.out", max_pool3d_with_indices_out_kernel);
  m.impl("max_pool3d_with_indices_backward.grad_input",
         max_pool3d_with_indices_backward_grad_input_kernel);
  m.impl("adaptive_avg_pool1d", adaptive_avg_pool1d_kernel);
  m.impl("adaptive_avg_pool2d", adaptive_avg_pool2d_kernel);
  m.impl("_adaptive_avg_pool2d", adaptive_avg_pool2d_kernel);
  m.impl("adaptive_avg_pool2d_backward", adaptive_avg_pool2d_backward_kernel);
  m.impl("_adaptive_avg_pool2d_backward", adaptive_avg_pool2d_backward_kernel);
  m.impl("adaptive_avg_pool3d", adaptive_avg_pool3d_kernel);
  m.impl("_adaptive_avg_pool3d", adaptive_avg_pool3d_kernel);
  m.impl("adaptive_avg_pool3d_backward", adaptive_avg_pool3d_backward_kernel);
  m.impl("_adaptive_avg_pool3d_backward", adaptive_avg_pool3d_backward_kernel);
  m.impl("adaptive_max_pool1d", adaptive_max_pool1d_kernel);
  m.impl("adaptive_max_pool2d", adaptive_max_pool2d_kernel);
  m.impl("adaptive_max_pool2d.out", adaptive_max_pool2d_out_kernel);
  m.impl("adaptive_max_pool2d_with_indices",
         adaptive_max_pool2d_with_indices_kernel);
  m.impl("adaptive_max_pool2d_backward", adaptive_max_pool2d_backward_kernel);
  m.impl("adaptive_max_pool2d_with_indices_backward",
         adaptive_max_pool2d_with_indices_backward_kernel);
  m.impl("adaptive_max_pool2d_backward.grad_input",
         adaptive_max_pool2d_backward_grad_input_kernel);
  m.impl("adaptive_max_pool3d", adaptive_max_pool3d_kernel);
  m.impl("adaptive_max_pool3d.out", adaptive_max_pool3d_out_kernel);
  m.impl("adaptive_max_pool3d_backward", adaptive_max_pool3d_backward_kernel);
  m.impl("adaptive_max_pool3d_backward.grad_input",
         adaptive_max_pool3d_backward_grad_input_kernel);
  m.impl("max_unpool2d", max_unpool2d_kernel);
  m.impl("max_unpool2d_backward", max_unpool2d_backward_kernel);
  m.impl("max_unpool2d.out", max_unpool2d_out_kernel);
  m.impl("max_unpool3d", max_unpool3d_kernel);
  m.impl("max_unpool3d_backward", max_unpool3d_backward_kernel);
  m.impl("max_unpool3d.out", max_unpool3d_out_kernel);
  m.impl("fractional_max_pool2d", fractional_max_pool2d_kernel);
  m.impl("fractional_max_pool2d_backward",
         fractional_max_pool2d_backward_kernel);
  m.impl("fractional_max_pool3d", fractional_max_pool3d_kernel);
  m.impl("fractional_max_pool3d_backward",
         fractional_max_pool3d_backward_kernel);
  m.impl("upsample_nearest1d", upsample_nearest1d_kernel);
  m.impl("upsample_nearest1d.out", upsample_nearest1d_out_kernel);
  m.impl("upsample_nearest1d_backward", upsample_nearest1d_backward_kernel);
  m.impl("upsample_nearest1d_backward.grad_input",
         upsample_nearest1d_backward_grad_input_kernel);
  m.impl("upsample_nearest3d", upsample_nearest3d_kernel);
  m.impl("upsample_nearest3d.out", upsample_nearest3d_out_kernel);
  m.impl("upsample_nearest3d_backward", upsample_nearest3d_backward_kernel);
  m.impl("upsample_nearest3d_backward.grad_input",
         upsample_nearest3d_backward_grad_input_kernel);
  m.impl("_upsample_nearest_exact1d", upsample_nearest_exact1d_kernel);
  m.impl("_upsample_nearest_exact1d.out", upsample_nearest_exact1d_out_kernel);
  m.impl("_upsample_nearest_exact1d_backward",
         upsample_nearest_exact1d_backward_kernel);
  m.impl("_upsample_nearest_exact1d_backward.grad_input",
         upsample_nearest_exact1d_backward_grad_input_kernel);
  m.impl("_upsample_nearest_exact2d", upsample_nearest_exact2d_kernel);
  m.impl("_upsample_nearest_exact2d.out", upsample_nearest_exact2d_out_kernel);
  m.impl("_upsample_nearest_exact2d_backward",
         upsample_nearest_exact2d_backward_kernel);
  m.impl("_upsample_nearest_exact2d_backward.grad_input",
         upsample_nearest_exact2d_backward_grad_input_kernel);
  m.impl("_upsample_nearest_exact3d", upsample_nearest_exact3d_kernel);
  m.impl("_upsample_nearest_exact3d.out", upsample_nearest_exact3d_out_kernel);
  m.impl("_upsample_nearest_exact3d_backward",
         upsample_nearest_exact3d_backward_kernel);
  m.impl("_upsample_nearest_exact3d_backward.grad_input",
         upsample_nearest_exact3d_backward_grad_input_kernel);
  m.impl("upsample_linear1d", upsample_linear1d_kernel);
  m.impl("upsample_linear1d.out", upsample_linear1d_out_kernel);
  m.impl("upsample_linear1d_backward", upsample_linear1d_backward_kernel);
  m.impl("upsample_linear1d_backward.grad_input",
         upsample_linear1d_backward_grad_input_kernel);
  m.impl("upsample_trilinear3d", upsample_trilinear3d_kernel);
  m.impl("upsample_trilinear3d.out", upsample_trilinear3d_out_kernel);
  m.impl("upsample_trilinear3d_backward", upsample_trilinear3d_backward_kernel);
  m.impl("upsample_trilinear3d_backward.grad_input",
         upsample_trilinear3d_backward_grad_input_kernel);
  m.impl("_upsample_bilinear2d_aa", upsample_bilinear2d_aa_kernel);
  m.impl("_upsample_bilinear2d_aa.out", upsample_bilinear2d_aa_out_kernel);
  m.impl("_upsample_bilinear2d_aa.vec", upsample_bilinear2d_aa_vec_kernel);
  m.impl("_upsample_bilinear2d_aa_backward",
         upsample_bilinear2d_aa_backward_kernel);
  m.impl("_upsample_bilinear2d_aa_backward.grad_input",
         upsample_bilinear2d_aa_backward_grad_input_kernel);
  m.impl("_upsample_bicubic2d_aa", upsample_bicubic2d_aa_kernel);
  m.impl("_upsample_bicubic2d_aa.out", upsample_bicubic2d_aa_out_kernel);
  m.impl("_upsample_bicubic2d_aa.vec", upsample_bicubic2d_aa_vec_kernel);
  m.impl("_upsample_bicubic2d_aa_backward",
         upsample_bicubic2d_aa_backward_kernel);
  m.impl("_upsample_bicubic2d_aa_backward.grad_input",
         upsample_bicubic2d_aa_backward_grad_input_kernel);
  m.impl("grid_sampler_3d", grid_sampler_3d_kernel);
  m.impl("grid_sampler_3d_backward", grid_sampler_3d_backward_kernel);
  m.impl("roi_align", roi_align_kernel);
  m.impl("roi_align_backward", roi_align_backward_kernel);
  m.impl("roi_pool", roi_pool_kernel);
  m.impl("roi_pool_backward", roi_pool_backward_kernel);
  m.impl("ps_roi_align", ps_roi_align_kernel);
  m.impl("ps_roi_align_backward", ps_roi_align_backward_kernel);
  m.impl("ps_roi_pool", ps_roi_pool_kernel);
  m.impl("ps_roi_pool_backward", ps_roi_pool_backward_kernel);
  m.impl("nms", nms_kernel);
  m.impl("box_iou", box_iou_kernel);
}

} // namespace mps
} // namespace tensorplay
