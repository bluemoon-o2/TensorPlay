#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "OperationUtils.h"
#include "OutWrite.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace tensorplay {
namespace mps {

namespace {

int64_t conv_output_size(int64_t input, int64_t kernel, int64_t stride,
                         int64_t padding, int64_t dilation) {
  const int64_t d = input + 2 * padding - dilation * (kernel - 1) - 1;
  if (d < 0) return 0;
  return d / stride + 1;
}

int64_t conv_transpose_output_size(int64_t input, int64_t kernel,
                                   int64_t stride, int64_t padding,
                                   int64_t output_padding, int64_t dilation) {
  return (input - 1) * stride - 2 * padding + dilation * (kernel - 1) +
         output_padding + 1;
}

int64_t dim_param(const std::vector<int64_t>& v, size_t idx, int64_t def) {
  if (v.empty()) return def;
  return idx < v.size() ? v[idx] : v[0];
}

// Same layout as Conv2DParams in CooperativeOps.metal.
struct MpsConv2DParams {
  int32_t N;
  int32_t C_in;
  int32_t C_out;
  int32_t H;
  int32_t W;
  int32_t outH;
  int32_t outW;
  int32_t kH;
  int32_t kW;
  int32_t sH;
  int32_t sW;
  int32_t padH;
  int32_t padW;
  int32_t dH;
  int32_t dW;
  int32_t C_in_per_group;
  int32_t C_out_per_group;
  bool has_bias;
};

// Same layout as ConvWeightPermuteParams in CooperativeOps.metal.
struct MpsConvWeightPermuteParams {
  uint32_t output_channels;
  uint32_t input_channels_per_group;
  uint32_t kernel_height;
  uint32_t kernel_width;
  uint32_t output_channel_stride;
  uint32_t input_channel_stride;
  uint32_t height_stride;
  uint32_t width_stride;
};

// Same layout as DeformConv2DParams in DeformConv.metal.
struct MpsDeformConv2DParams {
  int32_t N;
  int32_t C;
  int32_t H;
  int32_t W;
  int32_t OC;
  int32_t IC;
  int32_t kH;
  int32_t kW;
  int32_t outH;
  int32_t outW;
  int32_t sH;
  int32_t sW;
  int32_t padH;
  int32_t padW;
  int32_t dH;
  int32_t dW;
  int32_t in_per_group;
  int32_t out_per_group;
  int32_t c_per_off;
  int32_t offset_groups;
  uint32_t flags;
  uint32_t nthreads;
};

constexpr uint32_t kMpsDeformFlagUseMask    = 1u << 0;
constexpr uint32_t kMpsDeformFlagHasBias    = 1u << 1;
constexpr uint32_t kMpsDeformFlagNeedInput  = 1u << 2;
constexpr uint32_t kMpsDeformFlagNeedWeight = 1u << 3;
constexpr uint32_t kMpsDeformFlagNeedOffset = 1u << 4;
constexpr uint32_t kMpsDeformFlagNeedMask   = 1u << 5;

// Compact POD key for thread-local 2D convolution graph + MPSShape caching.
// Eliminates per-call std::string key construction, MPSShape allocations, and
// global graph-cache mutex locks on hot conv2d forward/backward paths.
struct Conv2DGraphKey {
  uint8_t op = 0;       // 0=fwd, 1=bwd_data, 2=bwd_weight, 3=transpose2d
  uint8_t dtype = 0;
  uint8_t has_bias = 0;
  uint8_t layout = 0;   // 0=NCHW/OIHW, 1=NHWC/HWIO
  int32_t sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1, groups = 1;
  int64_t s0[4] = {0, 0, 0, 0};
  int64_t s1[4] = {0, 0, 0, 0};
  int64_t sout[4] = {0, 0, 0, 0};

  bool operator==(const Conv2DGraphKey& o) const {
    return std::memcmp(this, &o, sizeof(Conv2DGraphKey)) == 0;
  }
};

struct Conv2DGraphKeyHash {
  size_t operator()(const Conv2DGraphKey& k) const {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&k);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(Conv2DGraphKey); ++i) {
      h ^= bytes[i];
      h *= 1099511628211ULL;
    }
    return static_cast<size_t>(h);
  }
};

struct Conv2DGraphEntry {
  MPSGraph* graph = nil;
  MPSGraphTensor* in0 = nil;
  MPSGraphTensor* in1 = nil;
  MPSGraphTensor* in2 = nil;
  MPSGraphTensor* out0 = nil;
  MPSShape* shape0 = nil;
  MPSShape* shape1 = nil;
  MPSShape* shape2 = nil;
  MPSShape* outShape = nil;

  Conv2DGraphEntry() = default;
  ~Conv2DGraphEntry() {
    [graph release];
    [in0 release];
    [in1 release];
    [in2 release];
    [out0 release];
    [shape0 release];
    [shape1 release];
    [shape2 release];
    [outShape release];
  }
  Conv2DGraphEntry(const Conv2DGraphEntry&) = delete;
  Conv2DGraphEntry& operator=(const Conv2DGraphEntry&) = delete;
};

using Conv2DGraphCacheMap =
    std::unordered_map<Conv2DGraphKey, std::unique_ptr<Conv2DGraphEntry>,
                       Conv2DGraphKeyHash>;

Conv2DGraphCacheMap& conv2d_local_cache() {
  thread_local Conv2DGraphCacheMap cache;
  return cache;
}

Conv2DGraphKey make_conv2d_key_4d(uint8_t op, DType dt, bool has_bias,
                                  uint8_t layout, int64_t sH, int64_t sW,
                                  int64_t pH, int64_t pW, int64_t dH, int64_t dW,
                                  int64_t groups,
                                  const Tensor& t0,
                                  const Tensor& t1,
                                  int64_t o0, int64_t o1, int64_t o2, int64_t o3) {
  Conv2DGraphKey k{};
  std::memset(&k, 0, sizeof(k));
  k.op = op;
  k.dtype = static_cast<uint8_t>(dt);
  k.has_bias = has_bias ? 1 : 0;
  k.layout = layout;
  k.sH = static_cast<int32_t>(sH);
  k.sW = static_cast<int32_t>(sW);
  k.pH = static_cast<int32_t>(pH);
  k.pW = static_cast<int32_t>(pW);
  k.dH = static_cast<int32_t>(dH);
  k.dW = static_cast<int32_t>(dW);
  k.groups = static_cast<int32_t>(groups);
  for (int i = 0; i < 4; ++i) {
    k.s0[i] = t0.size(i);
    k.s1[i] = t1.size(i);
  }
  k.sout[0] = o0;
  k.sout[1] = o1;
  k.sout[2] = o2;
  k.sout[3] = o3;
  return k;
}

MTLComputePipelineState_t get_cached_conv_pso(const std::string& name) {
  thread_local std::unordered_map<std::string, MTLComputePipelineState_t> cache;
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  MTLComputePipelineState_t pso = nil;
  if (lib.hasFunction(name)) {
    try {
      pso = lib.getPipelineStateForFunc(name);
    } catch (...) {
      pso = nil;
    }
  }
  cache.emplace(name, pso);
  return pso;
}

bool is_pointwise_1x1_conv2d(int64_t kH, int64_t kW, int64_t sH, int64_t sW,
                             int64_t pH, int64_t pW, int64_t groups, DType dt) {
  return groups == 1 && kH == 1 && kW == 1 && sH == 1 && sW == 1 &&
         pH == 0 && pW == 0 &&
         (dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16);
}

// Fast zero-copy 1x1 stride-1 pad-0 conv2d for N == 1 via 2D MPP GEMM
// (mm/addmm). Treats [1, C_in, H, W] as [C_in, H*W] and [C_out, C_in, 1, 1]
// as [C_out, C_in] with fused bias epilogue and zero layout conversion.
Tensor conv2d_pointwise_1x1_gemm_n1(const Tensor& input_c,
                                    const Tensor& weight_c,
                                    const Tensor& bias_c, bool has_bias) {
  const int64_t C_in = input_c.size(1);
  const int64_t H = input_c.size(2);
  const int64_t W = input_c.size(3);
  const int64_t C_out = weight_c.size(0);
  const int64_t spatial = H * W;

  Tensor w_2d = weight_c.reshape({C_out, C_in});
  Tensor x_2d = input_c.reshape({C_in, spatial});
  Tensor out_2d = has_bias ? bias_c.reshape({C_out, 1}).addmm(w_2d, x_2d)
                           : w_2d.mm(x_2d);
  return out_2d.reshape({1, C_out, H, W});
}

// Attempts cooperative-tensor conv2d (M5+, macOS 26.2+, float/half/bfloat).
bool try_mpp_conv2d(const Tensor& input, const Tensor& weight,
                    const Tensor& bias, Tensor& output,
                    const MpsConv2DParams& params) {
  if (!has_mpp()) {
    return false;
  }
  const DType dt = input.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    return false;
  }
  const int32_t kH = params.kH;
  const int32_t kW = params.kW;
  if (params.sH != 1 || params.sW != 1 || params.dH != 1 ||
      params.dW != 1 || params.C_in_per_group != params.C_in) {
    return false;
  }
  if (kH != kW || (kH != 1 && kH != 2 && kH != 3)) {
    return false;
  }
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  // Avoid large NCHW->NHWC temp allocations and scalar layout copies on big
  // batched feature maps where cached MPSGraph runs fused NCHW convolutions.
  constexpr int64_t kMaxMppConvInputElems = 65536;
  const int64_t spatial = static_cast<int64_t>(params.H) * params.W;
  const int64_t in_plane = spatial * params.C_in;
  const int64_t out_plane =
      static_cast<int64_t>(params.outH) * params.outW * params.C_out;
  if (in_plane * params.N > kMaxMppConvInputElems ||
      spatial > kInt32Max || in_plane > kInt32Max || out_plane > kInt32Max ||
      out_plane * params.N > kInt32Max) {
    return false;
  }
  const char* cname = nullptr;
  switch (params.C_in) {
    case 1: cname = "c1"; break;
    case 3: cname = "c3"; break;
    case 16: cname = "c16"; break;
    case 32: cname = "c32"; break;
    case 64: cname = "c64"; break;
    default: return false;
  }
  const std::string dtype_str = scalarToMetalTypeString(dt);
  const std::string kernel =
      "conv2d_mpp_" + dtype_str + "_b32_w8_h8_s2_k" +
      std::to_string(kH) + std::to_string(kW) + "_s11_d11_c" + cname +
      (params.has_bias ? "_bias" : "_nobias");
  MTLComputePipelineState_t pso = get_cached_conv_pso(kernel);
  if (pso == nil) {
    return false;
  }
  MTLComputePipelineState_t nchw_pso =
      get_cached_conv_pso("nchw_to_nhwc_" + dtype_str);
  MTLComputePipelineState_t hwio_pso =
      get_cached_conv_pso("conv_weight_to_hwio_" + dtype_str);
  if (nchw_pso == nil || hwio_pso == nil) {
    return false;
  }

  Tensor nhwc = Tensor({params.N, params.H, params.W, params.C_in}, dt,
                       input.device());
  const uint32_t channels_u = static_cast<uint32_t>(params.C_in);
  const uint32_t spatial_u = static_cast<uint32_t>(spatial);

  Tensor hwio = Tensor({kH, kW, params.C_in, params.C_out}, dt,
                       weight.device());
  MpsConvWeightPermuteParams wparams{};
  wparams.output_channels = static_cast<uint32_t>(params.C_out);
  wparams.input_channels_per_group =
      static_cast<uint32_t>(params.C_in_per_group);
  wparams.kernel_height = static_cast<uint32_t>(kH);
  wparams.kernel_width = static_cast<uint32_t>(kW);
  wparams.output_channel_stride = static_cast<uint32_t>(weight.stride(0));
  wparams.input_channel_stride = static_cast<uint32_t>(weight.stride(1));
  wparams.height_stride = static_cast<uint32_t>(weight.stride(2));
  wparams.width_stride = static_cast<uint32_t>(weight.stride(3));

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:nchw_pso];
      mtl_setArgs(encoder, input, nhwc, channels_u, spatial_u);
      mtl_dispatch3DJob(encoder, nchw_pso, spatial_u, channels_u,
                        static_cast<NSUInteger>(params.N));
      [encoder setComputePipelineState:hwio_pso];
      mtl_setArgs(encoder, weight, hwio, wparams);
      mtl_dispatch3DJob(encoder, hwio_pso,
                        static_cast<NSUInteger>(params.C_out),
                        static_cast<NSUInteger>(params.C_in),
                        static_cast<NSUInteger>(kH));
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, nhwc, hwio, output, params,
                  params.has_bias ? bias : input);
      const uint32_t o_tiles =
          (static_cast<uint32_t>(params.C_out) + 31) / 32;
      const uint32_t w_tiles = (static_cast<uint32_t>(params.outW) + 7) / 8;
      const uint32_t h_tiles = (static_cast<uint32_t>(params.outH) + 7) / 8;
      [encoder dispatchThreadgroups:MTLSizeMake(o_tiles, w_tiles,
                                              h_tiles * params.N)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
  });
  return true;
}

} // namespace

// ---------------------------------------------------------------------------
// conv2d
// ---------------------------------------------------------------------------

Tensor conv2d_kernel(const Tensor& input, const Tensor& weight,
                     const Tensor& bias,
                     const std::vector<int64_t>& stride,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
  if (!input.device().is_mps() || !weight.device().is_mps()) {
    TP_THROW(RuntimeError, "conv2d(): input and weight must be on MPS");
  }
  if (input.dim() != 4 || weight.dim() != 4) {
    TP_THROW(RuntimeError, "conv2d(): expected 4D input and 4D weight");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);
  const int64_t O = weight.size(0);
  const int64_t kH = weight.size(2);
  const int64_t kW = weight.size(3);
  if (weight.size(1) * groups != C) {
    TP_THROW(RuntimeError,
             "conv2d(): weight in_channels * groups must match input channels");
  }

  const int64_t sH = dim_param(stride, 0, 1);
  const int64_t sW = dim_param(stride, 1, 1);
  const int64_t pH = dim_param(padding, 0, 0);
  const int64_t pW = dim_param(padding, 1, 0);
  const int64_t dH = dim_param(dilation, 0, 1);
  const int64_t dW = dim_param(dilation, 1, 1);

  const int64_t outH = conv_output_size(H, kH, sH, pH, dH);
  const int64_t outW = conv_output_size(W, kW, sW, pW, dW);
  const bool has_bias = bias.defined();

  std::vector<int64_t> out_shape = {N, O, outH, outW};
  Tensor output = Tensor(out_shape, input.dtype(), input.device());
  if (output.numel() == 0) {
    return output;
  }

  Tensor input_c = materializeForGraph(input);
  Tensor weight_c = materializeForGraph(
      weight.dtype() == input_c.dtype() ? weight : weight.to(input_c.dtype()));
  Tensor bias_c;
  if (has_bias) {
    if (bias.numel() != O) {
      TP_THROW(RuntimeError,
               "conv2d(): bias must have one element per output channel");
    }
    bias_c = materializeForGraph(
        bias.dtype() == input_c.dtype() ? bias : bias.to(input_c.dtype()));
  }

  // Zero-copy 1x1 stride-1 pad-0 conv2d for N == 1 via single 2D MPP GEMM.
  if (N == 1 &&
      is_pointwise_1x1_conv2d(kH, kW, sH, sW, pH, pW, groups, input_c.dtype())) {
    return conv2d_pointwise_1x1_gemm_n1(input_c, weight_c, bias_c, has_bias);
  }

  MpsConv2DParams params{};
  params.N = static_cast<int32_t>(N);
  params.C_in = static_cast<int32_t>(C);
  params.C_out = static_cast<int32_t>(O);
  params.H = static_cast<int32_t>(H);
  params.W = static_cast<int32_t>(W);
  params.outH = static_cast<int32_t>(outH);
  params.outW = static_cast<int32_t>(outW);
  params.kH = static_cast<int32_t>(kH);
  params.kW = static_cast<int32_t>(kW);
  params.sH = static_cast<int32_t>(sH);
  params.sW = static_cast<int32_t>(sW);
  params.padH = static_cast<int32_t>(pH);
  params.padW = static_cast<int32_t>(pW);
  params.dH = static_cast<int32_t>(dH);
  params.dW = static_cast<int32_t>(dW);
  params.C_in_per_group = static_cast<int32_t>(C / groups);
  params.C_out_per_group = static_cast<int32_t>(O / groups);
  params.has_bias = has_bias;
  if (try_mpp_conv2d(input_c, weight_c, bias_c, output, params)) {
    return output;
  }

  const Conv2DGraphKey ckey = make_conv2d_key_4d(
      /*op=*/0, input_c.dtype(), has_bias, /*layout=*/0,
      sH, sW, pH, pW, dH, dW, groups, input_c, weight_c, N, O, outH, outW);
  @autoreleasepool {
    @try {
      const MPSDataType dt = getMPSDataType(input_c.dtype());
      auto& cache = conv2d_local_cache();
      auto it = cache.find(ckey);
      Conv2DGraphEntry* entry = (it != cache.end()) ? it->second.get() : nullptr;
      if (!entry) {
        if (cache.size() >= 512) {
          cache.clear();
        }
        const std::vector<int64_t> input_shape = {
            input_c.size(0), input_c.size(1), input_c.size(2), input_c.size(3)};
        const std::vector<int64_t> weight_shape = {
            weight_c.size(0), weight_c.size(1), weight_c.size(2), weight_c.size(3)};
        MPSShape* inShape = getMPSShape(input_shape);
        MPSShape* wShape = getMPSShape(weight_shape);
        MPSShape* outShape = getMPSShape(out_shape);
        std::vector<int64_t> bias_shape = {1, O, 1, 1};
        MPSShape* biasShape = has_bias ? getMPSShape(bias_shape) : nil;

        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:inShape dataType:dt name:@"x"];
        MPSGraphTensor* wt =
            [graph placeholderWithShape:wShape dataType:dt name:@"w"];
        MPSGraphConvolution2DOpDescriptor* desc =
            [[MPSGraphConvolution2DOpDescriptor new] autorelease];
        desc.strideInX = sW;
        desc.strideInY = sH;
        desc.dilationRateInX = dW;
        desc.dilationRateInY = dH;
        desc.paddingStyle = MPSGraphPaddingStyleExplicit;
        desc.paddingLeft = pW;
        desc.paddingRight = pW;
        desc.paddingTop = pH;
        desc.paddingBottom = pH;
        desc.dataLayout = MPSGraphTensorNamedDataLayoutNCHW;
        desc.weightsLayout = MPSGraphTensorNamedDataLayoutOIHW;
        desc.groups = groups;

        MPSGraphTensor* conv =
            [graph convolution2DWithSourceTensor:xt
                                   weightsTensor:wt
                                      descriptor:desc
                                            name:nil];
        MPSGraphTensor* result = conv;
        MPSGraphTensor* bt = nil;
        if (has_bias) {
          bt = [graph placeholderWithShape:biasShape dataType:dt name:@"b"];
          result = [graph additionWithPrimaryTensor:conv
                                    secondaryTensor:bt
                                               name:nil];
        }
        auto owned = std::make_unique<Conv2DGraphEntry>();
        owned->graph = graph;
        owned->in0 = [xt retain];
        owned->in1 = [wt retain];
        owned->in2 = has_bias ? [bt retain] : nil;
        owned->out0 = [result retain];
        owned->shape0 = [inShape retain];
        owned->shape1 = [wShape retain];
        owned->shape2 = has_bias ? [biasShape retain] : nil;
        owned->outShape = [outShape retain];
        entry = owned.get();
        cache.emplace(ckey, std::move(owned));
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(input_c)
                                                  shape:entry->shape0
                                               dataType:dt] autorelease];
      MPSGraphTensorData* wData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(weight_c)
                                                  shape:entry->shape1
                                               dataType:dt] autorelease];
      MPSGraphTensorData* outData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(output)
                                                  shape:entry->outShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = nil;
      if (has_bias) {
        MPSGraphTensorData* bData =
            [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(bias_c)
                                                    shape:entry->shape2
                                                 dataType:dt] autorelease];
        feeds = @{entry->in0 : inData, entry->in1 : wData, entry->in2 : bData};
      } else {
        feeds = @{entry->in0 : inData, entry->in1 : wData};
      }
      NSDictionary* results = @{entry->out0 : outData};

      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv2d failed: ", reason));
    }
  }
  return output;
}

// ---------------------------------------------------------------------------
// conv1d (lifted to 2D NCHW with H=1)
// ---------------------------------------------------------------------------

Tensor conv1d_kernel(const Tensor& input, const Tensor& weight,
                     const Tensor& bias,
                     const std::vector<int64_t>& stride,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
  if (!input.device().is_mps() || !weight.device().is_mps()) {
    TP_THROW(RuntimeError, "conv1d(): input and weight must be on MPS");
  }
  if (input.dim() != 3 || weight.dim() != 3) {
    TP_THROW(RuntimeError, "conv1d(): expected 3D input and 3D weight");
  }
  Tensor in4 =
      materializeForGraph(input).reshape({input.size(0), input.size(1), 1,
                                          input.size(2)});
  Tensor w4 =
      materializeForGraph(weight).reshape({weight.size(0), weight.size(1), 1,
                                           weight.size(2)});
  const int64_t s = dim_param(stride, 0, 1);
  const int64_t p = dim_param(padding, 0, 0);
  const int64_t d = dim_param(dilation, 0, 1);
  Tensor out4 = conv2d_kernel(in4, w4, bias, {1, s}, {0, p}, {1, d}, groups);
  return out4.reshape({out4.size(0), out4.size(1), out4.size(3)});
}

// ---------------------------------------------------------------------------
// conv3d (5D NCDHW / OIDHW via LRU-cached MPSGraph — unblocks Conv3dVisionTower)
// ---------------------------------------------------------------------------

Tensor conv3d_kernel(const Tensor& input, const Tensor& weight,
                     const Tensor& bias,
                     const std::vector<int64_t>& stride,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
  if (!input.device().is_mps() || !weight.device().is_mps()) {
    TP_THROW(RuntimeError, "conv3d(): input and weight must be on MPS");
  }
  if (input.dim() != 5 || weight.dim() != 5) {
    TP_THROW(RuntimeError, "conv3d(): expected 5D input and 5D weight");
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t D = input.size(2);
  const int64_t H = input.size(3);
  const int64_t W = input.size(4);
  const int64_t O = weight.size(0);
  const int64_t kD = weight.size(2);
  const int64_t kH = weight.size(3);
  const int64_t kW = weight.size(4);
  if (weight.size(1) * groups != C) {
    TP_THROW(RuntimeError,
             "conv3d(): weight in_channels * groups must match input channels");
  }

  const int64_t sD = dim_param(stride, 0, 1);
  const int64_t sH = dim_param(stride, 1, 1);
  const int64_t sW = dim_param(stride, 2, 1);
  const int64_t pD = dim_param(padding, 0, 0);
  const int64_t pH = dim_param(padding, 1, 0);
  const int64_t pW = dim_param(padding, 2, 0);
  const int64_t dD = dim_param(dilation, 0, 1);
  const int64_t dH = dim_param(dilation, 1, 1);
  const int64_t dW = dim_param(dilation, 2, 1);

  const int64_t outD = conv_output_size(D, kD, sD, pD, dD);
  const int64_t outH = conv_output_size(H, kH, sH, pH, dH);
  const int64_t outW = conv_output_size(W, kW, sW, pW, dW);
  const bool has_bias = bias.defined();

  std::vector<int64_t> out_shape = {N, O, outD, outH, outW};
  Tensor output = Tensor(out_shape, input.dtype(), input.device());
  if (output.numel() == 0) {
    return output;
  }

  Tensor input_c = materializeForGraph(input);
  Tensor weight_c = materializeForGraph(
      weight.dtype() == input_c.dtype() ? weight : weight.to(input_c.dtype()));
  Tensor bias_c;
  if (has_bias) {
    if (bias.numel() != O) {
      TP_THROW(RuntimeError,
               "conv3d(): bias must have one element per output channel");
    }
    bias_c = materializeForGraph(
        bias.dtype() == input_c.dtype() ? bias : bias.to(input_c.dtype()));
  }

  const std::vector<int64_t> input_shape =
      static_cast<std::vector<int64_t>>(input.shape());
  const std::vector<int64_t> weight_shape =
      static_cast<std::vector<int64_t>>(weight.shape());
  const std::string key = graphKey(
      "conv3d",
      {shapeKey(input_shape), shapeKey(weight_shape),
       dtypeKey(input_c.dtype()), dtypeKey(weight_c.dtype()),
       std::to_string(sD), std::to_string(sH), std::to_string(sW),
       std::to_string(pD), std::to_string(pH), std::to_string(pW),
       std::to_string(dD), std::to_string(dH), std::to_string(dW),
       std::to_string(groups), std::string(has_bias ? "bias" : "nobias")});

  @autoreleasepool {
    @try {
      MPSShape* inShape = getMPSShape(input_shape);
      MPSShape* wShape = getMPSShape(weight_shape);
      MPSShape* outShape = getMPSShape(out_shape);
      std::vector<int64_t> bias_shape = {1, O, 1, 1, 1};
      MPSShape* biasShape = getMPSShape(bias_shape);
      const MPSDataType dt = getMPSDataType(input_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:inShape dataType:dt name:@"x"];
        MPSGraphTensor* wt =
            [graph placeholderWithShape:wShape dataType:dt name:@"w"];
        MPSGraphConvolution3DOpDescriptor* desc =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:sW
                              strideInY:sH
                              strideInZ:sD
                        dilationRateInX:dW
                        dilationRateInY:dH
                        dilationRateInZ:dD
                                 groups:groups
                            paddingLeft:pW
                           paddingRight:pW
                             paddingTop:pH
                          paddingBottom:pH
                           paddingFront:pD
                            paddingBack:pD
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        MPSGraphTensor* conv =
            [graph convolution3DWithSourceTensor:xt
                                   weightsTensor:wt
                                      descriptor:desc
                                            name:nil];
        MPSGraphTensor* result = conv;
        MPSGraphTensor* bt = nil;
        if (has_bias) {
          bt = [graph placeholderWithShape:biasShape dataType:dt name:@"b"];
          result = [graph additionWithPrimaryTensor:conv
                                    secondaryTensor:bt
                                               name:nil];
        }
        entry = new CachedGraph{graph, [xt retain], [wt retain],
                                has_bias ? [bt retain] : nil, [result retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(input_c)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* wData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(weight_c)
                                                  shape:wShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* outData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(output)
                                                  shape:outShape
                                               dataType:dt] autorelease];
      NSMutableDictionary* feeds =
          [NSMutableDictionary dictionaryWithObjectsAndKeys:
              inData, entry->input0, wData, entry->input1, nil];
      NSDictionary* results = @{entry->result : outData};
      if (has_bias) {
        MPSGraphTensorData* bData =
            [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(bias_c)
                                                    shape:biasShape
                                                 dataType:dt] autorelease];
        feeds[entry->input2] = bData;
      }

      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv3d failed: ", reason));
    }
  }
  return output;
}

// ---------------------------------------------------------------------------
// conv_transpose2d (via LRU-cached MPSGraph convolution2DDataGradient)
// ---------------------------------------------------------------------------

Tensor conv_transpose2d_kernel(const Tensor& input, const Tensor& weight,
                               const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding,
                               int64_t groups,
                               const std::vector<int64_t>& dilation) {
  if (!input.device().is_mps() || !weight.device().is_mps()) {
    TP_THROW(RuntimeError,
             "conv_transpose2d(): input and weight must be on MPS");
  }
  if (input.dim() != 4 || weight.dim() != 4) {
    TP_THROW(RuntimeError,
             "conv_transpose2d(): expected 4D input and 4D weight");
  }
  const int64_t N = input.size(0);
  const int64_t C_in = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);
  if (weight.size(0) != C_in) {
    TP_THROW(RuntimeError,
             "conv_transpose2d(): weight.size(0) must match input channels");
  }
  const int64_t C_out = weight.size(1) * groups;
  const int64_t kH = weight.size(2);
  const int64_t kW = weight.size(3);

  const int64_t sH = dim_param(stride, 0, 1);
  const int64_t sW = dim_param(stride, 1, 1);
  const int64_t pH = dim_param(padding, 0, 0);
  const int64_t pW = dim_param(padding, 1, 0);
  const int64_t opH = dim_param(output_padding, 0, 0);
  const int64_t opW = dim_param(output_padding, 1, 0);
  const int64_t dH = dim_param(dilation, 0, 1);
  const int64_t dW = dim_param(dilation, 1, 1);

  const int64_t outH = conv_transpose_output_size(H, kH, sH, pH, opH, dH);
  const int64_t outW = conv_transpose_output_size(W, kW, sW, pW, opW, dW);
  const bool has_bias = bias.defined();

  std::vector<int64_t> out_shape = {N, C_out, outH, outW};
  Tensor output = Tensor(out_shape, input.dtype(), input.device());
  if (output.numel() == 0) {
    return output;
  }

  Tensor input_c = materializeForGraph(input);
  // Forward conv2d uses OIHW = [C_in, C_out/G, kH, kW] where forward output
  // has C_in channels and forward input has C_out channels — which matches
  // conv_transpose2d's weight shape directly!
  Tensor weight_c = materializeForGraph(
      weight.dtype() == input_c.dtype() ? weight : weight.to(input_c.dtype()));
  Tensor bias_c;
  if (has_bias) {
    if (bias.numel() != C_out) {
      TP_THROW(RuntimeError,
               "conv_transpose2d(): bias must have one element per output "
               "channel");
    }
    bias_c = materializeForGraph(
        bias.dtype() == input_c.dtype() ? bias : bias.to(input_c.dtype()));
  }

  const Conv2DGraphKey ckey = make_conv2d_key_4d(
      /*op=*/3, input_c.dtype(), has_bias, /*layout=*/0,
      sH, sW, pH, pW, dH, dW, groups, input_c, weight_c, N, C_out, outH, outW);

  @autoreleasepool {
    @try {
      const MPSDataType dt = getMPSDataType(input_c.dtype());
      auto& cache = conv2d_local_cache();
      auto it = cache.find(ckey);
      Conv2DGraphEntry* entry = (it != cache.end()) ? it->second.get() : nullptr;
      if (!entry) {
        if (cache.size() >= 512) {
          cache.clear();
        }
        const std::vector<int64_t> input_shape = {
            input_c.size(0), input_c.size(1), input_c.size(2), input_c.size(3)};
        const std::vector<int64_t> weight_shape = {
            weight_c.size(0), weight_c.size(1), weight_c.size(2), weight_c.size(3)};
        MPSShape* inShape = getMPSShape(input_shape);
        MPSShape* wShape = getMPSShape(weight_shape);
        MPSShape* outShape = getMPSShape(out_shape);
        std::vector<int64_t> bias_shape = {1, C_out, 1, 1};
        MPSShape* biasShape = has_bias ? getMPSShape(bias_shape) : nil;

        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:inShape dataType:dt name:@"x"];
        MPSGraphTensor* wt =
            [graph placeholderWithShape:wShape dataType:dt name:@"w"];
        MPSGraphConvolution2DOpDescriptor* desc =
            [[MPSGraphConvolution2DOpDescriptor new] autorelease];
        desc.strideInX = sW;
        desc.strideInY = sH;
        desc.dilationRateInX = dW;
        desc.dilationRateInY = dH;
        desc.paddingStyle = MPSGraphPaddingStyleExplicit;
        desc.paddingLeft = pW;
        desc.paddingRight = pW;
        desc.paddingTop = pH;
        desc.paddingBottom = pH;
        desc.dataLayout = MPSGraphTensorNamedDataLayoutNCHW;
        desc.weightsLayout = MPSGraphTensorNamedDataLayoutOIHW;
        desc.groups = groups;

        MPSGraphTensor* deconv =
            [graph convolution2DDataGradientWithIncomingGradientTensor:xt
                                                         weightsTensor:wt
                                                           outputShape:outShape
                                          forwardConvolutionDescriptor:desc
                                                                  name:nil];
        MPSGraphTensor* result = deconv;
        MPSGraphTensor* bt = nil;
        if (has_bias) {
          bt = [graph placeholderWithShape:biasShape dataType:dt name:@"b"];
          result = [graph additionWithPrimaryTensor:deconv
                                    secondaryTensor:bt
                                               name:nil];
        }
        auto owned = std::make_unique<Conv2DGraphEntry>();
        owned->graph = graph;
        owned->in0 = [xt retain];
        owned->in1 = [wt retain];
        owned->in2 = has_bias ? [bt retain] : nil;
        owned->out0 = [result retain];
        owned->shape0 = [inShape retain];
        owned->shape1 = [wShape retain];
        owned->shape2 = has_bias ? [biasShape retain] : nil;
        owned->outShape = [outShape retain];
        entry = owned.get();
        cache.emplace(ckey, std::move(owned));
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(input_c)
                                                  shape:entry->shape0
                                               dataType:dt] autorelease];
      MPSGraphTensorData* wData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(weight_c)
                                                  shape:entry->shape1
                                               dataType:dt] autorelease];
      MPSGraphTensorData* outData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(output)
                                                  shape:entry->outShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = nil;
      if (has_bias) {
        MPSGraphTensorData* bData =
            [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(bias_c)
                                                    shape:entry->shape2
                                                 dataType:dt] autorelease];
        feeds = @{entry->in0 : inData, entry->in1 : wData, entry->in2 : bData};
      } else {
        feeds = @{entry->in0 : inData, entry->in1 : wData};
      }
      NSDictionary* results = @{entry->out0 : outData};

      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv_transpose2d failed: ",
                                         reason));
    }
  }
  return output;
}

// ---------------------------------------------------------------------------
// convolution_backward (1D, 2D, 3D — regular & transposed, LRU-cached)
// ---------------------------------------------------------------------------

namespace {

Tensor conv2d_data_grad(const Tensor& grad_output, const Tensor& weight,
                        const std::vector<int64_t>& input_shape,
                        int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                        int64_t dH, int64_t dW, int64_t groups) {
  Tensor grad_input =
      Tensor(input_shape, grad_output.dtype(), grad_output.device());
  if (grad_input.numel() == 0) {
    return grad_input;
  }
  Tensor dy_c = materializeForGraph(grad_output);
  Tensor w_c = materializeForGraph(
      weight.dtype() == dy_c.dtype() ? weight : weight.to(dy_c.dtype()));

  // Fast zero-copy 1x1 stride-1 pad-0 data gradient for N == 1 via TN MPP GEMM.
  const int64_t N = input_shape[0];
  const int64_t C_in = input_shape[1];
  const int64_t H = input_shape[2];
  const int64_t W = input_shape[3];
  const int64_t C_out = w_c.size(0);
  const int64_t kH = w_c.size(2);
  const int64_t kW = w_c.size(3);
  if (N == 1 &&
      is_pointwise_1x1_conv2d(kH, kW, sH, sW, pH, pW, groups, dy_c.dtype()) &&
      dy_c.size(0) == 1 && dy_c.size(1) == C_out &&
      dy_c.size(2) == H && dy_c.size(3) == W) {
    const int64_t spatial = H * W;
    Tensor w_t = w_c.reshape({C_out, C_in}).transpose(0, 1);
    return w_t.mm(dy_c.reshape({C_out, spatial})).reshape({1, C_in, H, W});
  }

  const Conv2DGraphKey ckey = make_conv2d_key_4d(
      /*op=*/1, dy_c.dtype(), /*has_bias=*/false, /*layout=*/0,
      sH, sW, pH, pW, dH, dW, groups, dy_c, w_c,
      input_shape[0], input_shape[1], input_shape[2], input_shape[3]);

  @autoreleasepool {
    @try {
      const MPSDataType dt = getMPSDataType(dy_c.dtype());
      auto& cache = conv2d_local_cache();
      auto it = cache.find(ckey);
      Conv2DGraphEntry* entry = (it != cache.end()) ? it->second.get() : nullptr;
      if (!entry) {
        if (cache.size() >= 512) {
          cache.clear();
        }
        const std::vector<int64_t> dy_shape = {
            dy_c.size(0), dy_c.size(1), dy_c.size(2), dy_c.size(3)};
        const std::vector<int64_t> w_shape = {
            w_c.size(0), w_c.size(1), w_c.size(2), w_c.size(3)};
        MPSShape* dyShape = getMPSShape(dy_shape);
        MPSShape* wShape = getMPSShape(w_shape);
        MPSShape* inShape = getMPSShape(input_shape);

        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* dyt =
            [graph placeholderWithShape:dyShape dataType:dt name:@"dy"];
        MPSGraphTensor* wt =
            [graph placeholderWithShape:wShape dataType:dt name:@"w"];
        MPSGraphConvolution2DOpDescriptor* desc =
            [[MPSGraphConvolution2DOpDescriptor new] autorelease];
        desc.strideInX = sW;
        desc.strideInY = sH;
        desc.dilationRateInX = dW;
        desc.dilationRateInY = dH;
        desc.paddingStyle = MPSGraphPaddingStyleExplicit;
        desc.paddingLeft = pW;
        desc.paddingRight = pW;
        desc.paddingTop = pH;
        desc.paddingBottom = pH;
        desc.dataLayout = MPSGraphTensorNamedDataLayoutNCHW;
        desc.weightsLayout = MPSGraphTensorNamedDataLayoutOIHW;
        desc.groups = groups;

        MPSGraphTensor* dx =
            [graph convolution2DDataGradientWithIncomingGradientTensor:dyt
                                                         weightsTensor:wt
                                                           outputShape:inShape
                                          forwardConvolutionDescriptor:desc
                                                                  name:nil];
        auto owned = std::make_unique<Conv2DGraphEntry>();
        owned->graph = graph;
        owned->in0 = [dyt retain];
        owned->in1 = [wt retain];
        owned->out0 = [dx retain];
        owned->shape0 = [dyShape retain];
        owned->shape1 = [wShape retain];
        owned->outShape = [inShape retain];
        entry = owned.get();
        cache.emplace(ckey, std::move(owned));
      }

      MPSGraphTensorData* dyData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(dy_c)
                                                  shape:entry->shape0
                                               dataType:dt] autorelease];
      MPSGraphTensorData* wData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(w_c)
                                                  shape:entry->shape1
                                               dataType:dt] autorelease];
      MPSGraphTensorData* dxData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(grad_input)
                                                  shape:entry->outShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->in0 : dyData, entry->in1 : wData};
      NSDictionary* results = @{entry->out0 : dxData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv2d_data_grad failed: ",
                                         reason));
    }
  }
  return grad_input;
}

Tensor conv2d_weight_grad(const Tensor& grad_output, const Tensor& input,
                          const std::vector<int64_t>& weight_shape,
                          int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                          int64_t dH, int64_t dW, int64_t groups) {
  Tensor grad_weight =
      Tensor(weight_shape, grad_output.dtype(), grad_output.device());
  if (grad_weight.numel() == 0) {
    return grad_weight;
  }
  Tensor dy_c = materializeForGraph(grad_output);
  Tensor x_c = materializeForGraph(
      input.dtype() == dy_c.dtype() ? input : input.to(dy_c.dtype()));

  // Fast zero-copy 1x1 stride-1 pad-0 weight gradient for N == 1 via NT MPP GEMM.
  const int64_t C_out = weight_shape[0];
  const int64_t C_in = weight_shape[1];
  const int64_t kH = weight_shape[2];
  const int64_t kW = weight_shape[3];
  const int64_t N = x_c.size(0);
  const int64_t H = x_c.size(2);
  const int64_t W = x_c.size(3);
  if (N == 1 &&
      is_pointwise_1x1_conv2d(kH, kW, sH, sW, pH, pW, groups, dy_c.dtype()) &&
      x_c.size(1) == C_in && dy_c.size(0) == 1 && dy_c.size(1) == C_out &&
      dy_c.size(2) == H && dy_c.size(3) == W) {
    const int64_t spatial = H * W;
    return dy_c.reshape({C_out, spatial})
        .mm(x_c.reshape({C_in, spatial}).transpose(0, 1))
        .reshape({C_out, C_in, 1, 1});
  }

  const Conv2DGraphKey ckey = make_conv2d_key_4d(
      /*op=*/2, dy_c.dtype(), /*has_bias=*/false, /*layout=*/0,
      sH, sW, pH, pW, dH, dW, groups, dy_c, x_c,
      weight_shape[0], weight_shape[1], weight_shape[2], weight_shape[3]);

  @autoreleasepool {
    @try {
      const MPSDataType dt = getMPSDataType(dy_c.dtype());
      auto& cache = conv2d_local_cache();
      auto it = cache.find(ckey);
      Conv2DGraphEntry* entry = (it != cache.end()) ? it->second.get() : nullptr;
      if (!entry) {
        if (cache.size() >= 512) {
          cache.clear();
        }
        const std::vector<int64_t> dy_shape = {
            dy_c.size(0), dy_c.size(1), dy_c.size(2), dy_c.size(3)};
        const std::vector<int64_t> x_shape = {
            x_c.size(0), x_c.size(1), x_c.size(2), x_c.size(3)};
        MPSShape* dyShape = getMPSShape(dy_shape);
        MPSShape* xShape = getMPSShape(x_shape);
        MPSShape* wShape = getMPSShape(weight_shape);

        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* dyt =
            [graph placeholderWithShape:dyShape dataType:dt name:@"dy"];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:xShape dataType:dt name:@"x"];
        MPSGraphConvolution2DOpDescriptor* desc =
            [[MPSGraphConvolution2DOpDescriptor new] autorelease];
        desc.strideInX = sW;
        desc.strideInY = sH;
        desc.dilationRateInX = dW;
        desc.dilationRateInY = dH;
        desc.paddingStyle = MPSGraphPaddingStyleExplicit;
        desc.paddingLeft = pW;
        desc.paddingRight = pW;
        desc.paddingTop = pH;
        desc.paddingBottom = pH;
        desc.dataLayout = MPSGraphTensorNamedDataLayoutNCHW;
        desc.weightsLayout = MPSGraphTensorNamedDataLayoutOIHW;
        desc.groups = groups;

        MPSGraphTensor* dw =
            [graph convolution2DWeightsGradientWithIncomingGradientTensor:dyt
                                                             sourceTensor:xt
                                                              outputShape:wShape
                                             forwardConvolutionDescriptor:desc
                                                                     name:nil];
        auto owned = std::make_unique<Conv2DGraphEntry>();
        owned->graph = graph;
        owned->in0 = [dyt retain];
        owned->in1 = [xt retain];
        owned->out0 = [dw retain];
        owned->shape0 = [dyShape retain];
        owned->shape1 = [xShape retain];
        owned->outShape = [wShape retain];
        entry = owned.get();
        cache.emplace(ckey, std::move(owned));
      }

      MPSGraphTensorData* dyData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(dy_c)
                                                  shape:entry->shape0
                                               dataType:dt] autorelease];
      MPSGraphTensorData* xData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
                                                  shape:entry->shape1
                                               dataType:dt] autorelease];
      MPSGraphTensorData* dwData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(grad_weight)
                                                  shape:entry->outShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->in0 : dyData, entry->in1 : xData};
      NSDictionary* results = @{entry->out0 : dwData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv2d_weight_grad failed: ",
                                         reason));
    }
  }
  return grad_weight;
}

Tensor conv3d_data_grad(const Tensor& grad_output, const Tensor& weight,
                        const std::vector<int64_t>& input_shape,
                        int64_t sD, int64_t sH, int64_t sW,
                        int64_t pD, int64_t pH, int64_t pW,
                        int64_t dD, int64_t dH, int64_t dW, int64_t groups) {
  Tensor grad_input =
      Tensor(input_shape, grad_output.dtype(), grad_output.device());
  if (grad_input.numel() == 0) {
    return grad_input;
  }
  Tensor dy_c = materializeForGraph(grad_output);
  Tensor w_c = materializeForGraph(
      weight.dtype() == dy_c.dtype() ? weight : weight.to(dy_c.dtype()));
  const std::vector<int64_t> dy_shape =
      static_cast<std::vector<int64_t>>(dy_c.shape());
  const std::vector<int64_t> w_shape =
      static_cast<std::vector<int64_t>>(w_c.shape());

  const std::string key = graphKey(
      "conv3d_bwd_data",
      {shapeKey(dy_shape), shapeKey(w_shape), shapeKey(input_shape),
       dtypeKey(dy_c.dtype()), std::to_string(sD), std::to_string(sH),
       std::to_string(sW), std::to_string(pD), std::to_string(pH),
       std::to_string(pW), std::to_string(dD), std::to_string(dH),
       std::to_string(dW), std::to_string(groups)});

  @autoreleasepool {
    @try {
      MPSShape* dyShape = getMPSShape(dy_shape);
      MPSShape* wShape = getMPSShape(w_shape);
      MPSShape* inShape = getMPSShape(input_shape);
      const MPSDataType dt = getMPSDataType(dy_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* dyt =
            [graph placeholderWithShape:dyShape dataType:dt name:@"dy"];
        MPSGraphTensor* wt =
            [graph placeholderWithShape:wShape dataType:dt name:@"w"];
        MPSGraphConvolution3DOpDescriptor* desc =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:sW
                              strideInY:sH
                              strideInZ:sD
                        dilationRateInX:dW
                        dilationRateInY:dH
                        dilationRateInZ:dD
                                 groups:groups
                            paddingLeft:pW
                           paddingRight:pW
                             paddingTop:pH
                          paddingBottom:pH
                           paddingFront:pD
                            paddingBack:pD
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        MPSGraphTensor* dx =
            [graph convolution3DDataGradientWithIncomingGradientTensor:dyt
                                                         weightsTensor:wt
                                                           outputShape:inShape
                                          forwardConvolutionDescriptor:desc
                                                                  name:nil];
        entry = new CachedGraph{graph, [dyt retain], [wt retain], nil,
                                [dx retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* dyData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(dy_c)
                                                  shape:dyShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* wData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(w_c)
                                                  shape:wShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* dxData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(grad_input)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->input0 : dyData, entry->input1 : wData};
      NSDictionary* results = @{entry->result : dxData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv3d_data_grad failed: ",
                                         reason));
    }
  }
  return grad_input;
}

Tensor conv3d_weight_grad(const Tensor& grad_output, const Tensor& input,
                          const std::vector<int64_t>& weight_shape,
                          int64_t sD, int64_t sH, int64_t sW,
                          int64_t pD, int64_t pH, int64_t pW,
                          int64_t dD, int64_t dH, int64_t dW, int64_t groups) {
  Tensor grad_weight =
      Tensor(weight_shape, grad_output.dtype(), grad_output.device());
  if (grad_weight.numel() == 0) {
    return grad_weight;
  }
  Tensor dy_c = materializeForGraph(grad_output);
  Tensor x_c = materializeForGraph(
      input.dtype() == dy_c.dtype() ? input : input.to(dy_c.dtype()));
  const std::vector<int64_t> dy_shape =
      static_cast<std::vector<int64_t>>(dy_c.shape());
  const std::vector<int64_t> x_shape =
      static_cast<std::vector<int64_t>>(x_c.shape());

  const std::string key = graphKey(
      "conv3d_bwd_weight",
      {shapeKey(dy_shape), shapeKey(x_shape), shapeKey(weight_shape),
       dtypeKey(dy_c.dtype()), std::to_string(sD), std::to_string(sH),
       std::to_string(sW), std::to_string(pD), std::to_string(pH),
       std::to_string(pW), std::to_string(dD), std::to_string(dH),
       std::to_string(dW), std::to_string(groups)});

  @autoreleasepool {
    @try {
      MPSShape* dyShape = getMPSShape(dy_shape);
      MPSShape* xShape = getMPSShape(x_shape);
      MPSShape* wShape = getMPSShape(weight_shape);
      const MPSDataType dt = getMPSDataType(dy_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* dyt =
            [graph placeholderWithShape:dyShape dataType:dt name:@"dy"];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:xShape dataType:dt name:@"x"];
        MPSGraphConvolution3DOpDescriptor* desc =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:sW
                              strideInY:sH
                              strideInZ:sD
                        dilationRateInX:dW
                        dilationRateInY:dH
                        dilationRateInZ:dD
                                 groups:groups
                            paddingLeft:pW
                           paddingRight:pW
                             paddingTop:pH
                          paddingBottom:pH
                           paddingFront:pD
                            paddingBack:pD
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        MPSGraphTensor* dw =
            [graph convolution3DWeightsGradientWithIncomingGradientTensor:dyt
                                                             sourceTensor:xt
                                                              outputShape:wShape
                                             forwardConvolutionDescriptor:desc
                                                                     name:nil];
        entry = new CachedGraph{graph, [dyt retain], [xt retain], nil,
                                [dw retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* dyData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(dy_c)
                                                  shape:dyShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* xData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(x_c)
                                                  shape:xShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* dwData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(grad_weight)
                                                  shape:wShape
                                               dataType:dt] autorelease];
      NSDictionary* feeds = @{entry->input0 : dyData, entry->input1 : xData};
      NSDictionary* results = @{entry->result : dwData};
      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv3d_weight_grad failed: ",
                                         reason));
    }
  }
  return grad_weight;
}

} // namespace

std::tuple<Tensor, Tensor, Tensor> convolution_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::optional<std::vector<int64_t>>& bias_sizes,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<bool>& output_mask) {
  (void)bias_sizes;
  (void)output_padding;
  const bool want_input = output_mask.size() > 0 && output_mask[0];
  const bool want_weight = output_mask.size() > 1 && output_mask[1];
  const bool want_bias = output_mask.size() > 2 && output_mask[2];

  Tensor grad_input;
  Tensor grad_weight;
  Tensor grad_bias;

  const int64_t ndim = input.dim();
  if (ndim == 3) {
    // 1D convolution backward: lift to 2D with H=1.
    Tensor dy4 = materializeForGraph(grad_output)
                     .reshape({grad_output.size(0), grad_output.size(1), 1,
                               grad_output.size(2)});
    Tensor x4 = materializeForGraph(input)
                    .reshape({input.size(0), input.size(1), 1, input.size(2)});
    Tensor w4 = materializeForGraph(weight)
                    .reshape({weight.size(0), weight.size(1), 1,
                              weight.size(2)});
    const int64_t s = dim_param(stride, 0, 1);
    const int64_t p = dim_param(padding, 0, 0);
    const int64_t d = dim_param(dilation, 0, 1);
    if (!transposed) {
      if (want_input) {
        grad_input = conv2d_data_grad(
                         dy4, w4,
                         static_cast<std::vector<int64_t>>(x4.shape()),
                         1, s, 0, p, 1, d, groups)
                         .reshape(static_cast<std::vector<int64_t>>(input.shape()));
      }
      if (want_weight) {
        grad_weight = conv2d_weight_grad(
                          dy4, x4,
                          static_cast<std::vector<int64_t>>(w4.shape()),
                          1, s, 0, p, 1, d, groups)
                          .reshape(static_cast<std::vector<int64_t>>(weight.shape()));
      }
    } else {
      if (want_input) {
        grad_input = conv2d_kernel(dy4, w4, Tensor(), {1, s}, {0, p}, {1, d},
                                   groups)
                         .reshape(static_cast<std::vector<int64_t>>(input.shape()));
      }
      if (want_weight) {
        grad_weight = conv2d_weight_grad(
                          x4, dy4,
                          static_cast<std::vector<int64_t>>(w4.shape()),
                          1, s, 0, p, 1, d, groups)
                          .reshape(static_cast<std::vector<int64_t>>(weight.shape()));
      }
    }
  } else if (ndim == 4) {
    const int64_t sH = dim_param(stride, 0, 1);
    const int64_t sW = dim_param(stride, 1, 1);
    const int64_t pH = dim_param(padding, 0, 0);
    const int64_t pW = dim_param(padding, 1, 0);
    const int64_t dH = dim_param(dilation, 0, 1);
    const int64_t dW = dim_param(dilation, 1, 1);
    if (!transposed) {
      if (want_input) {
        grad_input = conv2d_data_grad(
            grad_output, weight,
            static_cast<std::vector<int64_t>>(input.shape()),
            sH, sW, pH, pW, dH, dW, groups);
      }
      if (want_weight) {
        grad_weight = conv2d_weight_grad(
            grad_output, input,
            static_cast<std::vector<int64_t>>(weight.shape()),
            sH, sW, pH, pW, dH, dW, groups);
      }
    } else {
      // Transposed conv2d backward: grad_input is forward conv2d(grad_output, w),
      // grad_weight is forward weight_grad(input, grad_output).
      if (want_input) {
        grad_input = conv2d_kernel(grad_output, weight, Tensor(),
                                   {sH, sW}, {pH, pW}, {dH, dW}, groups);
      }
      if (want_weight) {
        grad_weight = conv2d_weight_grad(
            input, grad_output,
            static_cast<std::vector<int64_t>>(weight.shape()),
            sH, sW, pH, pW, dH, dW, groups);
      }
    }
  } else if (ndim == 5) {
    const int64_t sD = dim_param(stride, 0, 1);
    const int64_t sH = dim_param(stride, 1, 1);
    const int64_t sW = dim_param(stride, 2, 1);
    const int64_t pD = dim_param(padding, 0, 0);
    const int64_t pH = dim_param(padding, 1, 0);
    const int64_t pW = dim_param(padding, 2, 0);
    const int64_t dD = dim_param(dilation, 0, 1);
    const int64_t dH = dim_param(dilation, 1, 1);
    const int64_t dW = dim_param(dilation, 2, 1);
    if (!transposed) {
      if (want_input) {
        grad_input = conv3d_data_grad(
            grad_output, weight,
            static_cast<std::vector<int64_t>>(input.shape()),
            sD, sH, sW, pD, pH, pW, dD, dH, dW, groups);
      }
      if (want_weight) {
        grad_weight = conv3d_weight_grad(
            grad_output, input,
            static_cast<std::vector<int64_t>>(weight.shape()),
            sD, sH, sW, pD, pH, pW, dD, dH, dW, groups);
      }
    } else {
      if (want_input) {
        grad_input = conv3d_kernel(grad_output, weight, Tensor(),
                                   {sD, sH, sW}, {pD, pH, pW}, {dD, dH, dW},
                                   groups);
      }
      if (want_weight) {
        grad_weight = conv3d_weight_grad(
            input, grad_output,
            static_cast<std::vector<int64_t>>(weight.shape()),
            sD, sH, sW, pD, pH, pW, dD, dH, dW, groups);
      }
    }
  } else {
    TP_THROW(RuntimeError,
             "MPS convolution_backward expects 3D, 4D, or 5D input, got ",
             ndim, "D");
  }

  if (want_bias) {
    const int64_t N = grad_output.size(0);
    const int64_t C = grad_output.size(1);
    if (C == 0) {
      grad_bias = Tensor({0}, grad_output.dtype(), grad_output.device());
    } else if (grad_output.numel() == 0) {
      grad_bias = Tensor::zeros({C}, grad_output.dtype(), grad_output.device());
    } else {
      // Reduce trailing spatial dims in one native Metal rowSumShader pass,
      // then fold the tiny [N, C] batch axis on native Metal as well.
      Tensor dy_c = materializeForGraph(grad_output);
      const int64_t spatial = dy_c.numel() / (N * C);
      Tensor spatial_sum =
          dy_c.reshape({N, C, spatial}).sum(int64_t{2}, /*keepdim=*/false);
      if (N == 1) {
        grad_bias = spatial_sum.reshape({C});
      } else {
        grad_bias = spatial_sum.transpose(0, 1)
                        .contiguous()
                        .sum(int64_t{1}, /*keepdim=*/false);
      }
    }
  }

  return std::make_tuple(grad_input, grad_weight, grad_bias);
}

// ---------------------------------------------------------------------------
// conv_transpose1d (lifted to 2D with H=1) & conv_transpose3d (cached MPSGraph)
// ---------------------------------------------------------------------------

Tensor conv_transpose1d_kernel(const Tensor& input, const Tensor& weight,
                               const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding,
                               int64_t groups,
                               const std::vector<int64_t>& dilation) {
  if (!input.device().is_mps() || !weight.device().is_mps()) {
    TP_THROW(RuntimeError,
             "conv_transpose1d(): input and weight must be on MPS");
  }
  if (input.dim() != 3 || weight.dim() != 3) {
    TP_THROW(RuntimeError,
             "conv_transpose1d(): expected 3D input and 3D weight");
  }
  Tensor in4 = materializeForGraph(input).reshape(
      {input.size(0), input.size(1), 1, input.size(2)});
  Tensor w4 = materializeForGraph(weight).reshape(
      {weight.size(0), weight.size(1), 1, weight.size(2)});
  const int64_t s = dim_param(stride, 0, 1);
  const int64_t p = dim_param(padding, 0, 0);
  const int64_t op = dim_param(output_padding, 0, 0);
  const int64_t d = dim_param(dilation, 0, 1);
  Tensor out4 = conv_transpose2d_kernel(in4, w4, bias, {1, s}, {0, p}, {0, op},
                                        groups, {1, d});
  return out4.reshape({out4.size(0), out4.size(1), out4.size(3)});
}

Tensor conv_transpose3d_kernel(const Tensor& input, const Tensor& weight,
                               const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding,
                               int64_t groups,
                               const std::vector<int64_t>& dilation) {
  if (!input.device().is_mps() || !weight.device().is_mps()) {
    TP_THROW(RuntimeError,
             "conv_transpose3d(): input and weight must be on MPS");
  }
  if (input.dim() != 5 || weight.dim() != 5) {
    TP_THROW(RuntimeError,
             "conv_transpose3d(): expected 5D input and 5D weight");
  }
  const int64_t N = input.size(0);
  const int64_t C_in = input.size(1);
  const int64_t D = input.size(2);
  const int64_t H = input.size(3);
  const int64_t W = input.size(4);
  if (weight.size(0) != C_in) {
    TP_THROW(RuntimeError,
             "conv_transpose3d(): weight.size(0) must match input channels");
  }
  const int64_t C_out = weight.size(1) * groups;
  const int64_t kD = weight.size(2);
  const int64_t kH = weight.size(3);
  const int64_t kW = weight.size(4);

  const int64_t sD = dim_param(stride, 0, 1);
  const int64_t sH = dim_param(stride, 1, 1);
  const int64_t sW = dim_param(stride, 2, 1);
  const int64_t pD = dim_param(padding, 0, 0);
  const int64_t pH = dim_param(padding, 1, 0);
  const int64_t pW = dim_param(padding, 2, 0);
  const int64_t opD = dim_param(output_padding, 0, 0);
  const int64_t opH = dim_param(output_padding, 1, 0);
  const int64_t opW = dim_param(output_padding, 2, 0);
  const int64_t dD = dim_param(dilation, 0, 1);
  const int64_t dH = dim_param(dilation, 1, 1);
  const int64_t dW = dim_param(dilation, 2, 1);

  const int64_t outD = conv_transpose_output_size(D, kD, sD, pD, opD, dD);
  const int64_t outH = conv_transpose_output_size(H, kH, sH, pH, opH, dH);
  const int64_t outW = conv_transpose_output_size(W, kW, sW, pW, opW, dW);
  const bool has_bias = bias.defined();

  std::vector<int64_t> out_shape = {N, C_out, outD, outH, outW};
  Tensor output = Tensor(out_shape, input.dtype(), input.device());
  if (output.numel() == 0) {
    return output;
  }

  Tensor input_c = materializeForGraph(input);
  Tensor weight_c = materializeForGraph(
      weight.dtype() == input_c.dtype() ? weight : weight.to(input_c.dtype()));
  Tensor bias_c;
  if (has_bias) {
    if (bias.numel() != C_out) {
      TP_THROW(RuntimeError,
               "conv_transpose3d(): bias must have one element per output "
               "channel");
    }
    bias_c = materializeForGraph(
        bias.dtype() == input_c.dtype() ? bias : bias.to(input_c.dtype()));
  }

  const std::vector<int64_t> input_shape =
      static_cast<std::vector<int64_t>>(input_c.shape());
  const std::vector<int64_t> weight_shape =
      static_cast<std::vector<int64_t>>(weight_c.shape());
  const std::string key = graphKey(
      "conv_transpose3d",
      {shapeKey(input_shape), shapeKey(weight_shape), shapeKey(out_shape),
       dtypeKey(input_c.dtype()), std::to_string(sD), std::to_string(sH),
       std::to_string(sW), std::to_string(pD), std::to_string(pH),
       std::to_string(pW), std::to_string(dD), std::to_string(dH),
       std::to_string(dW), std::to_string(groups),
       std::string(has_bias ? "bias" : "nobias")});

  @autoreleasepool {
    @try {
      MPSShape* inShape = getMPSShape(input_shape);
      MPSShape* wShape = getMPSShape(weight_shape);
      MPSShape* outShape = getMPSShape(out_shape);
      std::vector<int64_t> bias_shape = {1, C_out, 1, 1, 1};
      MPSShape* biasShape = getMPSShape(bias_shape);
      const MPSDataType dt = getMPSDataType(input_c.dtype());

      CachedGraph* entry = findCachedGraph(key);
      if (!entry) {
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphTensor* xt =
            [graph placeholderWithShape:inShape dataType:dt name:@"x"];
        MPSGraphTensor* wt =
            [graph placeholderWithShape:wShape dataType:dt name:@"w"];
        MPSGraphConvolution3DOpDescriptor* desc =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:sW
                              strideInY:sH
                              strideInZ:sD
                        dilationRateInX:dW
                        dilationRateInY:dH
                        dilationRateInZ:dD
                                 groups:groups
                            paddingLeft:pW
                           paddingRight:pW
                             paddingTop:pH
                          paddingBottom:pH
                           paddingFront:pD
                            paddingBack:pD
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        MPSGraphTensor* deconv =
            [graph convolution3DDataGradientWithIncomingGradientTensor:xt
                                                         weightsTensor:wt
                                                           outputShape:outShape
                                          forwardConvolutionDescriptor:desc
                                                                  name:nil];
        MPSGraphTensor* result = deconv;
        MPSGraphTensor* bt = nil;
        if (has_bias) {
          bt = [graph placeholderWithShape:biasShape dataType:dt name:@"b"];
          result = [graph additionWithPrimaryTensor:deconv
                                    secondaryTensor:bt
                                               name:nil];
        }
        entry = new CachedGraph{graph, [xt retain], [wt retain],
                                has_bias ? [bt retain] : nil, [result retain]};
        storeCachedGraph(key, entry);
        entry = findCachedGraph(key);
      }

      MPSGraphTensorData* inData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(input_c)
                                                  shape:inShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* wData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(weight_c)
                                                  shape:wShape
                                               dataType:dt] autorelease];
      MPSGraphTensorData* outData =
          [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(output)
                                                  shape:outShape
                                               dataType:dt] autorelease];
      NSMutableDictionary* feeds =
          [NSMutableDictionary dictionaryWithObjectsAndKeys:
              inData, entry->input0, wData, entry->input1, nil];
      NSDictionary* results = @{entry->result : outData};
      if (has_bias) {
        MPSGraphTensorData* bData =
            [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(bias_c)
                                                    shape:biasShape
                                                 dataType:dt] autorelease];
        feeds[entry->input2] = bData;
      }

      getCurrentMPSStream()->executeMPSGraph(entry->graph, feeds, results,
                                             SyncType::COMMIT_ADAPTIVE);
    } @catch (NSException* e) {
      std::string reason =
          [e reason] ? std::string([[e reason] UTF8String])
                     : std::string("unknown");
      throw tensorplay::RuntimeError(
          {__FILE__, __func__, __LINE__},
          tensorplay::detail::format_msg("MPS conv_transpose3d failed: ",
                                         reason));
    }
  }
  return output;
}

Tensor convolution_kernel(const Tensor& input, const Tensor& weight,
                          const std::optional<Tensor>& bias_opt,
                          const std::vector<int64_t>& stride,
                          const std::vector<int64_t>& padding,
                          const std::vector<int64_t>& dilation,
                          bool transposed,
                          const std::vector<int64_t>& output_padding,
                          int64_t groups) {
  const Tensor bias = bias_opt.has_value() ? *bias_opt : Tensor();
  const int64_t ndim = input.dim();
  if (!transposed) {
    if (ndim == 3) {
      return conv1d_kernel(input, weight, bias, stride, padding, dilation,
                           groups);
    }
    if (ndim == 4) {
      return conv2d_kernel(input, weight, bias, stride, padding, dilation,
                           groups);
    }
    if (ndim == 5) {
      return conv3d_kernel(input, weight, bias, stride, padding, dilation,
                           groups);
    }
  } else {
    if (ndim == 3) {
      return conv_transpose1d_kernel(input, weight, bias, stride, padding,
                                     output_padding, groups, dilation);
    }
    if (ndim == 4) {
      return conv_transpose2d_kernel(input, weight, bias, stride, padding,
                                     output_padding, groups, dilation);
    }
    if (ndim == 5) {
      return conv_transpose3d_kernel(input, weight, bias, stride, padding,
                                     output_padding, groups, dilation);
    }
  }
  TP_THROW(RuntimeError,
           "MPS convolution expects 3D, 4D, or 5D input, got ", ndim, "D");
}

std::tuple<Tensor, Tensor, Tensor> convolution_backward_overrideable_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<bool>& output_mask) {
  return convolution_backward_kernel(
      grad_output, input, weight, std::nullopt, stride, padding, dilation,
      transposed, output_padding, groups, output_mask);
}

Tensor conv2d_relu_kernel(const Tensor& input, const Tensor& weight,
                          const std::optional<Tensor>& bias_opt,
                          const std::vector<int64_t>& stride,
                          const std::vector<int64_t>& padding,
                          const std::vector<int64_t>& dilation,
                          int64_t groups) {
  const Tensor bias = bias_opt.has_value() ? *bias_opt : Tensor();
  return conv2d_kernel(input, weight, bias, stride, padding, dilation, groups)
      .relu();
}

// ---------------------------------------------------------------------------
// deform_conv2d & deform_conv2d_backward (native Metal kernels in DeformConv.metal)
// ---------------------------------------------------------------------------

namespace {

bool is_deform_conv_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

void validate_deform_conv2d(const char* op_name, const Tensor& input,
                            const Tensor& weight, const Tensor& offset,
                            const Tensor& mask,
                            const std::optional<Tensor>& bias,
                            const std::vector<int64_t>& stride,
                            const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& dilation,
                            int64_t groups, int64_t offset_groups,
                            bool use_mask, int64_t& out_h, int64_t& out_w) {
  if (!input.device().is_mps() || !weight.device().is_mps() ||
      !offset.device().is_mps()) {
    TP_THROW(RuntimeError, op_name,
             ": input, weight, and offset must be on MPS");
  }
  if (input.dim() != 4 || weight.dim() != 4 || offset.dim() != 4) {
    TP_THROW(RuntimeError, op_name,
             ": expected 4-D input, weight and offset");
  }
  if (stride.size() != 2 || padding.size() != 2 || dilation.size() != 2) {
    TP_THROW(RuntimeError, op_name,
             ": stride, padding and dilation must have 2 entries");
  }
  if (stride[0] <= 0 || stride[1] <= 0 || dilation[0] <= 0 ||
      dilation[1] <= 0 || padding[0] < 0 || padding[1] < 0) {
    TP_THROW(RuntimeError, op_name,
             ": stride/dilation must be positive and padding non-negative");
  }
  if (groups <= 0 || offset_groups <= 0) {
    TP_THROW(RuntimeError, op_name,
             ": groups and offset_groups must be positive");
  }
  const int64_t C = input.size(1);
  const int64_t OC = weight.size(0);
  const int64_t kH = weight.size(2);
  const int64_t kW = weight.size(3);
  if (weight.size(1) * groups != C) {
    TP_THROW(RuntimeError, op_name,
             ": weight channels times groups must match input channels");
  }
  if (OC % groups != 0) {
    TP_THROW(RuntimeError, op_name,
             ": output channels must be divisible by groups");
  }
  if (C % offset_groups != 0) {
    TP_THROW(RuntimeError, op_name,
             ": input channels must be divisible by offset_groups");
  }
  if (offset.size(0) != input.size(0) ||
      offset.size(1) != offset_groups * 2 * kH * kW) {
    TP_THROW(RuntimeError, op_name, ": offset shape mismatch");
  }
  const int64_t ker_h = dilation[0] * (kH - 1) + 1;
  const int64_t ker_w = dilation[1] * (kW - 1) + 1;
  out_h = (input.size(2) + 2 * padding[0] - ker_h) / stride[0] + 1;
  out_w = (input.size(3) + 2 * padding[1] - ker_w) / stride[1] + 1;
  if (out_h <= 0 || out_w <= 0) {
    TP_THROW(RuntimeError, op_name, ": computed output size must be positive");
  }
  if (offset.size(2) != out_h || offset.size(3) != out_w) {
    TP_THROW(RuntimeError, op_name,
             ": offset spatial size must match computed output size");
  }
  if (use_mask) {
    if (!mask.defined() || !mask.device().is_mps() || mask.dim() != 4 ||
        mask.size(0) != input.size(0) ||
        mask.size(1) != offset_groups * kH * kW ||
        mask.size(2) != out_h || mask.size(3) != out_w) {
      TP_THROW(RuntimeError, op_name, ": mask shape/device mismatch");
    }
  }
  if (bias.has_value() && bias->defined()) {
    if (!bias->device().is_mps() || bias->numel() != OC) {
      TP_THROW(RuntimeError, op_name,
               ": bias must be on MPS with size matching output channels");
    }
  }
  if (!is_deform_conv_dtype(input.dtype())) {
    TP_THROW(TypeError, op_name,
             ": MPS supports float32, float16, and bfloat16, got ",
             toString(input.dtype()));
  }
  if (input.dtype() != weight.dtype() || input.dtype() != offset.dtype() ||
      (use_mask && input.dtype() != mask.dtype())) {
    TP_THROW(RuntimeError, op_name,
             ": input, weight, offset and mask must have the same dtype");
  }
}

Tensor compute_conv_grad_bias(const Tensor& grad_output) {
  const int64_t N = grad_output.size(0);
  const int64_t C = grad_output.size(1);
  if (C == 0) {
    return Tensor({0}, grad_output.dtype(), grad_output.device());
  }
  if (grad_output.numel() == 0) {
    return Tensor::zeros({C}, grad_output.dtype(), grad_output.device());
  }
  Tensor dy_c = materializeForGraph(grad_output);
  const int64_t spatial = dy_c.numel() / (N * C);
  Tensor spatial_sum =
      dy_c.reshape({N, C, spatial}).sum(int64_t{2}, /*keepdim=*/false);
  if (N == 1) {
    return spatial_sum.reshape({C});
  }
  return spatial_sum.transpose(0, 1)
      .contiguous()
      .sum(int64_t{1}, /*keepdim=*/false);
}

} // namespace

Tensor deform_conv2d_kernel(const Tensor& input, const Tensor& weight,
                            const Tensor& offset, const Tensor& mask,
                            const std::optional<Tensor>& bias,
                            const std::vector<int64_t>& stride,
                            const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& dilation,
                            int64_t groups, int64_t offset_groups,
                            bool use_mask) {
  int64_t out_h = 0;
  int64_t out_w = 0;
  validate_deform_conv2d("deform_conv2d", input, weight, offset, mask, bias,
                         stride, padding, dilation, groups, offset_groups,
                         use_mask, out_h, out_w);

  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);
  const int64_t OC = weight.size(0);
  const int64_t IC = weight.size(1);
  const int64_t kH = weight.size(2);
  const int64_t kW = weight.size(3);
  const bool has_bias = bias.has_value() && bias->defined();

  Tensor output =
      Tensor::empty({N, OC, out_h, out_w}, input.dtype(), input.device());
  const int64_t nthreads = N * OC * out_h * out_w;
  if (nthreads == 0) {
    return output;
  }
  if (nthreads > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    TP_THROW(RuntimeError,
             "deform_conv2d: output element count exceeds 32-bit Metal grid");
  }

  // Materialize all inputs BEFORE entering run_serialized.
  Tensor ic = materializeForGraph(input);
  Tensor wc = materializeForGraph(weight);
  Tensor oc = materializeForGraph(offset);
  Tensor mc = use_mask ? materializeForGraph(mask) : ic;
  Tensor bc =
      has_bias ? materializeForGraph(
                     bias->dtype() == ic.dtype() ? *bias : bias->to(ic.dtype()))
               : ic;

  MpsDeformConv2DParams params{};
  params.N = static_cast<int32_t>(N);
  params.C = static_cast<int32_t>(C);
  params.H = static_cast<int32_t>(H);
  params.W = static_cast<int32_t>(W);
  params.OC = static_cast<int32_t>(OC);
  params.IC = static_cast<int32_t>(IC);
  params.kH = static_cast<int32_t>(kH);
  params.kW = static_cast<int32_t>(kW);
  params.outH = static_cast<int32_t>(out_h);
  params.outW = static_cast<int32_t>(out_w);
  params.sH = static_cast<int32_t>(stride[0]);
  params.sW = static_cast<int32_t>(stride[1]);
  params.padH = static_cast<int32_t>(padding[0]);
  params.padW = static_cast<int32_t>(padding[1]);
  params.dH = static_cast<int32_t>(dilation[0]);
  params.dW = static_cast<int32_t>(dilation[1]);
  params.in_per_group = static_cast<int32_t>(C / groups);
  params.out_per_group = static_cast<int32_t>(OC / groups);
  params.c_per_off = static_cast<int32_t>(C / offset_groups);
  params.offset_groups = static_cast<int32_t>(offset_groups);
  params.flags = (use_mask ? kMpsDeformFlagUseMask : 0u) |
                 (has_bias ? kMpsDeformFlagHasBias : 0u);
  params.nthreads = static_cast<uint32_t>(nthreads);

  MTLComputePipelineState_t pso = get_cached_conv_pso(
      "deform_conv2d_fwd_" + scalarToMetalTypeString(ic.dtype()));
  if (pso == nil) {
    TP_THROW(RuntimeError,
             "deform_conv2d: missing Metal shader for dtype ",
             toString(ic.dtype()));
  }

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, ic, wc, oc, mc, bc, output, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(nthreads));
    }
  });
  return output;
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
deform_conv2d_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const Tensor& offset, const Tensor& mask,
    const std::optional<Tensor>& bias, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation,
    int64_t groups, int64_t offset_groups, bool use_mask,
    const std::vector<bool>& output_mask) {
  if (output_mask.size() != 5) {
    TP_THROW(RuntimeError,
             "deform_conv2d_backward: output_mask must have 5 entries");
  }
  int64_t out_h = 0;
  int64_t out_w = 0;
  validate_deform_conv2d("deform_conv2d_backward", input, weight, offset, mask,
                         bias, stride, padding, dilation, groups,
                         offset_groups, use_mask, out_h, out_w);

  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t H = input.size(2);
  const int64_t W = input.size(3);
  const int64_t OC = weight.size(0);
  const int64_t IC = weight.size(1);
  const int64_t kH = weight.size(2);
  const int64_t kW = weight.size(3);
  if (!grad_output.device().is_mps() || grad_output.dim() != 4 ||
      grad_output.size(0) != N || grad_output.size(1) != OC ||
      grad_output.size(2) != out_h || grad_output.size(3) != out_w) {
    TP_THROW(RuntimeError,
             "deform_conv2d_backward: grad_output must be on MPS with shape [",
             N, ", ", OC, ", ", out_h, ", ", out_w, "]");
  }

  const bool need_input = output_mask[0];
  const bool need_weight = output_mask[1];
  const bool need_offset = output_mask[2];
  const bool need_mask = output_mask[3];
  const bool need_bias = output_mask[4];

  const DType dt = input.dtype();
  const Device dev = input.device();

  Tensor grad_input;
  Tensor grad_weight;
  Tensor grad_offset;
  Tensor grad_mask;
  Tensor grad_bias;

  Tensor gc = materializeForGraph(
      grad_output.dtype() == dt ? grad_output : grad_output.to(dt));
  if (need_bias) {
    grad_bias = compute_conv_grad_bias(gc);
  }

  const bool need_kernel =
      need_input || need_weight || need_offset || (need_mask && use_mask);
  const int64_t nthreads = N * OC * out_h * out_w;
  if (!need_kernel || nthreads == 0) {
    if (need_input) grad_input = Tensor::zeros({N, C, H, W}, dt, dev);
    if (need_weight) grad_weight = Tensor::zeros({OC, IC, kH, kW}, dt, dev);
    if (need_offset) {
      grad_offset =
          Tensor::zeros({N, 2 * offset_groups * kH * kW, out_h, out_w}, dt, dev);
    }
    if (need_mask) {
      grad_mask = use_mask
                      ? Tensor::zeros({N, offset_groups * kH * kW, out_h, out_w},
                                      dt, dev)
                      : Tensor::zeros({1}, dt, dev);
    }
    return std::make_tuple(grad_input, grad_weight, grad_offset, grad_mask,
                           grad_bias);
  }
  if (nthreads > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    TP_THROW(RuntimeError,
             "deform_conv2d_backward: output element count exceeds 32-bit "
             "Metal grid");
  }

  // Materialize all inputs and allocate FP32 atomic accumulation buffers
  // BEFORE entering run_serialized.
  Tensor ic = materializeForGraph(input);
  Tensor wc = materializeForGraph(weight);
  Tensor oc = materializeForGraph(offset);
  Tensor mc = use_mask ? materializeForGraph(mask) : ic;

  Tensor dummy_f32 = Tensor::zeros({1}, DType::Float32, dev);
  Tensor gi_acc =
      need_input ? Tensor::zeros({N, C, H, W}, DType::Float32, dev) : dummy_f32;
  Tensor gw_acc = need_weight
                      ? Tensor::zeros({OC, IC, kH, kW}, DType::Float32, dev)
                      : dummy_f32;
  Tensor go_acc =
      need_offset
          ? Tensor::zeros({N, 2 * offset_groups * kH * kW, out_h, out_w},
                          DType::Float32, dev)
          : dummy_f32;
  Tensor gm_acc =
      (need_mask && use_mask)
          ? Tensor::zeros({N, offset_groups * kH * kW, out_h, out_w},
                          DType::Float32, dev)
          : dummy_f32;

  MpsDeformConv2DParams params{};
  params.N = static_cast<int32_t>(N);
  params.C = static_cast<int32_t>(C);
  params.H = static_cast<int32_t>(H);
  params.W = static_cast<int32_t>(W);
  params.OC = static_cast<int32_t>(OC);
  params.IC = static_cast<int32_t>(IC);
  params.kH = static_cast<int32_t>(kH);
  params.kW = static_cast<int32_t>(kW);
  params.outH = static_cast<int32_t>(out_h);
  params.outW = static_cast<int32_t>(out_w);
  params.sH = static_cast<int32_t>(stride[0]);
  params.sW = static_cast<int32_t>(stride[1]);
  params.padH = static_cast<int32_t>(padding[0]);
  params.padW = static_cast<int32_t>(padding[1]);
  params.dH = static_cast<int32_t>(dilation[0]);
  params.dW = static_cast<int32_t>(dilation[1]);
  params.in_per_group = static_cast<int32_t>(C / groups);
  params.out_per_group = static_cast<int32_t>(OC / groups);
  params.c_per_off = static_cast<int32_t>(C / offset_groups);
  params.offset_groups = static_cast<int32_t>(offset_groups);
  params.flags = (use_mask ? kMpsDeformFlagUseMask : 0u) |
                 (need_input ? kMpsDeformFlagNeedInput : 0u) |
                 (need_weight ? kMpsDeformFlagNeedWeight : 0u) |
                 (need_offset ? kMpsDeformFlagNeedOffset : 0u) |
                 ((need_mask && use_mask) ? kMpsDeformFlagNeedMask : 0u);
  params.nthreads = static_cast<uint32_t>(nthreads);

  MTLComputePipelineState_t pso = get_cached_conv_pso(
      "deform_conv2d_bwd_" + scalarToMetalTypeString(dt));
  if (pso == nil) {
    TP_THROW(RuntimeError,
             "deform_conv2d_backward: missing Metal shader for dtype ",
             toString(dt));
  }

  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, gc, ic, wc, oc, mc, gi_acc, gw_acc, go_acc, gm_acc,
                  params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(nthreads));
    }
  });

  if (need_input) {
    grad_input = (dt == DType::Float32) ? gi_acc : gi_acc.to(dt);
  }
  if (need_weight) {
    grad_weight = (dt == DType::Float32) ? gw_acc : gw_acc.to(dt);
  }
  if (need_offset) {
    grad_offset = (dt == DType::Float32) ? go_acc : go_acc.to(dt);
  }
  if (need_mask) {
    grad_mask = use_mask ? ((dt == DType::Float32) ? gm_acc : gm_acc.to(dt))
                         : Tensor::zeros({1}, dt, dev);
  }
  return std::make_tuple(grad_input, grad_weight, grad_offset, grad_mask,
                         grad_bias);
}

Tensor conv_grad_input_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups) {
  return std::get<0>(convolution_backward_kernel(
      grad_output, input, weight, std::nullopt, stride, padding, dilation,
      /*transposed=*/false, /*output_padding=*/{}, groups,
      {true, false, false}));
}

Tensor conv_grad_weight_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups) {
  return std::get<1>(convolution_backward_kernel(
      grad_output, input, weight, std::nullopt, stride, padding, dilation,
      /*transposed=*/false, /*output_padding=*/{}, groups,
      {false, true, false}));
}

Tensor conv_grad_bias_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups) {
  return std::get<2>(convolution_backward_kernel(
      grad_output, input, weight, std::nullopt, stride, padding, dilation,
      /*transposed=*/false, /*output_padding=*/{}, groups,
      {false, false, true}));
}

Tensor conv_transpose_grad_input_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<int64_t>& dilation) {
  return std::get<0>(convolution_backward_kernel(
      grad_output, input, weight, std::nullopt, stride, padding, dilation,
      /*transposed=*/true, output_padding, groups, {true, false, false}));
}

Tensor conv_transpose_grad_weight_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<int64_t>& dilation) {
  return std::get<1>(convolution_backward_kernel(
      grad_output, input, weight, std::nullopt, stride, padding, dilation,
      /*transposed=*/true, output_padding, groups, {false, true, false}));
}

Tensor conv_transpose_grad_bias_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<int64_t>& dilation) {
  return std::get<2>(convolution_backward_kernel(
      grad_output, input, weight, std::nullopt, stride, padding, dilation,
      /*transposed=*/true, output_padding, groups, {false, false, true}));
}

// ---------------------------------------------------------------------------
// Im2Col / Col2Im (+ backward) and depthwise / slow_conv_transpose3d.out
// ---------------------------------------------------------------------------

namespace {

struct Im2ColParamsHost {
  uint32_t N;
  uint32_t C;
  uint32_t H;
  uint32_t W;
  uint32_t kH;
  uint32_t kW;
  uint32_t pH;
  uint32_t pW;
  uint32_t sH;
  uint32_t sW;
  uint32_t dH;
  uint32_t dW;
  uint32_t OH;
  uint32_t OW;
  uint64_t total_col;
  uint64_t total_im;
};

void expand_im2col_pair(const std::vector<int64_t>& v, int64_t def,
                        const char* op, const char* name, int64_t& a,
                        int64_t& b) {
  if (v.empty()) {
    a = def;
    b = def;
    return;
  }
  if (v.size() == 1) {
    a = v[0];
    b = v[0];
    return;
  }
  if (v.size() == 2) {
    a = v[0];
    b = v[1];
    return;
  }
  TP_THROW(ValueError, op, ": ", name, " must have 1 or 2 elements");
}

} // namespace

Tensor im2col_kernel(const Tensor& self, const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& dilation,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& stride) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "im2col: input must be on MPS");
  }
  if (self.dim() != 3 && self.dim() != 4) {
    TP_THROW(ValueError, "im2col: expected 3D or 4D input");
  }
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "im2col on MPS supports float32/float16/bfloat16");
  }
  int64_t kH = 0, kW = 0, dH = 1, dW = 1, pH = 0, pW = 0, sH = 1, sW = 1;
  expand_im2col_pair(kernel_size, 0, "im2col", "kernel_size", kH, kW);
  expand_im2col_pair(dilation, 1, "im2col", "dilation", dH, dW);
  expand_im2col_pair(padding, 0, "im2col", "padding", pH, pW);
  expand_im2col_pair(stride, 1, "im2col", "stride", sH, sW);
  if (kH <= 0 || kW <= 0 || dH <= 0 || dW <= 0 || sH <= 0 || sW <= 0 ||
      pH < 0 || pW < 0) {
    TP_THROW(ValueError, "im2col: invalid kernel/dilation/padding/stride");
  }

  const bool batched = self.dim() == 4;
  Tensor x = batched ? self : self.unsqueeze(0);
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t OH = (H + 2 * pH - (dH * (kH - 1) + 1)) / sH + 1;
  const int64_t OW = (W + 2 * pW - (dW * (kW - 1) + 1)) / sW + 1;
  if (OH <= 0 || OW <= 0) {
    TP_THROW(RuntimeError, "im2col: calculated output shape is too small");
  }
  const int64_t CP = C * kH * kW;
  const int64_t L = OH * OW;
  Tensor out = Tensor::empty({N, CP, L}, dt, x.device());
  if (out.numel() == 0) {
    return batched ? out : out.squeeze(0);
  }
  Tensor x_c = materializeForGraph(x);
  Im2ColParamsHost params{
      static_cast<uint32_t>(N),  static_cast<uint32_t>(C),
      static_cast<uint32_t>(H),  static_cast<uint32_t>(W),
      static_cast<uint32_t>(kH), static_cast<uint32_t>(kW),
      static_cast<uint32_t>(pH), static_cast<uint32_t>(pW),
      static_cast<uint32_t>(sH), static_cast<uint32_t>(sW),
      static_cast<uint32_t>(dH), static_cast<uint32_t>(dW),
      static_cast<uint32_t>(OH), static_cast<uint32_t>(OW),
      static_cast<uint64_t>(out.numel()),
      static_cast<uint64_t>(x_c.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "im2col_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_col));
    }
  });
  return batched ? out : out.squeeze(0);
}

Tensor col2im_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                     const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& dilation,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& stride) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "col2im: input must be on MPS");
  }
  if (output_size.size() != 2) {
    TP_THROW(ValueError, "col2im: output_size must have 2 elements");
  }
  if (self.dim() != 2 && self.dim() != 3) {
    TP_THROW(ValueError, "col2im: expected 2D or 3D input");
  }
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "col2im on MPS supports float32/float16/bfloat16");
  }
  int64_t kH = 0, kW = 0, dH = 1, dW = 1, pH = 0, pW = 0, sH = 1, sW = 1;
  expand_im2col_pair(kernel_size, 0, "col2im", "kernel_size", kH, kW);
  expand_im2col_pair(dilation, 1, "col2im", "dilation", dH, dW);
  expand_im2col_pair(padding, 0, "col2im", "padding", pH, pW);
  expand_im2col_pair(stride, 1, "col2im", "stride", sH, sW);

  const bool batched = self.dim() == 3;
  Tensor x = batched ? self : self.unsqueeze(0);
  const int64_t N = x.size(0);
  const int64_t CP = x.size(1);
  const int64_t L = x.size(2);
  const int64_t H = output_size[0];
  const int64_t W = output_size[1];
  const int64_t OH = (H + 2 * pH - (dH * (kH - 1) + 1)) / sH + 1;
  const int64_t OW = (W + 2 * pW - (dW * (kW - 1) + 1)) / sW + 1;
  if (kH <= 0 || kW <= 0 || CP % (kH * kW) != 0 || L != OH * OW) {
    TP_THROW(RuntimeError,
             "col2im: input shape does not match kernel/output parameters");
  }
  const int64_t C = CP / (kH * kW);
  Tensor out = Tensor::empty({N, C, H, W}, dt, x.device());
  if (out.numel() == 0) {
    return batched ? out : out.squeeze(0);
  }
  Tensor x_c = materializeForGraph(x);
  Im2ColParamsHost params{
      static_cast<uint32_t>(N),  static_cast<uint32_t>(C),
      static_cast<uint32_t>(H),  static_cast<uint32_t>(W),
      static_cast<uint32_t>(kH), static_cast<uint32_t>(kW),
      static_cast<uint32_t>(pH), static_cast<uint32_t>(pW),
      static_cast<uint32_t>(sH), static_cast<uint32_t>(sW),
      static_cast<uint32_t>(dH), static_cast<uint32_t>(dW),
      static_cast<uint32_t>(OH), static_cast<uint32_t>(OW),
      static_cast<uint64_t>(x_c.numel()),
      static_cast<uint64_t>(out.numel())};
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  id<MTLComputePipelineState> pso = lib.getPipelineStateForFunc(
      "col2im_fwd_" + scalarToMetalTypeString(dt));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, x_c, out, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(params.total_im));
    }
  });
  return batched ? out : out.squeeze(0);
}

Tensor im2col_backward_kernel(const Tensor& grad_output,
                              const std::vector<int64_t>& input_size,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& dilation,
                              const std::vector<int64_t>& padding,
                              const std::vector<int64_t>& stride) {
  if (input_size.size() < 2) {
    TP_THROW(ValueError, "im2col_backward: input_size must have >= 2 dims");
  }
  std::vector<int64_t> out_sz = {input_size[input_size.size() - 2],
                                 input_size[input_size.size() - 1]};
  return col2im_kernel(grad_output, out_sz, kernel_size, dilation, padding,
                       stride);
}

Tensor col2im_backward_kernel(const Tensor& grad_output,
                              const std::vector<int64_t>& input_size,
                              const std::vector<int64_t>& output_size,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& dilation,
                              const std::vector<int64_t>& padding,
                              const std::vector<int64_t>& stride) {
  (void)input_size;
  (void)output_size;
  return im2col_kernel(grad_output, kernel_size, dilation, padding, stride);
}

Tensor conv_depthwise2d_kernel(const Tensor& self, const Tensor& weight,
                               const std::vector<int64_t>& kernel_size,
                               const std::optional<Tensor>& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation) {
  (void)kernel_size;
  return conv2d_kernel(self, weight, bias.value_or(Tensor()), stride, padding,
                       dilation, self.size(-3));
}

Tensor& conv_depthwise2d_out_kernel(const Tensor& self, const Tensor& weight,
                                    const std::vector<int64_t>& kernel_size,
                                    const std::optional<Tensor>& bias,
                                    const std::vector<int64_t>& stride,
                                    const std::vector<int64_t>& padding,
                                    const std::vector<int64_t>& dilation,
                                    Tensor& out) {
  write_out(out, conv_depthwise2d_kernel(self, weight, kernel_size, bias,
                                         stride, padding, dilation));
  return out;
}

Tensor conv_depthwise3d_kernel(const Tensor& self, const Tensor& weight,
                               const std::vector<int64_t>& kernel_size,
                               const std::optional<Tensor>& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation) {
  (void)kernel_size;
  return conv3d_kernel(self, weight, bias.value_or(Tensor()), stride, padding,
                       dilation, self.size(-4));
}

Tensor& slow_conv_transpose3d_out_kernel(
    const Tensor& self, const Tensor& weight,
    const std::vector<int64_t>& kernel_size, const std::optional<Tensor>& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& output_padding,
    const std::vector<int64_t>& dilation, Tensor& out) {
  (void)kernel_size;
  write_out(out, conv_transpose3d_kernel(self, weight, bias.value_or(Tensor()),
                                         stride, padding, output_padding,
                                         /*groups=*/1, dilation));
  return out;
}

TENSORPLAY_LIBRARY_IMPL(MPS, ConvolutionKernels) {
  m.impl("conv1d", conv1d_kernel);
  m.impl("conv2d", conv2d_kernel);
  m.impl("conv2d_relu", conv2d_relu_kernel);
  m.impl("conv3d", conv3d_kernel);
  m.impl("conv_transpose1d", conv_transpose1d_kernel);
  m.impl("conv_transpose2d", conv_transpose2d_kernel);
  m.impl("conv_transpose3d", conv_transpose3d_kernel);
  m.impl("convolution", convolution_kernel);
  m.impl("convolution_overrideable", convolution_kernel);
  m.impl("conv1d_grad_input", conv_grad_input_kernel);
  m.impl("conv1d_grad_weight", conv_grad_weight_kernel);
  m.impl("conv1d_grad_bias", conv_grad_bias_kernel);
  m.impl("conv2d_grad_input", conv_grad_input_kernel);
  m.impl("conv2d_grad_weight", conv_grad_weight_kernel);
  m.impl("conv2d_grad_bias", conv_grad_bias_kernel);
  m.impl("conv3d_grad_input", conv_grad_input_kernel);
  m.impl("conv3d_grad_weight", conv_grad_weight_kernel);
  m.impl("conv3d_grad_bias", conv_grad_bias_kernel);
  m.impl("conv_transpose1d_grad_input", conv_transpose_grad_input_kernel);
  m.impl("conv_transpose1d_grad_weight", conv_transpose_grad_weight_kernel);
  m.impl("conv_transpose1d_grad_bias", conv_transpose_grad_bias_kernel);
  m.impl("conv_transpose2d_grad_input", conv_transpose_grad_input_kernel);
  m.impl("conv_transpose2d_grad_weight", conv_transpose_grad_weight_kernel);
  m.impl("conv_transpose2d_grad_bias", conv_transpose_grad_bias_kernel);
  m.impl("conv_transpose3d_grad_input", conv_transpose_grad_input_kernel);
  m.impl("conv_transpose3d_grad_weight", conv_transpose_grad_weight_kernel);
  m.impl("conv_transpose3d_grad_bias", conv_transpose_grad_bias_kernel);
  m.impl("convolution_backward", convolution_backward_kernel);
  m.impl("convolution_backward_overrideable",
         convolution_backward_overrideable_kernel);
  m.impl("deform_conv2d", deform_conv2d_kernel);
  m.impl("deform_conv2d_backward", deform_conv2d_backward_kernel);
  m.impl("im2col", im2col_kernel);
  m.impl("im2col_backward", im2col_backward_kernel);
  m.impl("col2im", col2im_kernel);
  m.impl("col2im_backward", col2im_backward_kernel);
  m.impl("_conv_depthwise2d", conv_depthwise2d_kernel);
  m.impl("_conv_depthwise2d.out", conv_depthwise2d_out_kernel);
  m.impl("conv_depthwise3d", conv_depthwise3d_kernel);
  m.impl("slow_conv_transpose3d.out", slow_conv_transpose3d_out_kernel);
}

} // namespace mps
} // namespace tensorplay
