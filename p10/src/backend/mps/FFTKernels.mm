// Native Apple Silicon MPS Complex, FFT (MPSGraph GPU FFT), Spectral Window,
// and STFT / iSTFT forward & backward kernels.
//
// - Complex views (`view_as_real`, `view_as_complex`, `real`, `imag`) share
//   storage with zero element traffic; factories & elementwise ops (`complex`,
//   `polar`, `angle`, `isreal`, `conj_physical`) run via native Metal kernels
//   in `SpectralOps.metal`.
// - All 1D/2D/ND C2C, R2C, and C2R FFTs run natively on the Apple Silicon GPU
//   using cached `MPSGraph` FFT descriptors (`fastFourierTransformWithTensor`,
//   `realToHermiteanFFTWithTensor`, `HermiteanToRealFFTWithTensor`) with zero
//   CPU fallback or host bounce.
// - STFT / iSTFT forward and backward use fused gather-based Metal kernels +
//   batched GPU `MPSGraph` FFTs.

#include "Tensor.h"
#include "Complex.h"
#include "Context.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "OutWrite.h"
#include "Scalar.h"
#include "SizesAndStrides.h"
#include "TypePromotion.h"
#include "Utils.h"
#include "OperationUtils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"

#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorplay {
namespace mps {

namespace ops = tensorplay::tpx::ops;

namespace {

// ---------------------------------------------------------------------------
// Metal shader helpers & POD parameter structs (matching SpectralOps.metal)
// ---------------------------------------------------------------------------

struct HostFFTScaleBinsParams {
  uint64_t rows;
  uint32_t width;
  uint32_t start_bin;
  uint32_t end_bin;
  float scale;
};

struct HostWindowFillParams {
  uint32_t length;
  uint32_t denom;
  uint32_t kind;
  uint32_t pad0;
  float alpha;
  float beta;
};

struct HostSTFTPadParams {
  uint32_t batch;
  uint32_t len;
  uint32_t pad;
  uint32_t reflect;
};

struct HostSTFTFrameParams {
  uint32_t batch;
  uint32_t plen;
  uint32_t n_fft;
  uint32_t hop;
  uint32_t n_frames;
  uint32_t pad0;
};

struct HostISTFTOlapParams {
  uint32_t batch;
  uint32_t n_frames;
  uint32_t n_fft;
  uint32_t hop;
  uint32_t expected_len;
  uint32_t start;
  uint32_t out_len;
  uint32_t pad0;
};

struct HostISTFTBwdHermParams {
  uint32_t batch;
  uint32_t fft_size;
  uint32_t frames;
  uint32_t bins;
  int32_t nyquist_bin;
  uint32_t pad0;
};

MTLComputePipelineState_t get_spectral_pso(const std::string& name) {
  thread_local std::unordered_map<std::string, MTLComputePipelineState_t> cache;
  auto it = cache.find(name);
  if (it != cache.end()) {
    return it->second;
  }
  auto& lib = MetalShaderLibrary::getBundledLibrary();
  MTLComputePipelineState_t pso = lib.getPipelineStateForFunc(name);
  cache.emplace(name, pso);
  return pso;
}

std::string real_component_suffix(DType dt) {
  const DType rdt = isComplexType(dt) ? toRealValueType(dt) : dt;
  switch (rdt) {
    case DType::Float32:  return "float";
    case DType::Float16:  return "half";
    case DType::BFloat16: return "bfloat";
    default:
      TP_THROW(NotImplementedError,
               "MPS spectral/complex kernel does not support dtype ",
               toString(dt));
  }
}

bool is_mps_complex_real_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

bool is_mps_complex_dtype(DType dt) {
  return dt == DType::ComplexFloat || dt == DType::ComplexHalf ||
         dt == DType::BComplex32;
}

std::vector<int64_t> shape_vec(const Tensor& t) {
  return static_cast<std::vector<int64_t>>(t.shape());
}

int64_t wrap_dim_checked(int64_t dim, int64_t ndim) {
  TP_CHECK_INDEX(dim >= -ndim && dim < ndim,
                 "Dimension out of range (expected to be in range of [",
                 -ndim, ", ", ndim - 1, "], but got ", dim, ")");
  return (dim < 0) ? (dim + ndim) : dim;
}

bool mul2_overflows(int64_t v) {
  return v > std::numeric_limits<int64_t>::max() / 2 ||
         v < std::numeric_limits<int64_t>::min() / 2;
}

Tensor complex_component_view_mps(const Tensor& self, size_t component_offset,
                                  const char* op_name) {
  std::vector<int64_t> sizes = shape_vec(self);
  std::vector<int64_t> strides = self.strides();
  for (auto& s : strides) {
    if (mul2_overflows(s)) {
      TP_THROW(RuntimeError, op_name, ": stride overflow");
    }
    s *= 2;
  }
  const size_t offset = self.unsafeGetTensorImpl()->storage_offset();
  if (offset > (std::numeric_limits<size_t>::max() - component_offset) / 2) {
    TP_THROW(RuntimeError, op_name, ": storage offset overflow");
  }
  Tensor result(self.unsafeGetTensorImpl()->storage(), sizes, strides,
                toRealValueType(self.dtype()), offset * 2 + component_offset);
  result.unsafeGetTensorImpl()->set_is_view(true);
  result.unsafeGetTensorImpl()->share_version_counter(
      *self.unsafeGetTensorImpl());
  return result;
}

// Reinterprets a contiguous offset-0 complex MPS tensor as a contiguous
// `[..., 2]` real tensor of its underlying scalar type for Metal GPU layout,
// zero-fill, narrow, and copy operations.
Tensor raw_complex_as_real2(const Tensor& t) {
  std::vector<int64_t> sizes = shape_vec(t);
  std::vector<int64_t> strides = t.strides();
  for (auto& s : strides) {
    s *= 2;
  }
  sizes.push_back(2);
  strides.push_back(1);
  const size_t offset = t.unsafeGetTensorImpl()->storage_offset() * 2;
  return Tensor(t.unsafeGetTensorImpl()->storage(), sizes, strides,
                toRealValueType(t.dtype()), offset);
}

Tensor raw_real2_as_complex(const Tensor& t) {
  std::vector<int64_t> sizes = shape_vec(t);
  std::vector<int64_t> strides = t.strides();
  sizes.pop_back();
  strides.pop_back();
  for (auto& s : strides) {
    s /= 2;
  }
  const size_t offset = t.unsafeGetTensorImpl()->storage_offset() / 2;
  return Tensor(t.unsafeGetTensorImpl()->storage(), sizes, strides,
                toComplexType(t.dtype()), offset);
}

// Zero-initialized MPS tensor on GPU (uses real2 view for complex dtypes so
// Metal fill runs completely asynchronously with zero host synchronization).
Tensor zeros_mps_gpu(const std::vector<int64_t>& shape, DType dt,
                     const Device& dev) {
  if (isComplexType(dt)) {
    std::vector<int64_t> rshape = shape;
    rshape.push_back(2);
    Tensor r = ops::zeros(rshape, toRealValueType(dt), dev);
    return raw_real2_as_complex(r);
  }
  return ops::zeros(shape, dt, dev);
}

// GPU-native contiguous materialization for both real and complex tensors
// (routes strided complex tensors through real2 so Metal Copy.metal runs on GPU).
Tensor materialize_spectral(const Tensor& t) {
  if (t.is_contiguous() && t.storage_offset() == 0 && !t.is_conj()) {
    return t;
  }
  if (isComplexType(t.dtype())) {
    if (t.is_conj()) {
      Tensor resolved = ops::conj_physical(t);
      return materialize_spectral(resolved);
    }
    Tensor r2 = raw_complex_as_real2(t);
    Tensor r2_c = materializeForGraph(r2);
    return raw_real2_as_complex(r2_c);
  }
  return materializeForGraph(t);
}

// GPU-native complex-safe copy into `dst` slice from `src` slice.
void copy_gpu_slice(Tensor dst, const Tensor& src) {
  if (isComplexType(dst.dtype())) {
    raw_complex_as_real2(dst).copy_(raw_complex_as_real2(src));
  } else {
    dst.copy_(src);
  }
}

// ---------------------------------------------------------------------------
// Metal dispatch helpers for complex/spectral kernels
// ---------------------------------------------------------------------------

Tensor dispatch_real_to_complex_mps(const Tensor& real_in) {
  Tensor src = materializeForGraph(real_in);
  const DType cdt = toComplexType(src.dtype());
  Tensor out = Tensor::empty(shape_vec(src), cdt, src.device());
  const uint64_t n = static_cast<uint64_t>(src.numel());
  if (n == 0) {
    return out;
  }
  MTLComputePipelineState_t pso =
      get_spectral_pso("real_to_complex_" + real_component_suffix(src.dtype()));
  id<MTLBuffer> src_buf = mtlBufferOf(src);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:src_buf offset:0 atIndex:0];
      [encoder setBuffer:out_buf offset:0 atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor dispatch_extract_real_mps(const Tensor& cplx_in) {
  Tensor src = materialize_spectral(cplx_in);
  const DType rdt = toRealValueType(src.dtype());
  Tensor out = Tensor::empty(shape_vec(src), rdt, src.device());
  const uint64_t n = static_cast<uint64_t>(src.numel());
  if (n == 0) {
    return out;
  }
  MTLComputePipelineState_t pso = get_spectral_pso(
      "complex_extract_real_" + real_component_suffix(src.dtype()));
  id<MTLBuffer> src_buf = mtlBufferOf(src);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:src_buf offset:0 atIndex:0];
      [encoder setBuffer:out_buf offset:0 atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

void dispatch_fft_scale_bins_inplace(Tensor& cplx_contig, int64_t start_bin,
                                     int64_t end_bin, float scale) {
  if (cplx_contig.numel() == 0 || end_bin <= start_bin) {
    return;
  }
  const int64_t width = cplx_contig.size(-1);
  const int64_t rows = cplx_contig.numel() / width;
  if (rows <= 0 || width <= 0) {
    return;
  }
  MTLComputePipelineState_t pso = get_spectral_pso(
      "fft_scale_bins_" + real_component_suffix(cplx_contig.dtype()));
  HostFFTScaleBinsParams params{};
  params.rows = static_cast<uint64_t>(rows);
  params.width = static_cast<uint32_t>(width);
  params.start_bin = static_cast<uint32_t>(start_bin);
  params.end_bin = static_cast<uint32_t>(std::min(end_bin, width));
  params.scale = scale;
  id<MTLBuffer> buf = mtlBufferOf(cplx_contig);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:buf offset:0 atIndex:0];
      [encoder setBytes:&params length:sizeof(params) atIndex:1];
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(width),
                        static_cast<NSUInteger>(rows), 1);
    }
  });
}

// ---------------------------------------------------------------------------
// MPSGraph GPU FFT Cache & Engine (macOS 14+ native Metal GPU FFT)
// ---------------------------------------------------------------------------

enum class FFTKind : uint8_t { C2C = 0, R2C = 1, C2R = 2 };

MPSDataType fft_mps_data_type(DType dt) {
  switch (dt) {
    case DType::Float32:      return MPSDataTypeFloat32;
    case DType::Float16:      return MPSDataTypeFloat16;
    case DType::ComplexFloat: return MPSDataTypeComplexFloat32;
    case DType::ComplexHalf:  return MPSDataTypeComplexFloat16;
    default:
      TP_THROW(NotImplementedError,
               "MPS FFT supports float32, float16, complex64, and complex32; got ",
               toString(dt));
  }
}

MPSGraphFFTScalingMode fft_scaling_mode(int64_t normalization) {
  switch (normalization) {
    case 0: return MPSGraphFFTScalingModeNone;
    case 1: return MPSGraphFFTScalingModeUnitary;
    case 2: return MPSGraphFFTScalingModeSize;
    default:
      TP_THROW(RuntimeError, "Unsupported FFT normalization type ",
               normalization);
  }
}

int64_t norm_from_string_fft(const std::string& norm, bool forward) {
  if (norm == "backward") return forward ? 0 : 2;
  if (norm == "forward")  return forward ? 2 : 0;
  if (norm == "ortho")    return 1;
  TP_THROW(RuntimeError, "Invalid normalization mode: \"", norm, "\"");
}

struct FFTGraphEntry {
  MPSGraph* graph = nil;
  MPSGraphTensor* input = nil;
  MPSGraphTensor* output = nil;
  MPSShape* in_shape = nil;
  MPSShape* out_shape = nil;
};

struct FFTGraphCache {
  std::unordered_map<std::string, FFTGraphEntry> map;
  ~FFTGraphCache() { clear(); }
  void clear() {
    for (auto& kv : map) {
      [kv.second.graph release];
      [kv.second.input release];
      [kv.second.output release];
      [kv.second.in_shape release];
      [kv.second.out_shape release];
    }
    map.clear();
  }
  void maybe_evict() {
    if (map.size() >= 256) {
      clear();
    }
  }
};

NSArray<NSNumber*>* vec_to_nsarray(const std::vector<int64_t>& v) {
  NSMutableArray<NSNumber*>* arr =
      [NSMutableArray arrayWithCapacity:v.size()];
  for (int64_t x : v) {
    [arr addObject:@(x)];
  }
  return arr;
}

// Executes a single MPSGraph FFT over <= 4 unique axes (handles axes outside
// the trailing 4 dims via in-graph transpose + inverse transpose).
void run_mpsgraph_fft_4d(FFTKind kind, const Tensor& in_contig,
                         const std::vector<int64_t>& dims,
                         int64_t normalization, bool forward,
                         bool onesided, int64_t last_dim_size,
                         Tensor& out_contig) {
  TP_CHECK(dims.size() >= 1 && dims.size() <= 4,
           "MPSGraph FFT pass expects 1 to 4 transform dimensions");
  const auto in_sizes = shape_vec(in_contig);
  const auto out_sizes = shape_vec(out_contig);
  const int64_t ndim = static_cast<int64_t>(in_sizes.size());

  std::string key = "fft|" + std::to_string(static_cast<int>(kind)) + "|" +
                    shapeKey(in_sizes) + "|" + shapeKey(out_sizes) + "|" +
                    dtypeKey(in_contig.dtype()) + "|" +
                    dtypeKey(out_contig.dtype()) + "|" +
                    shapeKey(dims) + "|" + std::to_string(normalization) + "|" +
                    (forward ? "1" : "0") + "|" + (onesided ? "1" : "0") + "|" +
                    std::to_string(last_dim_size);

  thread_local FFTGraphCache cache;

  @autoreleasepool {
    cache.maybe_evict();
    auto it = cache.map.find(key);
    if (it == cache.map.end()) {
      MPSShape* inShape = getMPSShape(in_sizes);
      MPSShape* outShape = getMPSShape(out_sizes);
      const MPSDataType in_dt = fft_mps_data_type(in_contig.dtype());

      MPSGraph* graph = [[MPSGraph alloc] init];
      MPSGraphTensor* inputT = [graph placeholderWithShape:inShape
                                                  dataType:in_dt
                                                      name:@"fft_in"];

      // MPSGraph FFT requires transform axes to lie within the trailing 4 dims.
      bool needs_transpose = false;
      for (int64_t d : dims) {
        if (d < ndim - 4) {
          needs_transpose = true;
          break;
        }
      }

      NSArray<NSNumber*>* axes = nil;
      NSArray<NSNumber*>* inv_perm = nil;
      MPSGraphTensor* fftIn = inputT;
      if (!needs_transpose) {
        axes = vec_to_nsarray(dims);
      } else {
        std::vector<bool> is_xform(static_cast<size_t>(ndim), false);
        for (int64_t d : dims) is_xform[static_cast<size_t>(d)] = true;
        std::vector<int64_t> perm;
        perm.reserve(static_cast<size_t>(ndim));
        for (int64_t i = 0; i < ndim; ++i) {
          if (!is_xform[static_cast<size_t>(i)]) perm.push_back(i);
        }
        for (int64_t d : dims) perm.push_back(d);
        std::vector<int64_t> inv(static_cast<size_t>(ndim));
        for (int64_t i = 0; i < ndim; ++i) {
          inv[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;
        }
        std::vector<int64_t> remapped;
        remapped.reserve(dims.size());
        for (int64_t i = ndim - static_cast<int64_t>(dims.size()); i < ndim; ++i) {
          remapped.push_back(i);
        }
        fftIn = [graph transposeTensor:inputT
                           permutation:vec_to_nsarray(perm)
                                  name:nil];
        axes = vec_to_nsarray(remapped);
        inv_perm = vec_to_nsarray(inv);
      }

      MPSGraphFFTDescriptor* desc = [MPSGraphFFTDescriptor descriptor];
      desc.scalingMode = fft_scaling_mode(normalization);
      MPSGraphTensor* fftOut = nil;
      if (kind == FFTKind::C2C) {
        desc.inverse = forward ? NO : YES;
        fftOut = [graph fastFourierTransformWithTensor:fftIn
                                                  axes:axes
                                            descriptor:desc
                                                  name:nil];
      } else if (kind == FFTKind::R2C) {
        desc.inverse = NO;
        if (onesided) {
          fftOut = [graph realToHermiteanFFTWithTensor:fftIn
                                                  axes:axes
                                            descriptor:desc
                                                  name:nil];
        } else {
          const MPSDataType c_dt = (in_dt == MPSDataTypeFloat16)
              ? MPSDataTypeComplexFloat16
              : MPSDataTypeComplexFloat32;
          MPSGraphTensor* cT = [graph castTensor:fftIn toType:c_dt name:nil];
          fftOut = [graph fastFourierTransformWithTensor:cT
                                                    axes:axes
                                              descriptor:desc
                                                    name:nil];
        }
      } else {
        desc.inverse = YES;
        desc.roundToOddHermitean = ((last_dim_size % 2) == 1) ? YES : NO;
        fftOut = [graph HermiteanToRealFFTWithTensor:fftIn
                                                axes:axes
                                          descriptor:desc
                                                name:nil];
      }

      MPSGraphTensor* finalOut = needs_transpose
          ? [graph transposeTensor:fftOut permutation:inv_perm name:nil]
          : fftOut;

      FFTGraphEntry entry;
      entry.graph = graph;
      entry.input = [inputT retain];
      entry.output = [finalOut retain];
      entry.in_shape = [inShape retain];
      entry.out_shape = [outShape retain];
      it = cache.map.emplace(std::move(key), entry).first;
    }

    const FFTGraphEntry& entry = it->second;
    const MPSDataType in_dt = fft_mps_data_type(in_contig.dtype());
    const MPSDataType out_dt = fft_mps_data_type(out_contig.dtype());
    MPSGraphTensorData* inData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(in_contig)
                                                 shape:entry.in_shape
                                              dataType:in_dt] autorelease];
    MPSGraphTensorData* outData =
        [[[MPSGraphTensorData alloc] initWithMTLBuffer:mtlBufferOf(out_contig)
                                                 shape:entry.out_shape
                                              dataType:out_dt] autorelease];
    NSDictionary* feeds = @{entry.input : inData};
    NSDictionary* results = @{entry.output : outData};
    getCurrentMPSStream()->executeMPSGraph(entry.graph, feeds, results,
                                           SyncType::COMMIT_ADAPTIVE);
  }
}

std::vector<int64_t> wrap_unique_fft_dims(const Tensor& self,
                                          const std::vector<int64_t>& dims) {
  const int64_t ndim = self.dim();
  std::vector<int64_t> out;
  out.reserve(dims.size());
  for (int64_t d : dims) {
    int64_t w = wrap_dim_checked(d, ndim);
    TP_CHECK(std::find(out.begin(), out.end(), w) == out.end(),
             "FFT dims must be unique");
    out.push_back(w);
  }
  return out;
}

// GPU-native resize along a single dimension (zero-pad or narrow).
Tensor resize_fft_dim_mps(const Tensor& x, int64_t dim, int64_t target) {
  const int64_t have = x.size(dim);
  if (have == target) {
    return materialize_spectral(x);
  }
  TP_CHECK(target > 0, "Invalid number of data points (", target, ") specified");
  if (have > target) {
    return materialize_spectral(x.narrow(dim, 0, target));
  }
  std::vector<int64_t> out_shape = shape_vec(x);
  out_shape[static_cast<size_t>(dim)] = target;
  Tensor out = zeros_mps_gpu(out_shape, x.dtype(), x.device());
  copy_gpu_slice(out.narrow(dim, 0, have), materialize_spectral(x));
  return out;
}

// GPU-native resize along two distinct dimensions.
Tensor resize_fft_2d_mps(const Tensor& x, int64_t d0, int64_t d1,
                         int64_t s0, int64_t s1) {
  Tensor t = resize_fft_dim_mps(x, d0, s0);
  return resize_fft_dim_mps(t, d1, s1);
}

Tensor promote_to_complex_fft_mps(const Tensor& self) {
  if (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexHalf) {
    return materialize_spectral(self);
  }
  if (self.dtype() == DType::Float32 || self.dtype() == DType::Float16) {
    return dispatch_real_to_complex_mps(self);
  }
  if (self.dtype() == DType::BFloat16 || isIntegralType(self.dtype(), true)) {
    return dispatch_real_to_complex_mps(self.to(DType::Float32));
  }
  TP_THROW(NotImplementedError,
           "MPS FFT does not support dtype ", toString(self.dtype()));
}

Tensor promote_to_real_fft_mps(const Tensor& self) {
  TP_CHECK_TYPE(!isComplexType(self.dtype()),
                "Real FFT expects a real input tensor, got ",
                toString(self.dtype()));
  if (self.dtype() == DType::Float32 || self.dtype() == DType::Float16) {
    return materializeForGraph(self);
  }
  if (self.dtype() == DType::BFloat16 || isIntegralType(self.dtype(), true)) {
    return materializeForGraph(self.to(DType::Float32));
  }
  TP_THROW(NotImplementedError,
           "MPS real FFT does not support dtype ", toString(self.dtype()));
}

// Forward declarations for recursive/shared use.
Tensor _fft_c2c_mps(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, bool forward);
Tensor _fft_r2c_mps(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, bool onesided);
Tensor _fft_c2r_mps(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, int64_t last_dim_size);

} // namespace

// ---------------------------------------------------------------------------
// Complex Views, Predicates & Factories
// ---------------------------------------------------------------------------

Tensor view_as_real_mps(const Tensor& self) {
  TP_CHECK(self.defined(), "view_as_real: input must be defined");
  TP_CHECK(isComplexType(self.dtype()),
           "view_as_real is only supported for complex tensors, got ",
           toString(self.dtype()));
  TP_CHECK(!self.is_conj(),
           "view_as_real does not work on unresolved conjugated tensors; "
           "call resolve_conj() first.");

  std::vector<int64_t> sizes = shape_vec(self);
  std::vector<int64_t> strides = self.strides();
  for (auto& s : strides) {
    if (mul2_overflows(s)) {
      TP_THROW(RuntimeError, "view_as_real: stride overflow");
    }
    s *= 2;
  }
  sizes.push_back(2);
  strides.push_back(1);
  const size_t offset = self.unsafeGetTensorImpl()->storage_offset();
  if (offset > std::numeric_limits<size_t>::max() / 2) {
    TP_THROW(RuntimeError, "view_as_real: storage offset overflow");
  }
  Tensor result(self.unsafeGetTensorImpl()->storage(), sizes, strides,
                toRealValueType(self.dtype()), offset * 2);
  result.unsafeGetTensorImpl()->set_is_view(true);
  result.unsafeGetTensorImpl()->share_version_counter(
      *self.unsafeGetTensorImpl());
  return result;
}

Tensor view_as_complex_mps(const Tensor& self) {
  TP_CHECK(self.defined(), "view_as_complex: input must be defined");
  TP_CHECK(self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16 ||
               self.dtype() == DType::Float32 || self.dtype() == DType::Float64,
           "view_as_complex is only supported for half, bfloat16, float, and "
           "double tensors, got ", toString(self.dtype()));
  TP_CHECK(self.dim() > 0 && self.size(self.dim() - 1) == 2,
           "view_as_complex: input tensor must have a last dimension of size 2");
  TP_CHECK(self.stride(self.dim() - 1) == 1,
           "view_as_complex: last dimension must have stride 1");
  for (int64_t d = 0; d + 1 < self.dim(); ++d) {
    if (self.size(d) != 1 && (self.stride(d) & 1) != 0) {
      TP_THROW(RuntimeError,
               "view_as_complex: strides of all dimensions except the last "
               "must be divisible by 2");
    }
  }
  const size_t offset = self.unsafeGetTensorImpl()->storage_offset();
  TP_CHECK((offset & 1) == 0,
           "view_as_complex: storage offset must be divisible by 2");

  std::vector<int64_t> sizes = shape_vec(self);
  std::vector<int64_t> strides = self.strides();
  sizes.pop_back();
  strides.pop_back();
  for (auto& s : strides) {
    s /= 2;
  }
  Tensor result(self.unsafeGetTensorImpl()->storage(), sizes, strides,
                toComplexType(self.dtype()), offset / 2);
  result.unsafeGetTensorImpl()->set_is_view(true);
  result.unsafeGetTensorImpl()->share_version_counter(
      *self.unsafeGetTensorImpl());
  return result;
}

bool is_complex_mps(const Tensor& self) {
  TP_CHECK(self.defined(), "is_complex: input must be defined");
  return isComplexType(self.dtype());
}

Tensor isreal_mps(const Tensor& self) {
  if (!isComplexType(self.dtype())) {
    return ops::ones(shape_vec(self), DType::Bool, self.device());
  }
  Tensor src = materialize_spectral(self);
  Tensor out = Tensor::empty(shape_vec(src), DType::Bool, src.device());
  const uint64_t n = static_cast<uint64_t>(out.numel());
  if (n == 0) {
    return out;
  }
  MTLComputePipelineState_t pso = get_spectral_pso(
      "complex_isreal_" + real_component_suffix(src.dtype()));
  id<MTLBuffer> src_buf = mtlBufferOf(src);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:src_buf offset:0 atIndex:0];
      [encoder setBuffer:out_buf offset:0 atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor real_mps(const Tensor& self) {
  if (!isComplexType(self.dtype())) {
    if (self.requires_grad()) {
      return Tensor(make_intrusive<TensorImpl>(*self.unsafeGetTensorImpl()));
    }
    return self;
  }
  return complex_component_view_mps(self, 0, "real");
}

Tensor imag_mps(const Tensor& self) {
  if (!isComplexType(self.dtype())) {
    return ops::zeros(shape_vec(self), self.dtype(), self.device());
  }
  if (!self.is_conj() && self.numel() > 0) {
    return complex_component_view_mps(self, 1, "imag");
  }
  Tensor out = Tensor::empty(shape_vec(self), toRealValueType(self.dtype()),
                             self.device());
  const uint64_t n = static_cast<uint64_t>(out.numel());
  if (n == 0) {
    return out;
  }
  auto raw_impl = make_intrusive<TensorImpl>(*self.unsafeGetTensorImpl());
  const uint32_t negate = self.is_conj() ? 1u : 0u;
  raw_impl->set_conj(false);
  Tensor src = materialize_spectral(Tensor(std::move(raw_impl)));
  MTLComputePipelineState_t pso = get_spectral_pso(
      "complex_extract_imag_" + real_component_suffix(src.dtype()));
  id<MTLBuffer> src_buf = mtlBufferOf(src);
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:src_buf offset:0 atIndex:0];
      [encoder setBuffer:out_buf offset:0 atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      [encoder setBytes:&negate length:sizeof(negate) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor complex_mps(const Tensor& real_t, const Tensor& imag_t) {
  TP_CHECK(real_t.device().is_mps() && imag_t.device().is_mps(),
           "complex: inputs must be on the MPS device");
  TP_CHECK_NOT_IMPLEMENTED(
      is_mps_complex_real_dtype(real_t.dtype()) &&
          is_mps_complex_real_dtype(imag_t.dtype()),
      "complex on MPS expects float32, float16, or bfloat16 inputs");
  TP_CHECK(real_t.dtype() == imag_t.dtype(),
           "complex expects inputs with the same dtype");

  const auto out_shape = broadcast_shapes(shape_vec(real_t), shape_vec(imag_t));
  const DType cdt = toComplexType(real_t.dtype());
  Tensor out = Tensor::empty(out_shape, cdt, real_t.device());
  const uint64_t n = static_cast<uint64_t>(out.numel());
  if (n == 0) {
    return out;
  }
  Tensor rc = materializeForGraph(real_t.expand(out_shape));
  Tensor ic = materializeForGraph(imag_t.expand(out_shape));
  MTLComputePipelineState_t pso =
      get_spectral_pso("complex_pack_" + real_component_suffix(real_t.dtype()));
  id<MTLBuffer> r_buf = mtlBufferOf(rc);
  id<MTLBuffer> i_buf = mtlBufferOf(ic);
  id<MTLBuffer> o_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:r_buf offset:0 atIndex:0];
      [encoder setBuffer:i_buf offset:0 atIndex:1];
      [encoder setBuffer:o_buf offset:0 atIndex:2];
      [encoder setBytes:&n length:sizeof(n) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor polar_mps(const Tensor& abs_t, const Tensor& angle_t) {
  TP_CHECK(abs_t.device().is_mps() && angle_t.device().is_mps(),
           "polar: inputs must be on the MPS device");
  TP_CHECK_NOT_IMPLEMENTED(
      is_mps_complex_real_dtype(abs_t.dtype()) &&
          is_mps_complex_real_dtype(angle_t.dtype()),
      "polar on MPS expects float32, float16, or bfloat16 inputs");
  TP_CHECK(abs_t.dtype() == angle_t.dtype(),
           "polar expects inputs with the same dtype");

  const auto out_shape = broadcast_shapes(shape_vec(abs_t), shape_vec(angle_t));
  const DType cdt = toComplexType(abs_t.dtype());
  Tensor out = Tensor::empty(out_shape, cdt, abs_t.device());
  const uint64_t n = static_cast<uint64_t>(out.numel());
  if (n == 0) {
    return out;
  }
  Tensor ac = materializeForGraph(abs_t.expand(out_shape));
  Tensor tc = materializeForGraph(angle_t.expand(out_shape));
  MTLComputePipelineState_t pso =
      get_spectral_pso("complex_polar_" + real_component_suffix(abs_t.dtype()));
  id<MTLBuffer> a_buf = mtlBufferOf(ac);
  id<MTLBuffer> t_buf = mtlBufferOf(tc);
  id<MTLBuffer> o_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:a_buf offset:0 atIndex:0];
      [encoder setBuffer:t_buf offset:0 atIndex:1];
      [encoder setBuffer:o_buf offset:0 atIndex:2];
      [encoder setBytes:&n length:sizeof(n) atIndex:3];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor conj_physical_mps(const Tensor& self) {
  if (!isComplexType(self.dtype())) {
    return materializeForGraph(self).clone();
  }
  if (self.is_conj()) {
    auto raw_impl = make_intrusive<TensorImpl>(*self.unsafeGetTensorImpl());
    raw_impl->set_conj(false);
    Tensor raw(std::move(raw_impl));
    Tensor r2 = materializeForGraph(raw_complex_as_real2(raw));
    Tensor cloned = Tensor::empty(shape_vec(r2), r2.dtype(), r2.device());
    cloned.copy_(r2);
    return raw_real2_as_complex(cloned);
  }
  Tensor src = materialize_spectral(self);
  Tensor out = Tensor::empty(shape_vec(src), src.dtype(), src.device());
  const uint64_t n = static_cast<uint64_t>(out.numel());
  if (n == 0) {
    return out;
  }
  MTLComputePipelineState_t pso = get_spectral_pso(
      "complex_conj_" + real_component_suffix(src.dtype()));
  id<MTLBuffer> s_buf = mtlBufferOf(src);
  id<MTLBuffer> o_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:s_buf offset:0 atIndex:0];
      [encoder setBuffer:o_buf offset:0 atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor& conj_physical_inplace_mps(Tensor& self) {
  if (!isComplexType(self.dtype())) {
    return self;
  }
  if (self.is_conj()) {
    self.unsafeGetTensorImpl()->set_conj(false);
    return self;
  }
  const uint64_t n = static_cast<uint64_t>(self.numel());
  if (n == 0) {
    return self;
  }
  if (self.is_contiguous() && self.storage_offset() == 0) {
    MTLComputePipelineState_t pso = get_spectral_pso(
        "complex_conj_" + real_component_suffix(self.dtype()));
    id<MTLBuffer> buf = mtlBufferOf(self);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:buf offset:0 atIndex:0];
        [encoder setBuffer:buf offset:0 atIndex:1];
        [encoder setBytes:&n length:sizeof(n) atIndex:2];
        mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
      }
    });
    return self;
  }
  Tensor conjugated = conj_physical_mps(self);
  copy_gpu_slice(self, conjugated);
  return self;
}

Tensor& conj_physical_out_mps(const Tensor& self, Tensor& out) {
  return write_out(out, conj_physical_mps(self));
}

Tensor angle_mps(const Tensor& self) {
  if (isComplexType(self.dtype())) {
    TP_CHECK_NOT_IMPLEMENTED(is_mps_complex_dtype(self.dtype()),
                             "angle on MPS does not support dtype ",
                             toString(self.dtype()));
    Tensor src = materialize_spectral(self);
    const DType rdt = toRealValueType(src.dtype());
    Tensor out = Tensor::empty(shape_vec(src), rdt, src.device());
    const uint64_t n = static_cast<uint64_t>(out.numel());
    if (n == 0) {
      return out;
    }
    MTLComputePipelineState_t pso = get_spectral_pso(
        "complex_angle_" + real_component_suffix(src.dtype()));
    id<MTLBuffer> s_buf = mtlBufferOf(src);
    id<MTLBuffer> o_buf = mtlBufferOf(out);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:pso];
        [encoder setBuffer:s_buf offset:0 atIndex:0];
        [encoder setBuffer:o_buf offset:0 atIndex:1];
        [encoder setBytes:&n length:sizeof(n) atIndex:2];
        mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
      }
    });
    return out;
  }
  const DType out_dt = isFloatingType(self.dtype()) ? self.dtype() : DType::Float32;
  Tensor src = materializeForGraph(self.dtype() == out_dt ? self : self.to(out_dt));
  Tensor out = Tensor::empty(shape_vec(src), out_dt, src.device());
  const uint64_t n = static_cast<uint64_t>(out.numel());
  if (n == 0) {
    return out;
  }
  MTLComputePipelineState_t pso =
      get_spectral_pso("real_angle_" + real_component_suffix(out_dt));
  id<MTLBuffer> s_buf = mtlBufferOf(src);
  id<MTLBuffer> o_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:s_buf offset:0 atIndex:0];
      [encoder setBuffer:o_buf offset:0 atIndex:1];
      [encoder setBytes:&n length:sizeof(n) atIndex:2];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor& angle_out_mps(const Tensor& self, Tensor& out) {
  return write_out(out, angle_mps(self));
}

// ---------------------------------------------------------------------------
// Primitive GPU FFT Kernels: _fft_c2c, _fft_r2c, _fft_c2r (+ .out)
// ---------------------------------------------------------------------------

namespace {

Tensor _fft_c2c_mps(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, bool forward) {
  TP_CHECK(self.device().is_mps(), "_fft_c2c: input must be on MPS");
  TP_CHECK(self.dtype() == DType::ComplexFloat ||
               self.dtype() == DType::ComplexHalf,
           "_fft_c2c on MPS supports complex64 and complex32, got ",
           toString(self.dtype()));
  if (dim.empty()) {
    Tensor src = materialize_spectral(self);
    Tensor out = Tensor::empty(shape_vec(src), src.dtype(), src.device());
    if (out.numel() > 0) copy_gpu_slice(out, src);
    return out;
  }
  const auto dims = wrap_unique_fft_dims(self, dim);
  Tensor cur = materialize_spectral(self);
  if (cur.numel() == 0) {
    return Tensor::empty(shape_vec(cur), cur.dtype(), cur.device());
  }

  // Filter out trivial size-1 axes (identity under any normalization).
  std::vector<int64_t> active_dims;
  active_dims.reserve(dims.size());
  for (int64_t d : dims) {
    if (cur.size(d) > 1) active_dims.push_back(d);
  }
  if (active_dims.empty()) {
    Tensor out = Tensor::empty(shape_vec(cur), cur.dtype(), cur.device());
    copy_gpu_slice(out, cur);
    return out;
  }

  // Chunk into passes of <= 4 axes (MPSGraph FFT hardware limit per call).
  for (size_t off = 0; off < active_dims.size(); off += 4) {
    const size_t end = std::min(off + 4, active_dims.size());
    std::vector<int64_t> chunk(active_dims.begin() + static_cast<ptrdiff_t>(off),
                               active_dims.begin() + static_cast<ptrdiff_t>(end));
    Tensor next = Tensor::empty(shape_vec(cur), cur.dtype(), cur.device());
    run_mpsgraph_fft_4d(FFTKind::C2C, cur, chunk, normalization, forward,
                        /*onesided=*/false, /*last_dim_size=*/0, next);
    cur = std::move(next);
  }
  return cur;
}

Tensor _fft_r2c_mps(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, bool onesided) {
  TP_CHECK(self.device().is_mps(), "_fft_r2c: input must be on MPS");
  TP_CHECK_TYPE(isFloatingType(self.dtype()),
                "_fft_r2c: expected floating-point dtype, got ",
                toString(self.dtype()));
  TP_CHECK_NOT_IMPLEMENTED(
      self.dtype() == DType::Float32 || self.dtype() == DType::Float16,
      "_fft_r2c on MPS supports float32 and float16, got ",
      toString(self.dtype()));
  TP_CHECK(!dim.empty(), "_fft_r2c must transform at least one dimension");

  const auto dims = wrap_unique_fft_dims(self, dim);
  Tensor src = materializeForGraph(self);
  const DType out_dt = toComplexType(src.dtype());
  std::vector<int64_t> out_shape = shape_vec(src);
  if (onesided) {
    out_shape[static_cast<size_t>(dims.back())] =
        src.size(dims.back()) / 2 + 1;
  }
  if (src.numel() == 0) {
    return Tensor::empty(out_shape, out_dt, src.device());
  }

  if (!onesided) {
    Tensor csrc = dispatch_real_to_complex_mps(src);
    return _fft_c2c_mps(csrc, dims, normalization, /*forward=*/true);
  }

  // Strip trivial size-1 leading axes (identity under any normalization).
  std::vector<int64_t> active_dims;
  active_dims.reserve(dims.size());
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    if (src.size(dims[i]) > 1) active_dims.push_back(dims[i]);
  }
  const int64_t last_d = dims.back();
  if (src.size(last_d) == 1) {
    Tensor csrc = dispatch_real_to_complex_mps(src);
    if (active_dims.empty()) {
      return csrc;
    }
    return _fft_c2c_mps(csrc, active_dims, normalization, /*forward=*/true);
  }
  active_dims.push_back(last_d);

  if (active_dims.size() <= 4) {
    Tensor out = Tensor::empty(out_shape, out_dt, src.device());
    run_mpsgraph_fft_4d(FFTKind::R2C, src, active_dims, normalization,
                        /*forward=*/true, /*onesided=*/true,
                        /*last_dim_size=*/0, out);
    return out;
  }

  // > 4 dims: run R2C on trailing 4 dims, then C2C on remaining leading dims.
  std::vector<int64_t> tail(active_dims.end() - 4, active_dims.end());
  std::vector<int64_t> head(active_dims.begin(), active_dims.end() - 4);
  Tensor mid = Tensor::empty(out_shape, out_dt, src.device());
  run_mpsgraph_fft_4d(FFTKind::R2C, src, tail, normalization, /*forward=*/true,
                      /*onesided=*/true, /*last_dim_size=*/0, mid);
  return _fft_c2c_mps(mid, head, normalization, /*forward=*/true);
}

Tensor _fft_c2r_mps(const Tensor& self, const std::vector<int64_t>& dim,
                    int64_t normalization, int64_t last_dim_size) {
  TP_CHECK(self.device().is_mps(), "_fft_c2r: input must be on MPS");
  TP_CHECK(self.dtype() == DType::ComplexFloat ||
               self.dtype() == DType::ComplexHalf,
           "_fft_c2r on MPS supports complex64 and complex32, got ",
           toString(self.dtype()));
  TP_CHECK(!dim.empty(), "_fft_c2r must transform at least one dimension");
  TP_CHECK(last_dim_size >= 1,
           "Invalid number of data points (", last_dim_size, ") specified");

  const auto dims = wrap_unique_fft_dims(self, dim);
  const int64_t last_dim = dims.back();
  const int64_t need_bins = last_dim_size / 2 + 1;
  TP_CHECK(self.size(last_dim) >= need_bins,
           "_fft_c2r expects at least ", need_bins, " values along dimension ",
           last_dim, " for a signal of length ", last_dim_size, ", got ",
           self.size(last_dim));

  Tensor cur = (self.size(last_dim) == need_bins)
      ? materialize_spectral(self)
      : materialize_spectral(self.narrow(last_dim, 0, need_bins));

  const DType out_dt = toRealValueType(cur.dtype());
  std::vector<int64_t> out_shape = shape_vec(cur);
  out_shape[static_cast<size_t>(last_dim)] = last_dim_size;
  if (cur.numel() == 0) {
    return Tensor::empty(out_shape, out_dt, cur.device());
  }

  // Strip trivial size-1 leading axes so MPSGraph never sees length-1 axes.
  std::vector<int64_t> active_dims;
  active_dims.reserve(dims.size());
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    if (cur.size(dims[i]) > 1) active_dims.push_back(dims[i]);
  }
  if (last_dim_size == 1) {
    if (!active_dims.empty()) {
      cur = _fft_c2c_mps(cur, active_dims, normalization, /*forward=*/false);
    }
    return dispatch_extract_real_mps(cur);
  }
  active_dims.push_back(last_dim);

  // If > 4 dims, run leading dims with C2C first, then trailing 4 with C2R.
  std::vector<int64_t> active_tail = active_dims;
  if (active_dims.size() > 4) {
    std::vector<int64_t> head(active_dims.begin(), active_dims.end() - 4);
    cur = _fft_c2c_mps(cur, head, normalization, /*forward=*/false);
    active_tail.assign(active_dims.end() - 4, active_dims.end());
  }

  Tensor out = Tensor::empty(out_shape, out_dt, cur.device());
  run_mpsgraph_fft_4d(FFTKind::C2R, cur, active_tail, normalization,
                      /*forward=*/false, /*onesided=*/true, last_dim_size, out);
  return out;
}

} // namespace

Tensor& _fft_c2c_out_mps(const Tensor& self, const std::vector<int64_t>& dim,
                         int64_t normalization, bool forward, Tensor& out) {
  return write_out(out, _fft_c2c_mps(self, dim, normalization, forward));
}

Tensor& _fft_r2c_out_mps(const Tensor& self, const std::vector<int64_t>& dim,
                         int64_t normalization, bool onesided, Tensor& out) {
  return write_out(out, _fft_r2c_mps(self, dim, normalization, onesided));
}

Tensor& _fft_c2r_out_mps(const Tensor& self, const std::vector<int64_t>& dim,
                         int64_t normalization, int64_t last_dim_size,
                         Tensor& out) {
  return write_out(out, _fft_c2r_mps(self, dim, normalization, last_dim_size));
}

// ---------------------------------------------------------------------------
// 1D FFT Forward & Backward: fft_fft, fft_ifft, fft_rfft, fft_irfft (+ bwd)
// ---------------------------------------------------------------------------

Tensor fft_fft_mps(const Tensor& self, int64_t n, int64_t dim,
                   const std::string& norm) {
  TP_CHECK(self.dim() >= 1, "fft expects at least 1 dimension");
  Tensor x = promote_to_complex_fft_mps(self);
  dim = wrap_dim_checked(dim, x.dim());
  const int64_t n_eff = (n > 0) ? n : x.size(dim);
  TP_CHECK(n == -1 || n >= 1, "Invalid number of data points (", n, ") specified");
  TP_CHECK(n_eff >= 1, "Invalid number of data points (", n_eff, ") specified");
  if (n_eff != x.size(dim)) {
    x = resize_fft_dim_mps(x, dim, n_eff);
  }
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/true);
  return _fft_c2c_mps(x, {dim}, mode, /*forward=*/true);
}

Tensor fft_ifft_mps(const Tensor& self, int64_t n, int64_t dim,
                    const std::string& norm) {
  TP_CHECK(self.dim() >= 1, "ifft expects at least 1 dimension");
  Tensor x = promote_to_complex_fft_mps(self);
  dim = wrap_dim_checked(dim, x.dim());
  const int64_t n_eff = (n > 0) ? n : x.size(dim);
  TP_CHECK(n == -1 || n >= 1, "Invalid number of data points (", n, ") specified");
  TP_CHECK(n_eff >= 1, "Invalid number of data points (", n_eff, ") specified");
  if (n_eff != x.size(dim)) {
    x = resize_fft_dim_mps(x, dim, n_eff);
  }
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/false);
  return _fft_c2c_mps(x, {dim}, mode, /*forward=*/false);
}

Tensor fft_rfft_mps(const Tensor& self, int64_t n, int64_t dim,
                    const std::string& norm) {
  TP_CHECK(self.dim() >= 1, "rfft expects at least 1 dimension");
  Tensor x = promote_to_real_fft_mps(self);
  dim = wrap_dim_checked(dim, x.dim());
  const int64_t n_eff = (n > 0) ? n : x.size(dim);
  TP_CHECK(n == -1 || n >= 1, "Invalid number of data points (", n, ") specified");
  TP_CHECK(n_eff >= 1, "Invalid number of data points (", n_eff, ") specified");
  if (n_eff != x.size(dim)) {
    x = resize_fft_dim_mps(x, dim, n_eff);
  }
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/true);
  return _fft_r2c_mps(x, {dim}, mode, /*onesided=*/true);
}

Tensor fft_irfft_mps(const Tensor& self, int64_t n, int64_t dim,
                     const std::string& norm) {
  TP_CHECK(self.dim() >= 1, "irfft expects at least 1 dimension");
  Tensor x = promote_to_complex_fft_mps(self);
  dim = wrap_dim_checked(dim, x.dim());
  const int64_t n_eff = (n > 0) ? n : 2 * (x.size(dim) - 1);
  TP_CHECK(n == -1 || n >= 1, "Invalid number of data points (", n, ") specified");
  TP_CHECK(n_eff >= 1, "Invalid number of data points (", n_eff, ") specified");
  const int64_t half_bins = n_eff / 2 + 1;
  if (x.size(dim) != half_bins) {
    x = resize_fft_dim_mps(x, dim, half_bins);
  }
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/false);
  return _fft_c2r_mps(x, {dim}, mode, n_eff);
}

Tensor fft_fft_backward_mps(const Tensor& grad_output, const Tensor& self,
                            int64_t dim, const std::string& norm) {
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/true);
  Tensor g = _fft_c2c_mps(promote_to_complex_fft_mps(grad_output), {dim}, mode,
                          /*forward=*/false);
  g = resize_fft_dim_mps(g, dim, self.size(dim));
  return isComplexType(self.dtype()) ? g : dispatch_extract_real_mps(g);
}

Tensor fft_ifft_backward_mps(const Tensor& grad_output, const Tensor& self,
                             int64_t dim, const std::string& norm) {
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/false);
  Tensor g = _fft_c2c_mps(promote_to_complex_fft_mps(grad_output), {dim}, mode,
                          /*forward=*/true);
  g = resize_fft_dim_mps(g, dim, self.size(dim));
  return isComplexType(self.dtype()) ? g : dispatch_extract_real_mps(g);
}

Tensor fft_rfft_backward_mps(const Tensor& grad_output, const Tensor& self,
                             int64_t dim, const std::string& norm, int64_t n) {
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/true);
  const int64_t input_len = self.size(dim);
  const int64_t signal_len = (n > 0) ? n : input_len;
  Tensor g_full = resize_fft_dim_mps(promote_to_complex_fft_mps(grad_output),
                                     dim, signal_len);
  Tensor t = _fft_c2c_mps(g_full, {dim}, mode, /*forward=*/false);
  Tensor r = dispatch_extract_real_mps(t);
  return resize_fft_dim_mps(r, dim, input_len);
}

Tensor fft_irfft_backward_mps(const Tensor& grad_output, const Tensor& self,
                              int64_t dim, const std::string& norm) {
  dim = wrap_dim_checked(dim, self.dim());
  const int64_t mode = norm_from_string_fft(norm, /*forward=*/false);
  Tensor g = promote_to_real_fft_mps(grad_output);
  const int64_t signal_len = g.size(dim);
  Tensor t = _fft_r2c_mps(g, {dim}, mode, /*onesided=*/true);
  const int64_t got_bins = t.size(dim);
  const int64_t double_len = signal_len - got_bins;
  if (double_len > 0) {
    // Move `dim` to last if needed so `fft_scale_bins_kernel` scales interior bins.
    if (dim == t.dim() - 1) {
      t = materialize_spectral(t);
      dispatch_fft_scale_bins_inplace(t, 1, 1 + double_len, 2.0f);
    } else {
      std::vector<int64_t> perm;
      for (int64_t i = 0; i < t.dim(); ++i) {
        if (i != dim) perm.push_back(i);
      }
      perm.push_back(dim);
      std::vector<int64_t> inv(static_cast<size_t>(t.dim()));
      for (int64_t i = 0; i < t.dim(); ++i) {
        inv[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;
      }
      Tensor moved = materialize_spectral(t.permute(perm));
      dispatch_fft_scale_bins_inplace(moved, 1, 1 + double_len, 2.0f);
      t = materialize_spectral(moved.permute(inv));
    }
  }
  return resize_fft_dim_mps(t, dim, self.size(dim));
}

// ---------------------------------------------------------------------------
// 2D FFT Forward & Backward: fft_fft2, fft_ifft2, fft_rfft2, fft_irfft2 (+ bwd)
// ---------------------------------------------------------------------------

namespace {

struct FFT2Plan {
  int64_t d0;
  int64_t d1;
  int64_t s0;
  int64_t s1;
};

FFT2Plan canonicalize_fft2_mps(const Tensor& self,
                               const std::optional<std::vector<int64_t>>& s,
                               const std::vector<int64_t>& dim,
                               bool inverse_real) {
  TP_CHECK(self.dim() >= 2, "FFT2 expects an input with at least 2 dimensions");
  TP_CHECK(dim.size() == 2, "FFT2 expects exactly two transform dimensions");
  const int64_t d0 = wrap_dim_checked(dim[0], self.dim());
  const int64_t d1 = wrap_dim_checked(dim[1], self.dim());
  TP_CHECK(d0 != d1, "FFT transform dimensions must be unique");
  if (s.has_value()) {
    TP_CHECK(s->size() == 2,
             "FFT2 shape and dimension arguments must have the same length");
  }
  auto resolve = [&](size_t idx, int64_t src_dim) {
    int64_t sz = s.has_value() ? (*s)[idx] : -1;
    if (sz == -1) {
      sz = (inverse_real && idx == 1) ? 2 * (self.size(src_dim) - 1)
                                      : self.size(src_dim);
    }
    TP_CHECK(sz > 0, "FFT size must be positive");
    return sz;
  };
  return {d0, d1, resolve(0, d0), resolve(1, d1)};
}

} // namespace

Tensor fft_fft2_mps(const Tensor& self,
                    const std::optional<std::vector<int64_t>>& s,
                    const std::vector<int64_t>& dim, const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, false);
  Tensor x = resize_fft_2d_mps(promote_to_complex_fft_mps(self), p.d0, p.d1,
                               p.s0, p.s1);
  return _fft_c2c_mps(x, {p.d0, p.d1}, norm_from_string_fft(norm, true), true);
}

Tensor fft_ifft2_mps(const Tensor& self,
                     const std::optional<std::vector<int64_t>>& s,
                     const std::vector<int64_t>& dim, const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, false);
  Tensor x = resize_fft_2d_mps(promote_to_complex_fft_mps(self), p.d0, p.d1,
                               p.s0, p.s1);
  return _fft_c2c_mps(x, {p.d0, p.d1}, norm_from_string_fft(norm, false), false);
}

Tensor fft_rfft2_mps(const Tensor& self,
                     const std::optional<std::vector<int64_t>>& s,
                     const std::vector<int64_t>& dim, const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, false);
  Tensor x = resize_fft_2d_mps(promote_to_real_fft_mps(self), p.d0, p.d1,
                               p.s0, p.s1);
  return _fft_r2c_mps(x, {p.d0, p.d1}, norm_from_string_fft(norm, true), true);
}

Tensor fft_irfft2_mps(const Tensor& self,
                      const std::optional<std::vector<int64_t>>& s,
                      const std::vector<int64_t>& dim,
                      const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, true);
  Tensor x = resize_fft_2d_mps(promote_to_complex_fft_mps(self), p.d0, p.d1,
                               p.s0, p.s1 / 2 + 1);
  return _fft_c2r_mps(x, {p.d0, p.d1}, norm_from_string_fft(norm, false), p.s1);
}

Tensor fft_fft2_backward_mps(const Tensor& grad_output, const Tensor& self,
                             const std::optional<std::vector<int64_t>>& s,
                             const std::vector<int64_t>& dim,
                             const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, false);
  const int64_t mode = norm_from_string_fft(norm, true);
  Tensor g = _fft_c2c_mps(promote_to_complex_fft_mps(grad_output), {p.d0, p.d1},
                          mode, /*forward=*/false);
  g = resize_fft_2d_mps(g, p.d0, p.d1, self.size(p.d0), self.size(p.d1));
  return isComplexType(self.dtype()) ? g : dispatch_extract_real_mps(g);
}

Tensor fft_ifft2_backward_mps(const Tensor& grad_output, const Tensor& self,
                              const std::optional<std::vector<int64_t>>& s,
                              const std::vector<int64_t>& dim,
                              const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, false);
  const int64_t mode = norm_from_string_fft(norm, false);
  Tensor g = _fft_c2c_mps(promote_to_complex_fft_mps(grad_output), {p.d0, p.d1},
                          mode, /*forward=*/true);
  g = resize_fft_2d_mps(g, p.d0, p.d1, self.size(p.d0), self.size(p.d1));
  return isComplexType(self.dtype()) ? g : dispatch_extract_real_mps(g);
}

Tensor fft_rfft2_backward_mps(const Tensor& grad_output, const Tensor& self,
                              const std::optional<std::vector<int64_t>>& s,
                              const std::vector<int64_t>& dim,
                              const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, false);
  const int64_t mode = norm_from_string_fft(norm, true);
  Tensor full = resize_fft_2d_mps(promote_to_complex_fft_mps(grad_output),
                                  p.d0, p.d1, p.s0, p.s1);
  Tensor t = _fft_c2c_mps(full, {p.d0, p.d1}, mode, /*forward=*/false);
  Tensor r = dispatch_extract_real_mps(t);
  return resize_fft_2d_mps(r, p.d0, p.d1, self.size(p.d0), self.size(p.d1));
}

Tensor fft_irfft2_backward_mps(const Tensor& grad_output, const Tensor& self,
                               const std::optional<std::vector<int64_t>>& s,
                               const std::vector<int64_t>& dim,
                               const std::string& norm) {
  const FFT2Plan p = canonicalize_fft2_mps(self, s, dim, true);
  const int64_t mode = norm_from_string_fft(norm, false);
  Tensor g = resize_fft_2d_mps(promote_to_real_fft_mps(grad_output), p.d0, p.d1,
                               p.s0, p.s1);
  Tensor spec = _fft_r2c_mps(g, {p.d0, p.d1}, mode, /*onesided=*/true);
  spec = resize_fft_2d_mps(spec, p.d0, p.d1, self.size(p.d0), self.size(p.d1));
  const int64_t width = spec.size(p.d1);
  const int64_t interior_end = std::min<int64_t>(width, (p.s1 + 1) / 2);
  if (interior_end > 1 && spec.numel() > 0) {
    if (p.d1 == spec.dim() - 1) {
      spec = materialize_spectral(spec);
      dispatch_fft_scale_bins_inplace(spec, 1, interior_end, 2.0f);
    } else {
      std::vector<int64_t> perm;
      for (int64_t i = 0; i < spec.dim(); ++i) {
        if (i != p.d1) perm.push_back(i);
      }
      perm.push_back(p.d1);
      std::vector<int64_t> inv(static_cast<size_t>(spec.dim()));
      for (int64_t i = 0; i < spec.dim(); ++i) {
        inv[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;
      }
      Tensor moved = materialize_spectral(spec.permute(perm));
      dispatch_fft_scale_bins_inplace(moved, 1, interior_end, 2.0f);
      spec = materialize_spectral(moved.permute(inv));
    }
  }
  return spec;
}

// ---------------------------------------------------------------------------
// Spectral Window Kernels (hann, hamming, bartlett, blackman)
// ---------------------------------------------------------------------------

namespace {

Tensor dispatch_window_mps(int64_t window_length, bool periodic, uint32_t kind,
                           double alpha, double beta,
                           std::optional<DType> dtype_opt, const char* name) {
  TP_CHECK_VALUE(window_length >= 0,
                 name, ": window_length must be non-negative");
  DType dt = dtype_opt.value_or(DType::Float32);
  if (dt == DType::Undefined) dt = DType::Float32;
  TP_CHECK_NOT_IMPLEMENTED(is_mps_complex_real_dtype(dt),
                           name, " on MPS supports float32, float16, bfloat16");
  Tensor out = Tensor::empty({window_length}, dt, Device(DeviceType::MPS, 0));
  if (window_length == 0) {
    return out;
  }
  const int64_t denom = window_length - (periodic ? 0 : 1);
  HostWindowFillParams params{};
  params.length = static_cast<uint32_t>(window_length);
  params.denom = static_cast<uint32_t>(std::max<int64_t>(denom, 1));
  params.kind = kind;
  params.pad0 = 0u;
  params.alpha = static_cast<float>(alpha);
  params.beta = static_cast<float>(beta);
  MTLComputePipelineState_t pso =
      get_spectral_pso("spectral_window_fill_" + real_component_suffix(dt));
  id<MTLBuffer> out_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:out_buf offset:0 atIndex:0];
      [encoder setBytes:&params length:sizeof(params) atIndex:1];
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(window_length));
    }
  });
  return out;
}

} // namespace

Tensor hann_window_mps(int64_t window_length, bool periodic,
                       std::optional<DType> dtype) {
  return dispatch_window_mps(window_length, periodic, 0u, 0.5, 0.5, dtype,
                             "hann_window");
}

Tensor hamming_window_mps(int64_t window_length, bool periodic, double alpha,
                          double beta, std::optional<DType> dtype) {
  return dispatch_window_mps(window_length, periodic, 1u, alpha, beta, dtype,
                             "hamming_window");
}

Tensor bartlett_window_mps(int64_t window_length, bool periodic,
                           std::optional<DType> dtype) {
  return dispatch_window_mps(window_length, periodic, 2u, 0.0, 0.0, dtype,
                             "bartlett_window");
}

Tensor blackman_window_mps(int64_t window_length, bool periodic,
                           std::optional<DType> dtype) {
  return dispatch_window_mps(window_length, periodic, 3u, 0.0, 0.0, dtype,
                             "blackman_window");
}

// ---------------------------------------------------------------------------
// STFT & iSTFT Forward and Backward (100% Native GPU Metal + MPSGraph FFT)
// ---------------------------------------------------------------------------

namespace {

Tensor build_win_full_mps(const std::optional<Tensor>& window, int64_t win_len,
                          int64_t n_fft, const Device& dev) {
  const int64_t left = (n_fft - win_len) / 2;
  Tensor win_full = ops::zeros({n_fft}, DType::Float32, dev);
  if (window.has_value() && window->defined()) {
    TP_CHECK(window->dim() == 1 && window->size(0) == win_len,
             "stft/istft: window must be 1D of length win_length");
    Tensor w = (window->dtype() == DType::Float32)
        ? materializeForGraph(*window)
        : materializeForGraph(window->to(DType::Float32));
    win_full.narrow(0, left, win_len).copy_(w);
  } else {
    Tensor ones = ops::ones({win_len}, DType::Float32, dev);
    win_full.narrow(0, left, win_len).copy_(ones);
  }
  return win_full;
}

Tensor stft_pad_gpu(const Tensor& x_2d, int64_t pad,
                    const std::string& pad_mode) {
  Tensor src = materializeForGraph(x_2d);
  const int64_t batch = src.size(0);
  const int64_t len = src.size(1);
  const int64_t out_len = len + 2 * pad;
  Tensor out = Tensor::empty({batch, out_len}, DType::Float32, src.device());
  HostSTFTPadParams params{};
  params.batch = static_cast<uint32_t>(batch);
  params.len = static_cast<uint32_t>(len);
  params.pad = static_cast<uint32_t>(pad);
  params.reflect = (pad_mode == "reflect") ? 1u : 0u;
  MTLComputePipelineState_t pso = get_spectral_pso("stft_pad_1d_float");
  id<MTLBuffer> s_buf = mtlBufferOf(src);
  id<MTLBuffer> o_buf = mtlBufferOf(out);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:s_buf offset:0 atIndex:0];
      [encoder setBuffer:o_buf offset:0 atIndex:1];
      [encoder setBytes:&params length:sizeof(params) atIndex:2];
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(out_len),
                        static_cast<NSUInteger>(batch), 1);
    }
  });
  return out;
}

Tensor stft_build_frames_gpu(const Tensor& sig_2d, const Tensor& win_full,
                             int64_t n_fft, int64_t hop, int64_t n_frames) {
  Tensor sig = materializeForGraph(sig_2d);
  Tensor win = materializeForGraph(win_full);
  const int64_t batch = sig.size(0);
  const int64_t plen = sig.size(1);
  Tensor frames =
      Tensor::empty({batch * n_frames, n_fft}, DType::Float32, sig.device());
  HostSTFTFrameParams params{};
  params.batch = static_cast<uint32_t>(batch);
  params.plen = static_cast<uint32_t>(plen);
  params.n_fft = static_cast<uint32_t>(n_fft);
  params.hop = static_cast<uint32_t>(hop);
  params.n_frames = static_cast<uint32_t>(n_frames);
  params.pad0 = 0u;
  MTLComputePipelineState_t pso = get_spectral_pso("stft_build_frames_float");
  id<MTLBuffer> s_buf = mtlBufferOf(sig);
  id<MTLBuffer> w_buf = mtlBufferOf(win);
  id<MTLBuffer> f_buf = mtlBufferOf(frames);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:s_buf offset:0 atIndex:0];
      [encoder setBuffer:w_buf offset:0 atIndex:1];
      [encoder setBuffer:f_buf offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(n_fft),
                        static_cast<NSUInteger>(batch * n_frames), 1);
    }
  });
  return frames;
}

} // namespace

Tensor stft_mps(const Tensor& self, int64_t n_fft,
                std::optional<int64_t> hop_length,
                std::optional<int64_t> win_length,
                const std::optional<Tensor>& window, bool center,
                const std::string& pad_mode, bool normalized, bool onesided,
                bool return_complex) {
  TP_CHECK(self.device().is_mps(), "stft: input must be on MPS");
  TP_CHECK(!isComplexType(self.dtype()),
           "stft: complex input not supported; use a real waveform");
  TP_CHECK(self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
               self.dtype() == DType::BFloat16,
           "stft on MPS expects a floating-point input");
  TP_CHECK(self.dim() >= 1 && self.dim() <= 2,
           "stft: expected 1D or 2D input");
  TP_CHECK(pad_mode == "constant" || pad_mode == "reflect",
           "stft: unsupported pad_mode");

  const int64_t hop = hop_length.value_or(n_fft >> 2);
  const int64_t win = win_length.value_or(n_fft);
  TP_CHECK(hop > 0, "stft: expected hop_length > 0");
  TP_CHECK(win > 0 && win <= n_fft,
           "stft: expected 0 < win_length <= n_fft");

  Tensor x = (self.dtype() == DType::Float32)
      ? materializeForGraph(self)
      : materializeForGraph(self.to(DType::Float32));
  const bool was_1d = (x.dim() == 1);
  if (was_1d) x = x.unsqueeze(0);
  if (center) {
    x = stft_pad_gpu(x, n_fft / 2, pad_mode);
  }
  const int64_t batch = x.size(0);
  const int64_t plen = x.size(1);
  TP_CHECK(n_fft > 0 && n_fft <= plen,
           "stft: expected 0 < n_fft <= signal length");
  const int64_t n_frames = 1 + (plen - n_fft) / hop;
  const int64_t n_freq = onesided ? (n_fft / 2 + 1) : n_fft;

  Tensor win_full = build_win_full_mps(window, win, n_fft, x.device());
  Tensor frames = stft_build_frames_gpu(x, win_full, n_fft, hop, n_frames);

  const int64_t norm_mode = normalized ? 1 : 0;
  Tensor spec = _fft_r2c_mps(frames, {1}, norm_mode, onesided);

  Tensor spec_trans = was_1d
      ? spec.reshape({n_frames, n_freq}).transpose(-2, -1)
      : spec.reshape({batch, n_frames, n_freq}).transpose(-2, -1);
  if (return_complex) {
    return spec_trans;
  }
  return materializeForGraph(view_as_real_mps(spec_trans));
}

Tensor stft_backward_mps(const Tensor& grad_output, const Tensor& self,
                         int64_t n_fft, std::optional<int64_t> hop_length,
                         std::optional<int64_t> win_length,
                         const std::optional<Tensor>& window, bool center,
                         const std::string& pad_mode, bool normalized,
                         bool onesided) {
  TP_CHECK(!isComplexType(self.dtype()), "stft_backward: expected real input");
  TP_CHECK(isComplexType(grad_output.dtype()),
           "stft_backward: expected complex grad_output");
  TP_CHECK(grad_output.dim() == self.dim() + 1,
           "stft_backward: expected grad_output rank == self.dim() + 1");
  TP_CHECK(!center || pad_mode == "constant" || pad_mode == "reflect",
           "stft_backward: unsupported pad_mode");

  const int64_t hop = hop_length.value_or(n_fft >> 2);
  const int64_t win = win_length.value_or(n_fft);
  const int64_t n_freq = onesided ? (n_fft / 2 + 1) : n_fft;
  const bool was_1d = (grad_output.dim() == 2);
  const int64_t frames = grad_output.size(-1);
  const int64_t gfreq = grad_output.size(-2);
  TP_CHECK(gfreq == n_freq, "stft_backward: frequency dim mismatch");
  const int64_t batch = was_1d ? 1 : grad_output.size(0);

  Tensor g_bf = was_1d
      ? materialize_spectral(grad_output.transpose(-2, -1))
      : materialize_spectral(grad_output.transpose(-2, -1))
            .reshape({batch * frames, n_freq});
  Tensor g_full = (n_freq < n_fft) ? resize_fft_dim_mps(g_bf, 1, n_fft) : g_bf;

  const int64_t norm_mode = normalized ? 1 : 0;
  Tensor ctime = _fft_c2c_mps(g_full, {1}, norm_mode, /*forward=*/false);
  Tensor time_frames = dispatch_extract_real_mps(ctime);

  const int64_t orig_len = self.size(self.dim() - 1);
  const int64_t pad = center ? (n_fft / 2) : 0;
  const int64_t padded_len = orig_len + 2 * pad;
  Tensor win_full = build_win_full_mps(window, win, n_fft, self.device());
  Tensor xg = Tensor::empty({batch, padded_len}, DType::Float32, self.device());

  HostSTFTFrameParams fparams{};
  fparams.batch = static_cast<uint32_t>(batch);
  fparams.plen = static_cast<uint32_t>(padded_len);
  fparams.n_fft = static_cast<uint32_t>(n_fft);
  fparams.hop = static_cast<uint32_t>(hop);
  fparams.n_frames = static_cast<uint32_t>(frames);
  fparams.pad0 = 0u;
  MTLComputePipelineState_t olap_pso =
      get_spectral_pso("stft_bwd_overlap_add_float");
  id<MTLBuffer> tf_buf = mtlBufferOf(time_frames);
  id<MTLBuffer> wf_buf = mtlBufferOf(win_full);
  id<MTLBuffer> xg_buf = mtlBufferOf(xg);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:olap_pso];
      [encoder setBuffer:tf_buf offset:0 atIndex:0];
      [encoder setBuffer:wf_buf offset:0 atIndex:1];
      [encoder setBuffer:xg_buf offset:0 atIndex:2];
      [encoder setBytes:&fparams length:sizeof(fparams) atIndex:3];
      mtl_dispatch3DJob(encoder, olap_pso, static_cast<NSUInteger>(padded_len),
                        static_cast<NSUInteger>(batch), 1);
    }
  });

  Tensor out_2d;
  if (!center) {
    out_2d = xg;
  } else {
    out_2d = ops::zeros({batch, orig_len}, DType::Float32, self.device());
    HostSTFTPadParams pparams{};
    pparams.batch = static_cast<uint32_t>(batch);
    pparams.len = static_cast<uint32_t>(orig_len);
    pparams.pad = static_cast<uint32_t>(pad);
    pparams.reflect = (pad_mode == "reflect") ? 1u : 0u;
    MTLComputePipelineState_t unpad_pso =
        get_spectral_pso("stft_unpad_scatter_float");
    id<MTLBuffer> out_buf = mtlBufferOf(out_2d);
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto encoder = stream->commandEncoder();
        [encoder setComputePipelineState:unpad_pso];
        [encoder setBuffer:xg_buf offset:0 atIndex:0];
        [encoder setBuffer:out_buf offset:0 atIndex:1];
        [encoder setBytes:&pparams length:sizeof(pparams) atIndex:2];
        mtl_dispatch3DJob(encoder, unpad_pso, static_cast<NSUInteger>(padded_len),
                          static_cast<NSUInteger>(batch), 1);
      }
    });
  }

  Tensor res = was_1d ? out_2d.reshape({orig_len}) : out_2d;
  return (self.dtype() == DType::Float32) ? res : res.to(self.dtype());
}

Tensor istft_mps(const Tensor& input, int64_t n_fft,
                 std::optional<int64_t> hop_length,
                 std::optional<int64_t> win_length,
                 const std::optional<Tensor>& window, bool center,
                 bool normalized, bool onesided, std::optional<int64_t> length,
                 bool return_complex) {
  TP_CHECK(input.device().is_mps(), "istft: input must be on MPS");
  TP_CHECK(isComplexType(input.dtype()),
           "istft requires a complex input matching stft(return_complex=True)");
  TP_CHECK(!return_complex, "istft: complex output path not supported");
  const int64_t hop = hop_length.value_or(n_fft >> 2);
  const int64_t win = win_length.value_or(n_fft);
  TP_CHECK(hop > 0 && hop <= win,
           "istft: expected 0 < hop_length <= win_length");
  TP_CHECK(win > 0 && win <= n_fft,
           "istft: expected 0 < win_length <= n_fft");

  const auto isizes = shape_vec(input);
  TP_CHECK(isizes.size() == 2 || isizes.size() == 3,
           "istft: expected a complex tensor with 2 or 3 dimensions");
  const bool was_2d = (isizes.size() == 2);
  const int64_t frames = isizes.back();
  TP_CHECK(frames > 0, "istft: input frames dimension must be positive");
  const int64_t fft_size = isizes[isizes.size() - 2];
  const int64_t batch = was_2d ? 1 : isizes[0];
  const int64_t bins = n_fft / 2 + 1;
  if (onesided) {
    TP_CHECK(fft_size == bins,
             "istft: frequency dim must equal n_fft/2+1 when onesided");
  } else {
    TP_CHECK(fft_size == n_fft,
             "istft: frequency dim must equal n_fft when onesided=False");
  }

  const int64_t expected_len = n_fft + hop * (frames - 1);
  const int64_t start = center ? (n_fft / 2) : 0;
  int64_t end = length.has_value()
      ? (start + *length)
      : (center ? (expected_len - n_fft / 2) : expected_len);
  end = std::min(end, expected_len);
  TP_CHECK(end > start, "istft: requested output length is too small");
  const int64_t out_len = end - start;

  // Transpose (batch?, fft_size, frames) -> (batch * frames, bins).
  Tensor trimmed = (fft_size == bins) ? input : input.narrow(-2, 0, bins);
  Tensor cols = was_2d
      ? materialize_spectral(trimmed.transpose(-2, -1))
      : materialize_spectral(trimmed.transpose(-2, -1))
            .reshape({batch * frames, bins});

  const int64_t norm_mode = normalized ? 1 : 2;
  Tensor time_frames = _fft_c2r_mps(cols, {1}, norm_mode, n_fft);
  Tensor win_full = build_win_full_mps(window, win, n_fft, input.device());

  Tensor out_2d = Tensor::empty({batch, out_len}, DType::Float32, input.device());
  Tensor collapsed = ops::zeros({1}, DType::Int32, input.device());

  HostISTFTOlapParams params{};
  params.batch = static_cast<uint32_t>(batch);
  params.n_frames = static_cast<uint32_t>(frames);
  params.n_fft = static_cast<uint32_t>(n_fft);
  params.hop = static_cast<uint32_t>(hop);
  params.expected_len = static_cast<uint32_t>(expected_len);
  params.start = static_cast<uint32_t>(start);
  params.out_len = static_cast<uint32_t>(out_len);
  params.pad0 = 0u;

  MTLComputePipelineState_t pso =
      get_spectral_pso("istft_overlap_add_div_float");
  id<MTLBuffer> tf_buf = mtlBufferOf(time_frames);
  id<MTLBuffer> wf_buf = mtlBufferOf(win_full);
  id<MTLBuffer> out_buf = mtlBufferOf(out_2d);
  id<MTLBuffer> flag_buf = mtlBufferOf(collapsed);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:tf_buf offset:0 atIndex:0];
      [encoder setBuffer:wf_buf offset:0 atIndex:1];
      [encoder setBuffer:out_buf offset:0 atIndex:2];
      [encoder setBuffer:flag_buf offset:0 atIndex:3];
      [encoder setBytes:&params length:sizeof(params) atIndex:4];
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(out_len),
                        static_cast<NSUInteger>(batch), 1);
    }
  });
  return was_2d ? out_2d.reshape({out_len}) : out_2d;
}

Tensor istft_backward_mps(const Tensor& grad_output, const Tensor& input,
                          int64_t n_fft, std::optional<int64_t> hop_length,
                          std::optional<int64_t> win_length,
                          const std::optional<Tensor>& window, bool center,
                          bool normalized, bool onesided,
                          std::optional<int64_t> length, bool return_complex) {
  TP_CHECK(isComplexType(input.dtype()),
           "istft_backward: expected a complex input matching istft");
  TP_CHECK(!return_complex, "istft_backward: complex output path not supported");
  TP_CHECK(!isComplexType(grad_output.dtype()),
           "istft_backward: expected real grad_output");
  const int64_t hop = hop_length.value_or(n_fft >> 2);
  const int64_t win = win_length.value_or(n_fft);
  TP_CHECK(hop > 0 && hop <= win,
           "istft_backward: expected 0 < hop_length <= win_length");
  TP_CHECK(win > 0 && win <= n_fft,
           "istft_backward: expected 0 < win_length <= n_fft");

  const auto isizes = shape_vec(input);
  TP_CHECK(isizes.size() == 2 || isizes.size() == 3,
           "istft_backward: expected 2D or 3D complex input");
  const bool was_2d = (isizes.size() == 2);
  const int64_t frames = isizes.back();
  const int64_t fft_size = isizes[isizes.size() - 2];
  const int64_t batch = was_2d ? 1 : isizes[0];
  const int64_t expected_len = n_fft + hop * (frames - 1);
  const int64_t bins = n_fft / 2 + 1;
  const int64_t start = center ? (n_fft / 2) : 0;
  int64_t end = length.has_value()
      ? (start + *length)
      : (center ? (expected_len - n_fft / 2) : expected_len);
  end = std::min(end, expected_len);
  const int64_t out_len = end - start;

  Tensor g_c = (grad_output.dtype() == DType::Float32)
      ? materializeForGraph(grad_output)
      : materializeForGraph(grad_output.to(DType::Float32));
  if (was_2d) g_c = g_c.reshape({1, out_len});

  Tensor win_full = build_win_full_mps(window, win, n_fft, input.device());
  Tensor g_y = Tensor::empty({batch, expected_len}, DType::Float32, input.device());

  HostISTFTOlapParams oparams{};
  oparams.batch = static_cast<uint32_t>(batch);
  oparams.n_frames = static_cast<uint32_t>(frames);
  oparams.n_fft = static_cast<uint32_t>(n_fft);
  oparams.hop = static_cast<uint32_t>(hop);
  oparams.expected_len = static_cast<uint32_t>(expected_len);
  oparams.start = static_cast<uint32_t>(start);
  oparams.out_len = static_cast<uint32_t>(out_len);
  oparams.pad0 = 0u;

  MTLComputePipelineState_t scatter_pso =
      get_spectral_pso("istft_bwd_env_scatter_float");
  id<MTLBuffer> g_buf = mtlBufferOf(g_c);
  id<MTLBuffer> wf_buf = mtlBufferOf(win_full);
  id<MTLBuffer> gy_buf = mtlBufferOf(g_y);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:scatter_pso];
      [encoder setBuffer:g_buf offset:0 atIndex:0];
      [encoder setBuffer:wf_buf offset:0 atIndex:1];
      [encoder setBuffer:gy_buf offset:0 atIndex:2];
      [encoder setBytes:&oparams length:sizeof(oparams) atIndex:3];
      mtl_dispatch3DJob(encoder, scatter_pso,
                        static_cast<NSUInteger>(expected_len),
                        static_cast<NSUInteger>(batch), 1);
    }
  });

  Tensor g_tf = stft_build_frames_gpu(g_y, win_full, n_fft, hop, frames);
  const int64_t norm_mode = normalized ? 1 : 2;
  Tensor spec = _fft_r2c_mps(g_tf, {1}, norm_mode, /*onesided=*/true);

  Tensor grad_in = onesided
      ? Tensor::empty(isizes, DType::ComplexFloat, input.device())
      : zeros_mps_gpu(isizes, DType::ComplexFloat, input.device());
  const int64_t nyquist_bin = (n_fft % 2 == 0) ? (bins - 1) : -1;
  HostISTFTBwdHermParams hparams{};
  hparams.batch = static_cast<uint32_t>(batch);
  hparams.fft_size = static_cast<uint32_t>(fft_size);
  hparams.frames = static_cast<uint32_t>(frames);
  hparams.bins = static_cast<uint32_t>(bins);
  hparams.nyquist_bin = static_cast<int32_t>(nyquist_bin);
  hparams.pad0 = 0u;

  MTLComputePipelineState_t herm_pso =
      get_spectral_pso("istft_bwd_hermitian_transpose_c64");
  id<MTLBuffer> sp_buf = mtlBufferOf(spec);
  id<MTLBuffer> gi_buf = mtlBufferOf(grad_in);
  const uint64_t total = static_cast<uint64_t>(batch) *
                         static_cast<uint64_t>(bins) *
                         static_cast<uint64_t>(frames);
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:herm_pso];
      [encoder setBuffer:sp_buf offset:0 atIndex:0];
      [encoder setBuffer:gi_buf offset:0 atIndex:1];
      [encoder setBytes:&hparams length:sizeof(hparams) atIndex:2];
      mtl_dispatch1DJob(encoder, herm_pso, static_cast<NSUInteger>(total));
    }
  });
  return grad_in;
}

TENSORPLAY_LIBRARY_IMPL(MPS, FFTKernels) {
  // Complex views, predicates & factories
  m.impl("view_as_real", view_as_real_mps);
  m.impl("view_as_complex", view_as_complex_mps);
  m.impl("is_complex", is_complex_mps);
  m.impl("isreal", isreal_mps);
  m.impl("real", real_mps);
  m.impl("imag", imag_mps);
  m.impl("complex", complex_mps);
  m.impl("polar", polar_mps);
  m.impl("angle", angle_mps);
  m.impl("angle.out", angle_out_mps);
  m.impl("conj_physical", conj_physical_mps);
  m.impl("conj_physical_", conj_physical_inplace_mps);
  m.impl("conj_physical.out", conj_physical_out_mps);

  // Primitive GPU FFT ops (also back all composite fftn/hfft/ihfft/shift ops)
  m.impl("_fft_c2c", _fft_c2c_mps);
  m.impl("_fft_c2c.out", _fft_c2c_out_mps);
  m.impl("_fft_r2c", _fft_r2c_mps);
  m.impl("_fft_r2c.out", _fft_r2c_out_mps);
  m.impl("_fft_c2r", _fft_c2r_mps);
  m.impl("_fft_c2r.out", _fft_c2r_out_mps);

  // 1D FFT forward & backward
  m.impl("fft_fft", fft_fft_mps);
  m.impl("fft_ifft", fft_ifft_mps);
  m.impl("fft_rfft", fft_rfft_mps);
  m.impl("fft_irfft", fft_irfft_mps);
  m.impl("fft_fft_backward", fft_fft_backward_mps);
  m.impl("fft_ifft_backward", fft_ifft_backward_mps);
  m.impl("fft_rfft_backward", fft_rfft_backward_mps);
  m.impl("fft_irfft_backward", fft_irfft_backward_mps);

  // 2D FFT forward & backward
  m.impl("fft_fft2", fft_fft2_mps);
  m.impl("fft_ifft2", fft_ifft2_mps);
  m.impl("fft_rfft2", fft_rfft2_mps);
  m.impl("fft_irfft2", fft_irfft2_mps);
  m.impl("fft_fft2_backward", fft_fft2_backward_mps);
  m.impl("fft_ifft2_backward", fft_ifft2_backward_mps);
  m.impl("fft_rfft2_backward", fft_rfft2_backward_mps);
  m.impl("fft_irfft2_backward", fft_irfft2_backward_mps);

  // Windows & STFT/iSTFT
  m.impl("hann_window", hann_window_mps);
  m.impl("hamming_window", hamming_window_mps);
  m.impl("bartlett_window", bartlett_window_mps);
  m.impl("blackman_window", blackman_window_mps);
  m.impl("stft", stft_mps);
  m.impl("stft_backward", stft_backward_mps);
  m.impl("istft", istft_mps);
  m.impl("istft_backward", istft_backward_mps);
}

} // namespace mps
} // namespace tensorplay
