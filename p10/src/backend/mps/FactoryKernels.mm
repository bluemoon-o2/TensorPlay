#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Context.h"
#include "Exception.h"
#include "Generator.h"
#include "GradMode.h"
#include "OutWrite.h"
#include "DistributionsHelper.h"
#include "DistributionDispatch.h"
#include "Quantizer.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace {

struct MpsFactoryNoGradGuard {
  bool prev;
  MpsFactoryNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~MpsFactoryNoGradGuard() {
    GradMode::set_enabled(prev);
  }
};

struct StridedFillParams {
  uint64_t base_index;
  uint64_t dst_offset;
  uint32_t chunk_numel;
  uint32_t ndim;
  uint64_t sizes[16];
  int64_t dst_strides[16];
};

bool is_metal_scalar_dtype(DType dtype) {
  switch (dtype) {
    case DType::Float32:
    case DType::Float16:
    case DType::BFloat16:
    case DType::Int64:
    case DType::Int32:
    case DType::Int16:
    case DType::Int8:
    case DType::UInt8:
    case DType::Bool:
      return true;
    default:
      return false;
  }
}

bool is_metal_numeric_dtype(DType dtype) {
  return is_metal_scalar_dtype(dtype) && dtype != DType::Bool;
}

bool is_metal_integer_dtype(DType dtype) {
  switch (dtype) {
    case DType::Int64:
    case DType::Int32:
    case DType::Int16:
    case DType::Int8:
    case DType::UInt8:
      return true;
    default:
      return false;
  }
}

DType resolve_factory_dtype(const std::optional<DType>& dtype) {
  return (dtype.has_value() && *dtype != DType::Undefined)
             ? *dtype
             : globalContext().defaultDType();
}

DType infer_full_dtype(const Scalar& fill_value) {
  if (fill_value.isBoolean()) return DType::Bool;
  if (fill_value.isIntegral(false)) return DType::Int64;
  if (fill_value.isComplex()) {
    return globalContext().defaultDType() == DType::Float64
               ? DType::ComplexDouble
               : DType::ComplexFloat;
  }
  return globalContext().defaultDType();
}

void collapse_fill_dims(const std::vector<int64_t>& sizes,
                        const std::vector<int64_t>& strides,
                        std::vector<int64_t>& out_sizes,
                        std::vector<int64_t>& out_strides) {
  out_sizes.clear();
  out_strides.clear();
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == 1) {
      continue;
    }
    if (!out_sizes.empty() && out_strides.back() == strides[i] * sizes[i]) {
      out_sizes.back() *= sizes[i];
      out_strides.back() = strides[i];
    } else {
      out_sizes.push_back(sizes[i]);
      out_strides.push_back(strides[i]);
    }
  }
}

// GPU constant fill for a contiguous, offset-0 tensor (stays coalesced inside
// the active compute encoder).
template <typename T>
void fill_contiguous_shader(id<MTLBuffer> buf,
                            const std::string& type_suffix,
                            T value,
                            int64_t total_numel) {
  const uint32_t numel = static_cast<uint32_t>(total_numel);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      @try {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        const std::string kernel = "fill_" + type_suffix;
        id<MTLComputePipelineState> PSO =
            MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
                kernel);
        [computeEncoder setComputePipelineState:PSO];
        [computeEncoder setBuffer:buf offset:0 atIndex:0];
        [computeEncoder setBytes:&value length:sizeof(T) atIndex:1];
        [computeEncoder setBytes:&numel length:sizeof(uint32_t) atIndex:2];
        mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(numel));
      } @catch (NSException* e) {
        std::string reason =
            [e reason] ? std::string([[e reason] UTF8String])
                       : std::string("unknown Metal exception");
        throw tensorplay::RuntimeError(
            {__FILE__, __func__, __LINE__},
            tensorplay::detail::format_msg("MPS fill shader failed: ", reason));
      }
    }
  });
}

// GPU strided constant fill supporting arbitrary strides up to 16D and
// non-zero storage offsets.
template <typename T>
bool fill_strided_shader(Tensor& self, const std::string& type_suffix, T value) {
  void* raw = self.impl()->storage().data();
  void* buf_ptr = getMTLBufferFromPointer(raw);
  if (!buf_ptr) {
    return false;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
  const uint64_t elem_off =
      static_cast<uint64_t>(self.impl()->storage_offset());

  if (self.is_contiguous() && elem_off == 0 &&
      self.numel() <= std::numeric_limits<uint32_t>::max()) {
    fill_contiguous_shader<T>(buf, type_suffix, value, self.numel());
    return true;
  }

  const std::vector<int64_t> sizes =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> strides =
      static_cast<std::vector<int64_t>>(self.strides());
  std::vector<int64_t> c_sizes, c_strides;
  collapse_fill_dims(sizes, strides, c_sizes, c_strides);
  if (c_sizes.size() > 16) {
    return false;
  }

  StridedFillParams params{};
  params.dst_offset = elem_off;
  params.ndim = static_cast<uint32_t>(c_sizes.size());
  for (size_t i = 0; i < c_sizes.size(); ++i) {
    params.sizes[i] = static_cast<uint64_t>(c_sizes[i]);
    params.dst_strides[i] = c_strides[i];
  }

  const uint64_t total_numel = static_cast<uint64_t>(self.numel());
  constexpr uint64_t kMaxChunk = uint64_t{1} << 30;
  const std::string kernel = "fill_strided_" + type_suffix;
  id<MTLComputePipelineState> PSO =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:PSO];
      [computeEncoder setBuffer:buf offset:0 atIndex:0];
      [computeEncoder setBytes:&value length:sizeof(T) atIndex:1];
      StridedFillParams launch_params = params;
      for (uint64_t base = 0; base < total_numel; base += kMaxChunk) {
        launch_params.base_index = base;
        launch_params.chunk_numel = static_cast<uint32_t>(
            std::min<uint64_t>(kMaxChunk, total_numel - base));
        [computeEncoder setBytes:&launch_params
                          length:sizeof(StridedFillParams)
                         atIndex:2];
        mtl_dispatch1DJob(computeEncoder, PSO,
                          static_cast<NSUInteger>(launch_params.chunk_numel));
      }
    }
  });
  return true;
}

template <typename T>
void fill_host_strided(T* base,
                       const std::vector<int64_t>& sizes,
                       const std::vector<int64_t>& strides,
                       T val) {
  std::vector<int64_t> o_sizes, o_strides;
  collapse_fill_dims(sizes, strides, o_sizes, o_strides);
  const int m = static_cast<int>(o_sizes.size());
  if (m == 0) {
    base[0] = val;
    return;
  }
  std::function<void(int, int64_t)> walk = [&](int dim, int64_t off) {
    if (dim == m - 1) {
      const int64_t len = o_sizes[dim];
      const int64_t st = o_strides[dim];
      for (int64_t i = 0; i < len; ++i) {
        base[off + i * st] = val;
      }
      return;
    }
    for (int64_t i = 0; i < o_sizes[dim]; ++i) {
      walk(dim + 1, off + i * o_strides[dim]);
    }
  };
  walk(0, 0);
}

bool dispatch_metal_fill(Tensor& self, const Scalar& value) {
  switch (self.dtype()) {
    case DType::Float32:
      return fill_strided_shader<float>(self, "float", value.to<float>());
    case DType::Float16:
      return fill_strided_shader<Half>(self, "half", value.to<Half>());
    case DType::BFloat16:
      return fill_strided_shader<BFloat16>(self, "bfloat", value.to<BFloat16>());
    case DType::Int64:
      return fill_strided_shader<int64_t>(self, "long", value.to<int64_t>());
    case DType::Int32:
      return fill_strided_shader<int32_t>(self, "int", value.to<int32_t>());
    case DType::Int16:
      return fill_strided_shader<int16_t>(self, "short", value.to<int16_t>());
    case DType::Int8:
      return fill_strided_shader<int8_t>(self, "char", value.to<int8_t>());
    case DType::UInt8:
      return fill_strided_shader<uint8_t>(self, "uchar", value.to<uint8_t>());
    case DType::Bool:
      return fill_strided_shader<uint8_t>(
          self, "bool", value.to<bool>() ? uint8_t(1) : uint8_t(0));
    case DType::ComplexFloat: {
      if (self.is_conj()) {
        return false;
      }
      MpsFactoryNoGradGuard no_grad;
      const complex<float> c = value.to<complex<float>>();
      Tensor vr = tpx::ops::view_as_real(self);
      if (c.real() == c.imag()) {
        return fill_strided_shader<float>(vr, "float", c.real());
      }
      Tensor re_v = vr.select(-1, 0);
      Tensor im_v = vr.select(-1, 1);
      return fill_strided_shader<float>(re_v, "float", c.real()) &&
             fill_strided_shader<float>(im_v, "float", c.imag());
    }
    case DType::ComplexHalf: {
      if (self.is_conj()) {
        return false;
      }
      MpsFactoryNoGradGuard no_grad;
      const complex<float> c = value.to<complex<float>>();
      const Half re_h(c.real());
      const Half im_h(c.imag());
      Tensor vr = tpx::ops::view_as_real(self);
      if (c.real() == c.imag()) {
        return fill_strided_shader<Half>(vr, "half", re_h);
      }
      Tensor re_v = vr.select(-1, 0);
      Tensor im_v = vr.select(-1, 1);
      return fill_strided_shader<Half>(re_v, "half", re_h) &&
             fill_strided_shader<Half>(im_v, "half", im_h);
    }
    case DType::BComplex32: {
      if (self.is_conj()) {
        return false;
      }
      MpsFactoryNoGradGuard no_grad;
      const complex<float> c = value.to<complex<float>>();
      const BFloat16 re_bf(c.real());
      const BFloat16 im_bf(c.imag());
      Tensor vr = tpx::ops::view_as_real(self);
      if (c.real() == c.imag()) {
        return fill_strided_shader<BFloat16>(vr, "bfloat", re_bf);
      }
      Tensor re_v = vr.select(-1, 0);
      Tensor im_v = vr.select(-1, 1);
      return fill_strided_shader<BFloat16>(re_v, "bfloat", re_bf) &&
             fill_strided_shader<BFloat16>(im_v, "bfloat", im_bf);
    }
    default:
      return false;
  }
}

void sync_if_pending() {
  if (getCurrentMPSStream()->hasPendingWork()) {
    synchronizeHostAccess();
  }
}

} // namespace

Tensor& fill_kernel(Tensor& self, const Scalar& value) {
  if (self.numel() == 0) return self;
  if (isQuantizedType(self.dtype())) {
    if (!self.impl()->has_quantizer() ||
        self.impl()->quantizer()->qscheme() != kPerTensorAffine) {
      TP_THROW(NotImplementedError,
               "fill_ for non-per-tensor quantized MPS tensors is not "
               "implemented");
    }
    if (!self.is_contiguous()) {
      TP_THROW(NotImplementedError,
               "fill_ for non-contiguous quantized MPS tensors is not "
               "implemented");
    }
    const double scale = self.impl()->quantizer()->scale();
    const int64_t zp = self.impl()->quantizer()->zero_point();
    const float v = static_cast<float>(value.toDouble());
    const float inverse = 1.0f / static_cast<float>(scale);
    const bool is_nan = std::isnan(v);
    switch (self.dtype()) {
      case DType::QInt8: {
        const int64_t code =
            is_nan ? INT8_MAX
                   : std::clamp(
                         static_cast<int64_t>(std::nearbyint(v * inverse)) + zp,
                         static_cast<int64_t>(INT8_MIN),
                         static_cast<int64_t>(INT8_MAX));
        if (fill_strided_shader<int8_t>(self, "char", static_cast<int8_t>(code))) {
          return self;
        }
        sync_if_pending();
        std::fill(static_cast<int8_t*>(self.data_ptr()),
                  static_cast<int8_t*>(self.data_ptr()) + self.numel(),
                  static_cast<int8_t>(code));
        return self;
      }
      case DType::QUInt8: {
        const int64_t code =
            is_nan ? UINT8_MAX
                   : std::clamp(
                         static_cast<int64_t>(std::nearbyint(v * inverse)) + zp,
                         static_cast<int64_t>(0),
                         static_cast<int64_t>(UINT8_MAX));
        if (fill_strided_shader<uint8_t>(
                self, "uchar", static_cast<uint8_t>(code))) {
          return self;
        }
        sync_if_pending();
        std::fill(static_cast<uint8_t*>(self.data_ptr()),
                  static_cast<uint8_t*>(self.data_ptr()) + self.numel(),
                  static_cast<uint8_t>(code));
        return self;
      }
      case DType::QInt32: {
        const int64_t code =
            is_nan ? INT32_MIN
                   : std::clamp(
                         static_cast<int64_t>(std::nearbyint(v * inverse)) + zp,
                         static_cast<int64_t>(INT32_MIN),
                         static_cast<int64_t>(INT32_MAX));
        if (fill_strided_shader<int32_t>(
                self, "int", static_cast<int32_t>(code))) {
          return self;
        }
        sync_if_pending();
        std::fill(static_cast<int32_t*>(self.data_ptr()),
                  static_cast<int32_t*>(self.data_ptr()) + self.numel(),
                  static_cast<int32_t>(code));
        return self;
      }
      default:
        TP_THROW(NotImplementedError,
                 "fill_ not implemented for this quantized dtype on MPS");
    }
  }

  // Native Metal GPU fill for all 9 Metal dtypes (contiguous, offset, and
  // strided views up to 16D).
  if (dispatch_metal_fill(self, value)) {
    return self;
  }

  // Cold host fallback for non-Metal dtypes (Float64 / Complex) or >16D views.
  sync_if_pending();
  const auto sizes = static_cast<std::vector<int64_t>>(self.shape());
  const auto strides = static_cast<std::vector<int64_t>>(self.strides());
  switch (self.dtype()) {
    case DType::Float32:
      fill_host_strided<float>(self.data_ptr<float>(), sizes, strides,
                               value.to<float>());
      break;
    case DType::Float64:
      fill_host_strided<double>(self.data_ptr<double>(), sizes, strides,
                                value.to<double>());
      break;
    case DType::Int64:
      fill_host_strided<int64_t>(self.data_ptr<int64_t>(), sizes, strides,
                                 value.to<int64_t>());
      break;
    case DType::ComplexFloat:
      fill_host_strided<complex<float>>(
          self.data_ptr<complex<float>>(), sizes, strides,
          value.to<complex<float>>());
      break;
    case DType::ComplexDouble:
      fill_host_strided<complex<double>>(
          self.data_ptr<complex<double>>(), sizes, strides,
          value.to<complex<double>>());
      break;
    default:
      TP_THROW(NotImplementedError,
               "fill_ not implemented for this dtype on MPS");
  }
  return self;
}

Tensor& zero_inplace_kernel(Tensor& self) {
  if (self.numel() == 0) return self;
  if (dispatch_metal_fill(self, Scalar(0))) {
    return self;
  }
  sync_if_pending();
  if (self.is_contiguous()) {
    std::memset(self.data_ptr(), 0,
                static_cast<size_t>(self.numel()) * self.itemsize());
    return self;
  }
  const auto sizes = static_cast<std::vector<int64_t>>(self.shape());
  const auto strides = static_cast<std::vector<int64_t>>(self.strides());
  switch (self.dtype()) {
    case DType::Float32:
      fill_host_strided<float>(self.data_ptr<float>(), sizes, strides, 0.0f);
      break;
    case DType::Float64:
      fill_host_strided<double>(self.data_ptr<double>(), sizes, strides, 0.0);
      break;
    case DType::Int64:
      fill_host_strided<int64_t>(self.data_ptr<int64_t>(), sizes, strides, 0);
      break;
    case DType::ComplexFloat:
      fill_host_strided<complex<float>>(
          self.data_ptr<complex<float>>(), sizes, strides,
          complex<float>(0.0f, 0.0f));
      break;
    case DType::ComplexDouble:
      fill_host_strided<complex<double>>(
          self.data_ptr<complex<double>>(), sizes, strides,
          complex<double>(0.0, 0.0));
      break;
    default:
      TP_THROW(NotImplementedError,
               "zero_ not implemented for this dtype on MPS");
  }
  return self;
}

Tensor zeros_kernel(const std::vector<int64_t>& size, DType dtype,
                    Device device, bool pin_memory) {
  if (pin_memory) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  Tensor t(size, dtype, device);
  if (t.numel() > 0) {
    const size_t nbytes = static_cast<size_t>(t.numel()) * t.itemsize();
    MPSStream* stream = getCurrentMPSStream();
    // On unified memory, when the stream is idle and not capturing a graph,
    // zeroing a freshly allocated (fence-complete) buffer directly via memset
    // avoids GPU launch latency and keeps the bytes immediately host-visible
    // for callers that write into shared storage right after synchronizeHostAccess().
    if (!stream->hasPendingWork() && !stream->isCapturing() &&
        nbytes <= MB(16)) {
      std::memset(t.data_ptr(), 0, nbytes);
    } else {
      zero_inplace_kernel(t);
    }
  }
  return t;
}

Tensor ones_kernel(const std::vector<int64_t>& size, DType dtype,
                   Device device, bool pin_memory) {
  if (pin_memory) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  Tensor t(size, dtype, device);
  fill_kernel(t, 1);
  return t;
}

Tensor empty_kernel(const std::vector<int64_t>& size, DType dtype,
                    Device device, bool pin_memory) {
  if (pin_memory) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  return Tensor(size, dtype, device);
}

Tensor full_kernel(const std::vector<int64_t>& size, Scalar fill_value,
                   DType dtype, Device device, bool pin_memory) {
  if (pin_memory) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  if (dtype == DType::Undefined) {
    dtype = infer_full_dtype(fill_value);
  }
  Tensor t(size, dtype, device);
  fill_kernel(t, fill_value);
  return t;
}

Tensor zeros_like_kernel(const Tensor& self, DType dtype,
                         std::optional<Device> device) {
  if (dtype == DType::Undefined) dtype = self.dtype();
  Device dev = device.has_value() ? *device : self.device();
  return zeros_kernel(static_cast<std::vector<int64_t>>(self.shape()), dtype,
                      dev, false);
}

Tensor ones_like_kernel(const Tensor& self, DType dtype,
                        std::optional<Device> device) {
  if (dtype == DType::Undefined) dtype = self.dtype();
  Device dev = device.has_value() ? *device : self.device();
  return ones_kernel(static_cast<std::vector<int64_t>>(self.shape()), dtype,
                     dev, false);
}

Tensor empty_like_kernel(const Tensor& self, DType dtype,
                         std::optional<Device> device) {
  if (dtype == DType::Undefined) dtype = self.dtype();
  Device dev = device.has_value() ? *device : self.device();
  Tensor out = empty_kernel(static_cast<std::vector<int64_t>>(self.shape()),
                            dtype, dev, false);
  if (self.impl()->has_quantizer()) {
    const QuantizerPtr src_q = self.impl()->quantizer();
    switch (src_q->qscheme()) {
      case kPerTensorAffine:
        out.impl()->set_quantizer(make_per_tensor_affine_quantizer(
            src_q->scale(), src_q->zero_point(), dtype));
        break;
      case kPerChannelAffine:
      case kPerChannelAffineFloatQParams: {
        Tensor scales = src_q->scales();
        Tensor zero_points = src_q->zero_points();
        if (scales.device() != dev) scales = scales.to(dev);
        if (zero_points.device() != dev) zero_points = zero_points.to(dev);
        out.impl()->set_quantizer(make_per_channel_affine_quantizer(
            scales, zero_points, src_q->axis(), dtype));
        break;
      }
      default:
        TP_THROW(ValueError,
                 "empty_like: unsupported quantization scheme on MPS");
    }
  }
  return out;
}

Tensor full_like_kernel(const Tensor& self, const Scalar& fill_value,
                        DType dtype, std::optional<Device> device) {
  if (dtype == DType::Undefined) dtype = self.dtype();
  Device dev = device.has_value() ? *device : self.device();
  Tensor t = empty_kernel(static_cast<std::vector<int64_t>>(self.shape()),
                          dtype, dev, false);
  fill_kernel(t, fill_value);
  return t;
}

// ---------------------------------------------------------------------------
// GPU range and structural factories (eye, arange, linspace, logspace).
// ---------------------------------------------------------------------------

Tensor eye_kernel(int64_t n, int64_t m, DType dtype, Device device) {
  if (m < 0) m = n;
  Tensor t = Tensor({n, m}, dtype, device);
  if (n * m == 0) return t;

  if (is_metal_scalar_dtype(dtype)) {
    const std::string suffix = scalarToMetalTypeString(dtype);
    const uint32_t rows = static_cast<uint32_t>(n);
    const uint32_t cols = static_cast<uint32_t>(m);
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        id<MTLComputePipelineState> PSO =
            MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
                "eye_" + suffix);
        [computeEncoder setComputePipelineState:PSO];
        mtl_setArgs(computeEncoder, t, rows, cols);
        mtl_dispatch1DJob(computeEncoder, PSO,
                          static_cast<NSUInteger>(n * m));
      }
    });
    return t;
  }

  // Host fallback for non-Metal dtypes (double and complex).
  sync_if_pending();
  const int64_t min_dim = std::min(n, m);
  std::memset(t.data_ptr(), 0, static_cast<size_t>(n) * m * t.itemsize());
#define EYE_CASE(ctype, name)                                              \
  case DType::name: {                                                      \
    ctype* data = t.data_ptr<ctype>();                                     \
    for (int64_t i = 0; i < min_dim; ++i) data[i * m + i] = ctype(1);      \
    break;                                                                 \
  }
  switch (dtype) {
    TENSORPLAY_FORALL_SCALAR_TYPES(EYE_CASE)
    default:
      TP_THROW(NotImplementedError, "eye: unsupported dtype on MPS");
  }
#undef EYE_CASE
  return t;
}

Tensor arange_start_step_kernel(Scalar start, Scalar end, Scalar step,
                                DType dtype, Device device) {
  const double s_d = start.toDouble();
  const double e_d = end.toDouble();
  const double st_d = step.toDouble();
  if (st_d == 0) {
    TP_THROW(RuntimeError, "step must be nonzero");
  }
  int64_t len = static_cast<int64_t>(std::ceil((e_d - s_d) / st_d));
  if (len < 0) len = 0;

  if (dtype == DType::Undefined) {
    if (start.isFloatingPoint() || end.isFloatingPoint() ||
        step.isFloatingPoint()) {
      dtype = globalContext().defaultDType();
    } else {
      dtype = DType::Int64;
    }
  }
  Tensor t({len}, dtype, device);
  if (len == 0) return t;

  if (dtype == DType::Float64) {
    sync_if_pending();
    double* data = t.data_ptr<double>();
    for (int64_t i = 0; i < len; ++i) {
      data[i] = s_d + i * st_d;
    }
    return t;
  }

  if (!is_metal_numeric_dtype(dtype)) {
    TP_THROW(NotImplementedError, "arange does not support this dtype on MPS");
  }

  const std::string suffix = scalarToMetalTypeString(dtype);
  const bool exact_int =
      is_metal_integer_dtype(dtype) &&
      !start.isFloatingPoint() && !step.isFloatingPoint();
  MPSStream* mpsStream = getCurrentMPSStream();
  if (exact_int) {
    const int64_t s_i = start.to<int64_t>();
    const int64_t st_i = step.to<int64_t>();
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        id<MTLComputePipelineState> PSO =
            MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
                "arange_int_" + suffix);
        [computeEncoder setComputePipelineState:PSO];
        mtl_setArgs(computeEncoder, t, s_i, st_i, static_cast<uint32_t>(len));
        mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(len));
      }
    });
    return t;
  }

  const float s_f = static_cast<float>(s_d);
  const float st_f = static_cast<float>(st_d);
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              "arange_" + suffix);
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, t, s_f, st_f, static_cast<uint32_t>(len));
      mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(len));
    }
  });
  return t;
}

Tensor arange_kernel(Scalar end, DType dtype, Device device) {
  return arange_start_step_kernel(0, end, 1, dtype, device);
}

Tensor linspace_kernel(Scalar start, Scalar end, int64_t steps, DType dtype,
                       Device device) {
  if (steps < 0) {
    TP_THROW(RuntimeError, "number of steps must be non-negative");
  }
  Tensor t({steps}, dtype, device);
  if (steps == 0) return t;
  if (steps == 1) {
    fill_kernel(t, start);
    return t;
  }
  const double s = start.toDouble();
  const double e = end.toDouble();
  const double step = (e - s) / static_cast<double>(steps - 1);

  if (dtype == DType::Float64) {
    sync_if_pending();
    double* data = t.data_ptr<double>();
    for (int64_t i = 0; i < steps - 1; ++i) {
      data[i] = s + i * step;
    }
    data[steps - 1] = e;
    return t;
  }
  if (!is_metal_numeric_dtype(dtype)) {
    TP_THROW(NotImplementedError, "linspace does not support this dtype on MPS");
  }
  const std::string suffix = scalarToMetalTypeString(dtype);
  const float s_f = static_cast<float>(s);
  const float e_f = static_cast<float>(e);
  const float step_f = static_cast<float>(step);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              "linspace_" + suffix);
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, t, s_f, e_f, step_f,
                  static_cast<uint32_t>(steps));
      mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(steps));
    }
  });
  return t;
}

Tensor logspace_kernel(Scalar start, Scalar end, int64_t steps, double base,
                       DType dtype, Device device) {
  if (steps < 0) {
    TP_THROW(RuntimeError, "number of steps must be non-negative");
  }
  Tensor t({steps}, dtype, device);
  if (steps == 0) return t;
  if (steps == 1) {
    fill_kernel(t, Scalar(std::pow(base, start.toDouble())));
    return t;
  }
  const double s = start.toDouble();
  const double e = end.toDouble();
  const double step = (e - s) / static_cast<double>(steps - 1);

  if (dtype == DType::Float64) {
    sync_if_pending();
    double* data = t.data_ptr<double>();
    for (int64_t i = 0; i < steps - 1; ++i) {
      data[i] = std::pow(base, s + i * step);
    }
    data[steps - 1] = std::pow(base, e);
    return t;
  }
  if (!is_metal_numeric_dtype(dtype)) {
    TP_THROW(NotImplementedError, "logspace does not support this dtype on MPS");
  }
  const std::string suffix = scalarToMetalTypeString(dtype);
  const float base_f = static_cast<float>(base);
  const float s_f = static_cast<float>(s);
  const float e_f = static_cast<float>(e);
  const float step_f = static_cast<float>(step);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              "logspace_" + suffix);
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, t, base_f, s_f, e_f, step_f,
                  static_cast<uint32_t>(steps));
      mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(steps));
    }
  });
  return t;
}

// ---------------------------------------------------------------------------
// Random factories (GPU Distributions.metal shaders; Float64 host fallback).
// ---------------------------------------------------------------------------

Tensor rand_kernel(const std::vector<int64_t>& size, DType dtype,
                   Device device) {
  Tensor t = Tensor(size, dtype, device);
  const int64_t n = t.numel();
  if (n == 0) {
    return t;
  }
  if (dtype == DType::Float64) {
    sync_if_pending();
    double* data = t.data_ptr<double>();
    auto& gen = default_generator();
    uniform_real_distribution<double> dist(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
      data[i] = dist(&gen);
    }
    return t;
  }
  if (!is_metal_scalar_dtype(dtype)) {
    TP_THROW(NotImplementedError, "rand does not support this dtype on MPS");
  }
  const std::string suffix = scalarToMetalTypeString(dtype);
  if (suffix != "float" && suffix != "half" && suffix != "bfloat") {
    TP_THROW(NotImplementedError, "rand does not support this dtype on MPS");
  }
  auto& gen = default_generator();
  const uint32_t seed = gen.random();
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              "rand_uniform_" + suffix);
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, t, seed, static_cast<uint32_t>(n));
      mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(n));
    }
  });
  return t;
}

Tensor randn_kernel_with_gen(const std::vector<int64_t>& size, DType dtype,
                             Device device,
                             std::optional<Generator> generator) {
  Tensor t = Tensor(size, dtype, device);
  const int64_t n = t.numel();
  if (n == 0) {
    return t;
  }
  Generator& gen = generator.has_value() ? *generator : default_generator();
  if (dtype == DType::Float64) {
    sync_if_pending();
    double* data = t.data_ptr<double>();
    normal_distribution<double> dist(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
      data[i] = dist(&gen);
    }
    return t;
  }
  if (!is_metal_scalar_dtype(dtype)) {
    TP_THROW(NotImplementedError, "randn does not support this dtype on MPS");
  }
  const std::string suffix = scalarToMetalTypeString(dtype);
  if (suffix != "float" && suffix != "half" && suffix != "bfloat") {
    TP_THROW(NotImplementedError, "randn does not support this dtype on MPS");
  }
  const uint32_t seed = gen.random();
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      id<MTLComputePipelineState> PSO =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              "rand_normal_" + suffix);
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, t, seed, static_cast<uint32_t>(n));
      mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(n));
    }
  });
  return t;
}

Tensor randn_kernel(const std::vector<int64_t>& size, DType dtype,
                    Device device) {
  return randn_kernel_with_gen(size, dtype, device, std::nullopt);
}

Tensor randint_kernel(int64_t low, int64_t high,
                      const std::vector<int64_t>& size, DType dtype,
                      Device device) {
  TP_THROW_IF(high <= low, RuntimeError,
              "randint expects 'from' to be less than 'to', but got from=",
              low, " >= to=", high);
  distribution::check_random_from_to_bounds(low, high, dtype);
  Tensor t = Tensor(size, dtype, device);
  const int64_t n = t.numel();
  if (n == 0) {
    return t;
  }
  const uint64_t range =
      static_cast<uint64_t>(high) - static_cast<uint64_t>(low);
  const bool use_shader =
      is_metal_integer_dtype(dtype) &&
      range <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const int64_t base = low;
  if (use_shader) {
    const std::string suffix = scalarToMetalTypeString(dtype);
    auto& gen = default_generator();
    const uint32_t seed = gen.random();
    MPSStream* mpsStream = getCurrentMPSStream();
    run_serialized(mpsStream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
        id<MTLComputePipelineState> PSO =
            MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
                "randint_" + suffix);
        [computeEncoder setComputePipelineState:PSO];
        mtl_setArgs(computeEncoder, t, base, range, seed,
                    static_cast<uint32_t>(n));
        mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(n));
      }
    });
    return t;
  }
  // Host fallback (large int64 ranges or non-integer dtypes).
  auto& gen = default_generator();
  sync_if_pending();
  distribution::dispatch_dtype(dtype, [&](auto tag) {
    using scalar_t = decltype(tag);
    scalar_t* data = t.data_ptr<scalar_t>();
    uniform_int_from_to_distribution<scalar_t> dist(range, base);
    for (int64_t i = 0; i < n; ++i) {
      data[i] = dist(&gen);
    }
  });
  return t;
}

Tensor randperm_kernel(int64_t n, DType dtype, Device device) {
  if (n < 0) {
    TP_THROW(RuntimeError, "randperm(): n must be non-negative, got ", n);
  }
  if (n == 0) {
    return Tensor({0}, dtype, device);
  }
  // Fully GPU path: draw n random keys on GPU, argsort on GPU, and cast on GPU.
  namespace ops = tpx::ops;
  Tensor keys = rand_kernel({n}, DType::Float32, device);
  Tensor perm = ops::argsort(keys, 0, /*descending=*/false);
  return dtype == DType::Int64 ? perm : perm.to(dtype);
}

Tensor rand_like_kernel(const Tensor& self, DType dtype,
                        std::optional<Device> device) {
  if (dtype == DType::Undefined) dtype = self.dtype();
  Device dev = device.has_value() ? *device : self.device();
  return rand_kernel(static_cast<std::vector<int64_t>>(self.shape()), dtype,
                     dev);
}

Tensor randn_like_kernel(const Tensor& self, DType dtype,
                         std::optional<Device> device) {
  if (dtype == DType::Undefined) dtype = self.dtype();
  Device dev = device.has_value() ? *device : self.device();
  return randn_kernel(static_cast<std::vector<int64_t>>(self.shape()), dtype,
                      dev);
}

Tensor randint_like_kernel(const Tensor& self, int64_t low, int64_t high,
                           DType dtype, std::optional<Device> device) {
  if (dtype == DType::Undefined) dtype = self.dtype();
  Device dev = device.has_value() ? *device : self.device();
  return randint_kernel(low, high,
                        static_cast<std::vector<int64_t>>(self.shape()),
                        dtype, dev);
}

namespace {

void dispatch_rand_float_shader(const Tensor& dst, const char* prefix,
                                uint32_t seed) {
  const int64_t n = dst.numel();
  if (n == 0) {
    return;
  }
  const std::string suffix = scalarToMetalTypeString(dst.dtype());
  if (suffix != "float" && suffix != "half" && suffix != "bfloat") {
    TP_THROW(NotImplementedError, prefix,
             "does not support this dtype on MPS");
  }
  TP_THROW_IF(n > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              RuntimeError, prefix,
              "exceeds 32-bit Metal shader element limit on MPS");
  MPSStream* mpsStream = getCurrentMPSStream();
  id<MTLComputePipelineState> PSO =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          std::string(prefix) + suffix);
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:PSO];
      mtl_setArgs(computeEncoder, dst, seed, static_cast<uint32_t>(n));
      mtl_dispatch1DJob(computeEncoder, PSO, static_cast<NSUInteger>(n));
    }
  });
}

} // namespace

Tensor& normal_inplace_kernel(Tensor& self, double mean, double std,
                              std::optional<Generator> generator) {
  TP_THROW_IF(!(std >= 0.0), RuntimeError,
              "normal expects std >= 0.0, but found std ", std);
  const int64_t n = self.numel();
  if (n == 0) {
    return self;
  }
  MpsFactoryNoGradGuard no_grad;
  if (std == 0.0) {
    return fill_kernel(self, Scalar(mean));
  }
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  if (dt == DType::Float64) {
    const bool direct = self.is_contiguous() && self.storage_offset() == 0;
    Tensor target = direct
                        ? self
                        : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                                 dt, self.device());
    sync_if_pending();
    double* data = target.data_ptr<double>();
    normal_distribution<double> dist(mean, std);
    for (int64_t i = 0; i < n; ++i) {
      data[i] = dist(&gen);
    }
    if (!direct) {
      self.copy_(target);
    }
    return self;
  }
  const uint32_t seed = gen.random();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  dispatch_rand_float_shader(target, "rand_normal_", seed);
  if (std != 1.0) {
    tpx::ops::mul_(target, Scalar(std));
  }
  if (mean != 0.0) {
    tpx::ops::add_(target, Scalar(mean));
  }
  if (!direct) {
    self.copy_(target);
  }
  return self;
}

Tensor& uniform_inplace_kernel(Tensor& self, double from, double to,
                               std::optional<Generator> generator) {
  TP_THROW_IF(from > to, RuntimeError,
              "uniform_ expects from <= to, but found from=", from,
              " > to=", to);
  const int64_t n = self.numel();
  if (n == 0) {
    return self;
  }
  MpsFactoryNoGradGuard no_grad;
  if (from == to) {
    return fill_kernel(self, Scalar(from));
  }
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  if (dt == DType::Float64) {
    const bool direct = self.is_contiguous() && self.storage_offset() == 0;
    Tensor target = direct
                        ? self
                        : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                                 dt, self.device());
    sync_if_pending();
    double* data = target.data_ptr<double>();
    uniform_real_distribution<double> dist(from, to);
    for (int64_t i = 0; i < n; ++i) {
      data[i] = dist(&gen);
    }
    if (!direct) {
      self.copy_(target);
    }
    return self;
  }
  const uint32_t seed = gen.random();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  dispatch_rand_float_shader(target, "rand_uniform_", seed);
  const double range = to - from;
  if (range != 1.0) {
    tpx::ops::mul_(target, Scalar(range));
  }
  if (from != 0.0) {
    tpx::ops::add_(target, Scalar(from));
  }
  if (!direct) {
    self.copy_(target);
  }
  return self;
}

Tensor& exponential_inplace_kernel(Tensor& self, double lambd,
                                   std::optional<Generator> generator) {
  TP_THROW_IF(!(lambd > 0.0), RuntimeError,
              "exponential_ expects lambda > 0.0, but found lambda=", lambd);
  const int64_t n = self.numel();
  if (n == 0) {
    return self;
  }
  MpsFactoryNoGradGuard no_grad;
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  if (dt == DType::Float64) {
    sync_if_pending();
    double* data = target.data_ptr<double>();
    uniform_real_distribution<double> udist(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
      double u = 1.0 - udist(&gen);
      if (u < 1e-15) u = 1e-15;
      data[i] = -std::log(u) / lambd;
    }
    if (!direct) self.copy_(target);
    return self;
  }
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "exponential_ only supports floating dtypes on MPS");
  }
  const uint64_t seed = gen.random64();
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const float lambd_f = static_cast<float>(lambd);
  const std::string kernel = "dist_exponential_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, target, seed, numel_u, lambd_f);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  if (!direct) {
    self.copy_(target);
  }
  return self;
}

Tensor& bernoulli_scalar_inplace_kernel(Tensor& self, double p,
                                        std::optional<Generator> generator) {
  TP_THROW_IF(!(p >= 0.0 && p <= 1.0), ValueError,
              "bernoulli_ expects p to be in [0, 1]");
  const int64_t n = self.numel();
  if (n == 0) {
    return self;
  }
  MpsFactoryNoGradGuard no_grad;
  if (p == 0.0) {
    return fill_kernel(self, Scalar(0));
  }
  if (p == 1.0) {
    return fill_kernel(self, Scalar(1));
  }
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  if (is_metal_scalar_dtype(dt)) {
    const uint64_t seed = gen.random64();
    const uint64_t numel_u = static_cast<uint64_t>(n);
    const float p_f = static_cast<float>(p);
    const std::string kernel =
        "dist_bernoulli_scalar_" + scalarToMetalTypeString(dt);
    auto pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, target, seed, numel_u, p_f);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
      }
    });
    if (!direct) {
      self.copy_(target);
    }
    return self;
  }
  sync_if_pending();
  distribution::dispatch_dtype(dt, [&](auto tag) {
    using scalar_t = decltype(tag);
    scalar_t* data = target.data_ptr<scalar_t>();
    uniform_real_distribution<double> udist(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
      data[i] = static_cast<scalar_t>(udist(&gen) < p ? 1 : 0);
    }
  });
  if (!direct) {
    self.copy_(target);
  }
  return self;
}

Tensor& bernoulli_tensor_inplace_kernel(Tensor& self, const Tensor& probabilities,
                                        std::optional<Generator> generator) {
  if (self.device() != probabilities.device()) {
    TP_THROW(DeviceMismatchError,
             "bernoulli_: probability tensor must be on the same device");
  }
  if (!isFloatingType(probabilities.dtype())) {
    TP_THROW(TypeError,
             "bernoulli_ probability tensor must have a floating dtype");
  }
  const int64_t n = self.numel();
  if (n == 0) {
    return self;
  }
  MpsFactoryNoGradGuard no_grad;
  Generator& gen = generator.has_value() ? *generator : default_generator();
  Tensor prob = (probabilities.shape() == self.shape())
      ? probabilities
      : probabilities.expand(static_cast<std::vector<int64_t>>(self.shape()));
  const DType dt = self.dtype();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  if (is_metal_scalar_dtype(dt)) {
    Tensor prob_f32 =
        (prob.dtype() == DType::Float32) ? prob : prob.to(DType::Float32);
    prob_f32 = materializeForGraph(prob_f32);
    const uint64_t seed = gen.random64();
    const uint64_t numel_u = static_cast<uint64_t>(n);
    const std::string kernel =
        "dist_bernoulli_tensor_" + scalarToMetalTypeString(dt);
    auto pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, target, prob_f32, seed, numel_u,
                    stream->errorBuffer());
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
      }
    });
    if (!direct) {
      self.copy_(target);
    }
    return self;
  }
  Tensor prob_f64 =
      (prob.dtype() == DType::Float64) ? prob : prob.to(DType::Float64);
  prob_f64 = materializeForGraph(prob_f64);
  sync_if_pending();
  const double* pp = prob_f64.data_ptr<double>();
  distribution::dispatch_dtype(dt, [&](auto tag) {
    using scalar_t = decltype(tag);
    scalar_t* data = target.data_ptr<scalar_t>();
    uniform_real_distribution<double> udist(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
      TP_CHECK(pp[i] >= 0.0 && pp[i] <= 1.0,
               "bernoulli_: probability must be in [0, 1]");
      data[i] = static_cast<scalar_t>(udist(&gen) < pp[i] ? 1 : 0);
    }
  });
  if (!direct) {
    self.copy_(target);
  }
  return self;
}

Tensor bernoulli_kernel(const Tensor& self, std::optional<Generator> generator) {
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                             self.dtype(), self.device());
  bernoulli_tensor_inplace_kernel(out, self, std::move(generator));
  return out;
}

Tensor bernoulli_p_kernel(const Tensor& self, double p,
                          std::optional<Generator> generator) {
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                             self.dtype(), self.device());
  bernoulli_scalar_inplace_kernel(out, p, std::move(generator));
  return out;
}

Tensor& bernoulli_out_kernel(const Tensor& self,
                             std::optional<Generator> generator, Tensor& out) {
  if (!out.defined()) {
    out = bernoulli_kernel(self, std::move(generator));
    return out;
  }
  if (out.device() != self.device()) {
    TP_THROW(DeviceMismatchError,
             "bernoulli.out: output tensor must be on the same device");
  }
  const auto target_shape = static_cast<std::vector<int64_t>>(self.shape());
  if (static_cast<std::vector<int64_t>>(out.shape()) != target_shape) {
    out.resize_(target_shape);
  }
  if (out.unsafeGetTensorImpl()->storage().is_same(
          self.unsafeGetTensorImpl()->storage())) {
    Tensor tmp = Tensor::empty(target_shape, out.dtype(), out.device());
    bernoulli_tensor_inplace_kernel(tmp, self, std::move(generator));
    out.copy_(tmp);
    return out;
  }
  return bernoulli_tensor_inplace_kernel(out, self, std::move(generator));
}

Tensor& cauchy_inplace_kernel(Tensor& self, double median, double sigma,
                              std::optional<Generator> generator) {
  TP_THROW_IF(!(sigma > 0.0), RuntimeError,
              "cauchy_ expects sigma > 0.0, but found sigma=", sigma);
  const int64_t n = self.numel();
  if (n == 0) return self;
  MpsFactoryNoGradGuard no_grad;
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  if (dt == DType::Float64) {
    sync_if_pending();
    double* data = target.data_ptr<double>();
    uniform_real_distribution<double> udist(0.0, 1.0);
    constexpr double kPi = 3.14159265358979323846;
    for (int64_t i = 0; i < n; ++i) {
      const double u = std::clamp(udist(&gen), 1e-15, 1.0 - 1e-15);
      data[i] = median + sigma * std::tan(kPi * (u - 0.5));
    }
    if (!direct) self.copy_(target);
    return self;
  }
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "cauchy_() only supports floating dtypes on MPS");
  }
  const uint64_t seed = gen.random64();
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const float med_f = static_cast<float>(median);
  const float sig_f = static_cast<float>(sigma);
  const std::string kernel = "dist_cauchy_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, target, seed, numel_u, med_f, sig_f);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  if (!direct) self.copy_(target);
  return self;
}

Tensor& log_normal_inplace_kernel(Tensor& self, double mean, double std,
                                  std::optional<Generator> generator) {
  TP_THROW_IF(!(std > 0.0), RuntimeError,
              "log_normal_ expects std > 0.0, but found std=", std);
  const int64_t n = self.numel();
  if (n == 0) return self;
  MpsFactoryNoGradGuard no_grad;
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  if (dt == DType::Float64) {
    sync_if_pending();
    double* data = target.data_ptr<double>();
    normal_distribution<double> ndist(mean, std);
    for (int64_t i = 0; i < n; ++i) {
      data[i] = std::exp(ndist(&gen));
    }
    if (!direct) self.copy_(target);
    return self;
  }
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "log_normal_() only supports floating dtypes on MPS");
  }
  const uint64_t seed = gen.random64();
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const float mean_f = static_cast<float>(mean);
  const float std_f = static_cast<float>(std);
  const std::string kernel = "dist_log_normal_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, target, seed, numel_u, mean_f, std_f);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  if (!direct) self.copy_(target);
  return self;
}

Tensor& geometric_inplace_kernel(Tensor& self, double p,
                                 std::optional<Generator> generator) {
  TP_THROW_IF(!(p > 0.0 && p < 1.0), RuntimeError,
              "geometric_ expects p to be in (0, 1), but got p=", p);
  const int64_t n = self.numel();
  if (n == 0) return self;
  MpsFactoryNoGradGuard no_grad;
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  if (is_metal_scalar_dtype(dt)) {
    const uint64_t seed = gen.random64();
    const uint64_t numel_u = static_cast<uint64_t>(n);
    const float p_f = static_cast<float>(p);
    const std::string kernel = "dist_geometric_" + scalarToMetalTypeString(dt);
    auto pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, target, seed, numel_u, p_f);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
      }
    });
    if (!direct) self.copy_(target);
    return self;
  }
  sync_if_pending();
  const double log1mp = std::log1p(-p);
  distribution::dispatch_dtype(dt, [&](auto tag) {
    using scalar_t = decltype(tag);
    scalar_t* data = target.data_ptr<scalar_t>();
    uniform_real_distribution<double> udist(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
      double u = 1.0 - udist(&gen);
      if (u < 1e-15) u = 1e-15;
      data[i] = static_cast<scalar_t>(std::ceil(std::log(u) / log1mp));
    }
  });
  if (!direct) self.copy_(target);
  return self;
}

namespace {

void dispatch_random_range_mps(Tensor& self, int64_t base, uint64_t range,
                               std::optional<Generator> generator) {
  const int64_t n = self.numel();
  if (n == 0) return;
  MpsFactoryNoGradGuard no_grad;
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const DType dt = self.dtype();
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  if (is_metal_scalar_dtype(dt)) {
    const uint64_t seed = gen.random64();
    const uint64_t numel_u = static_cast<uint64_t>(n);
    const std::string kernel =
        "dist_random_range_" + scalarToMetalTypeString(dt);
    auto pso =
        MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
    MPSStream* stream = getCurrentMPSStream();
    run_serialized(stream->queue(), ^() {
      @autoreleasepool {
        auto enc = stream->commandEncoder();
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc, target, base, range, seed, numel_u);
        mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
      }
    });
    if (!direct) self.copy_(target);
    return;
  }
  sync_if_pending();
  distribution::dispatch_dtype(dt, [&](auto tag) {
    using scalar_t = decltype(tag);
    scalar_t* data = target.data_ptr<scalar_t>();
    for (int64_t i = 0; i < n; ++i) {
      const uint64_t bits = gen.random64();
      const int64_t val = (range == 0ULL)
          ? static_cast<int64_t>(bits)
          : static_cast<int64_t>((bits % range) + static_cast<uint64_t>(base));
      data[i] = static_cast<scalar_t>(val);
    }
  });
  if (!direct) self.copy_(target);
}

std::vector<int64_t> broadcast_factory_shapes(const std::vector<int64_t>& a,
                                              const std::vector<int64_t>& b) {
  const size_t rank = std::max(a.size(), b.size());
  std::vector<int64_t> out(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t x = (i < a.size()) ? a[a.size() - 1 - i] : 1;
    const int64_t y = (i < b.size()) ? b[b.size() - 1 - i] : 1;
    if (x != y && x != 1 && y != 1) {
      TP_THROW(RuntimeError,
               "The size of tensor a (", x,
               ") must match the size of tensor b (", y,
               ") at non-singleton dimension ", rank - 1 - i);
    }
    out[rank - 1 - i] = std::max(x, y);
  }
  return out;
}

void check_philox_key(const Tensor& key, const char* name) {
  if (!(key.dim() >= 1 && key.size(-1) == 2)) {
    TP_THROW(RuntimeError, name,
             ": key must have shape (*batch, 2)");
  }
  if (key.dtype() != DType::UInt64) {
    TP_THROW(RuntimeError, name, ": key must have UInt64 dtype");
  }
}

void check_philox_dist_key(const Tensor& self, const Tensor& key,
                           const char* name) {
  if (self.device() != key.device()) {
    TP_THROW(RuntimeError, name,
             ": destination and key must be on the same device");
  }
  if (!(key.dim() == 1 && key.size(0) == 2)) {
    TP_THROW(RuntimeError, name, ": key must be a 1-D tensor of length 2");
  }
  if (key.dtype() != DType::UInt64) {
    TP_THROW(RuntimeError, name, ": key must have UInt64 dtype");
  }
}

} // namespace

Tensor& random_inplace_kernel(Tensor& self,
                              std::optional<Generator> generator) {
  uint64_t top = 0;
  distribution::dispatch_dtype(self.dtype(), [&](auto tag) {
    using scalar_t = decltype(tag);
    top = distribution::unbounded_top<scalar_t>();
  });
  const uint64_t range = top + 1ULL;  // wraps to 0 when top == UINT64_MAX
  dispatch_random_range_mps(self, 0, range, std::move(generator));
  return self;
}

Tensor& random_from_inplace_kernel(Tensor& self, int64_t from,
                                   std::optional<int64_t> to,
                                   std::optional<Generator> generator) {
  TP_THROW_IF(to.has_value() && *to <= from, RuntimeError,
              "random_ expects 'from' to be less than 'to', but got from=",
              from, " >= to=", to.value_or(from));
  if (to.has_value()) {
    distribution::check_random_from_to_bounds(from, *to, self.dtype());
    const uint64_t range =
        static_cast<uint64_t>(*to) - static_cast<uint64_t>(from);
    dispatch_random_range_mps(self, from, range, std::move(generator));
    return self;
  }
  uint64_t top = 0;
  distribution::dispatch_dtype(self.dtype(), [&](auto tag) {
    using scalar_t = decltype(tag);
    top = distribution::unbounded_top<scalar_t>();
  });
  TP_THROW_IF(from >= 0 && static_cast<uint64_t>(from) > top, RuntimeError,
              "random_ expects 'from' to be at most ", top,
              ", but got from=", from);
  const uint64_t range = top - static_cast<uint64_t>(from) + 1ULL;
  dispatch_random_range_mps(self, from, range, std::move(generator));
  return self;
}

Tensor& random_to_inplace_kernel(Tensor& self, int64_t to,
                                 std::optional<Generator> generator) {
  return random_from_inplace_kernel(self, 0, to, std::move(generator));
}

// ---------------------------------------------------------------------------
// Special GPU distributions: poisson, binomial, _standard_gamma[_grad],
// _sample_dirichlet, _dirichlet_grad
// ---------------------------------------------------------------------------

Tensor poisson_kernel(const Tensor& self, std::optional<Generator> generator) {
  if (!isFloatingType(self.dtype())) {
    TP_THROW(NotImplementedError,
             "poisson() only supports floating dtypes on MPS");
  }
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "poisson() only supports float32, float16, bfloat16 on MPS");
  }
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                             dt, self.device());
  const int64_t n = out.numel();
  if (n == 0) return out;
  Tensor in_c = materializeForGraph(self);
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const uint64_t seed = gen.random64();
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const std::string kernel = "dist_poisson_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, in_c, out, seed, numel_u, stream->errorBuffer());
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor standard_gamma_kernel(const Tensor& self,
                             std::optional<Generator> generator) {
  if (!isFloatingType(self.dtype())) {
    TP_THROW(TypeError, "standard_gamma expects a floating dtype");
  }
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "standard_gamma only supports float32, float16, bfloat16 on MPS");
  }
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                             dt, self.device());
  const int64_t n = out.numel();
  if (n == 0) return out;
  Tensor alpha_c = materializeForGraph(self);
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const uint64_t seed = gen.random64();
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const std::string kernel =
      "dist_standard_gamma_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, alpha_c, out, seed, numel_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor standard_gamma_grad_kernel(const Tensor& self, const Tensor& output) {
  if (self.device() != output.device()) {
    TP_THROW(DeviceMismatchError,
             "standard_gamma_grad: inputs must be on the same device");
  }
  if (!isFloatingType(self.dtype())) {
    TP_THROW(TypeError, "standard_gamma_grad expects a floating dtype");
  }
  if (output.dtype() != self.dtype() || output.shape() != self.shape()) {
    TP_THROW(RuntimeError,
             "standard_gamma_grad: input and sample must have matching dtype "
             "and shape");
  }
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "standard_gamma_grad only supports float32, float16, bfloat16 on "
             "MPS");
  }
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                             dt, self.device());
  const int64_t n = out.numel();
  if (n == 0) return out;
  Tensor alpha_c = materializeForGraph(self);
  Tensor sample_c = materializeForGraph(output);
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const std::string kernel =
      "dist_standard_gamma_grad_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, alpha_c, sample_c, out, numel_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor binomial_kernel(const Tensor& count, const Tensor& prob,
                       std::optional<Generator> generator) {
  if (count.device() != prob.device()) {
    TP_THROW(DeviceMismatchError,
             "binomial: count and prob must be on the same device");
  }
  if (!isFloatingType(count.dtype()) || !isFloatingType(prob.dtype())) {
    TP_THROW(TypeError,
             "binomial only supports floating-point dtypes for count and prob");
  }
  if (count.dtype() != prob.dtype()) {
    TP_THROW(RuntimeError, "Found dtype ", toString(prob.dtype()),
             " but expected ", toString(count.dtype()));
  }
  const DType dt = count.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(NotImplementedError,
             "binomial only supports float32, float16, bfloat16 on MPS");
  }
  const std::vector<int64_t> shape = broadcast_factory_shapes(
      static_cast<std::vector<int64_t>>(count.shape()),
      static_cast<std::vector<int64_t>>(prob.shape()));
  Tensor out = Tensor::empty(shape, dt, count.device());
  const int64_t n = out.numel();
  if (n == 0) return out;
  auto align_bcast = [&](const Tensor& t) -> Tensor {
    if (t.is_contiguous() && t.storage_offset() == 0 &&
        static_cast<std::vector<int64_t>>(t.shape()) == shape) {
      return t;
    }
    return materializeForGraph(t.expand(shape));
  };
  Tensor count_c = align_bcast(count);
  Tensor prob_c = align_bcast(prob);
  Generator& gen = generator.has_value() ? *generator : default_generator();
  const uint64_t seed = gen.random64();
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const std::string kernel = "dist_binomial_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, count_c, prob_c, out, seed, numel_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

Tensor sample_dirichlet_kernel(const Tensor& self,
                               std::optional<Generator> generator) {
  Tensor gamma = standard_gamma_kernel(self, std::move(generator));
  const int64_t total = gamma.numel();
  if (total == 0) return gamma;
  const int64_t cols = (gamma.dim() == 0) ? 1 : gamma.size(-1);
  Tensor sums = (gamma.dim() == 0)
      ? gamma.clone()
      : gamma.sum(std::vector<int64_t>{-1}, true, gamma.dtype());
  Tensor sums_c = materializeForGraph(sums);
  const uint64_t total_u = static_cast<uint64_t>(total);
  const uint64_t cols_u = static_cast<uint64_t>(cols);
  const std::string kernel =
      "dist_dirichlet_normalize_" + scalarToMetalTypeString(gamma.dtype());
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, gamma, sums_c, total_u, cols_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
  return gamma;
}

Tensor dirichlet_grad_kernel(const Tensor& x, const Tensor& alpha,
                             const Tensor& total) {
  if (x.device() != alpha.device() || x.device() != total.device()) {
    TP_THROW(DeviceMismatchError,
             "dirichlet_grad: inputs must be on the same device");
  }
  const DType dt = x.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(TypeError,
             "dirichlet_grad expects float32, float16, or bfloat16 on MPS");
  }
  if (alpha.dtype() != dt || total.dtype() != dt ||
      alpha.shape() != x.shape() || total.shape() != x.shape()) {
    TP_THROW(RuntimeError,
             "dirichlet_grad: inputs must have matching dtype and shape");
  }
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(x.shape()), dt,
                             x.device());
  const int64_t n = out.numel();
  if (n == 0) return out;
  Tensor x_c = materializeForGraph(x);
  Tensor alpha_c = materializeForGraph(alpha);
  Tensor total_c = materializeForGraph(total);
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const std::string kernel =
      "dist_dirichlet_grad_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, x_c, alpha_c, total_c, out, numel_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(n));
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// Stateless Philox key derivation & uniform/normal fill
// ---------------------------------------------------------------------------

Tensor philox_key_split_kernel(const Tensor& key, int64_t num_splits) {
  check_philox_key(key, "_philox_key_split");
  if (num_splits <= 0) {
    TP_THROW(RuntimeError, "_philox_key_split: num_splits must be positive");
  }
  std::vector<int64_t> out_sizes;
  out_sizes.reserve(static_cast<size_t>(key.dim() + 1));
  out_sizes.push_back(num_splits);
  for (int64_t i = 0; i < key.dim(); ++i) out_sizes.push_back(key.size(i));
  Tensor out = Tensor::empty(out_sizes, key.dtype(), key.device());
  const int64_t num_keys = key.numel() / 2;
  if (num_keys == 0) return out;
  Tensor key_c = materializeForGraph(key);
  const uint64_t num_keys_u = static_cast<uint64_t>(num_keys);
  const uint64_t num_splits_u = static_cast<uint64_t>(num_splits);
  const uint64_t total = num_keys_u * num_splits_u;
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "philox_key_split_u64");
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, key_c, out, num_keys_u, num_splits_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(total));
    }
  });
  return out;
}

Tensor philox_key_fold_in_kernel(const Tensor& key, int64_t data) {
  check_philox_key(key, "_philox_key_fold_in");
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(key.shape()),
                             key.dtype(), key.device());
  const int64_t num_keys = key.numel() / 2;
  if (num_keys == 0) return out;
  Tensor key_c = materializeForGraph(key);
  const uint64_t num_keys_u = static_cast<uint64_t>(num_keys);
  const uint64_t data_u = static_cast<uint64_t>(data);
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "philox_key_fold_in_scalar_u64");
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, key_c, out, num_keys_u, data_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_keys));
    }
  });
  return out;
}

Tensor philox_key_fold_in_tensor_kernel(const Tensor& key, const Tensor& data) {
  check_philox_key(key, "_philox_key_fold_in");
  if (data.dtype() != DType::UInt64) {
    TP_THROW(RuntimeError, "_philox_key_fold_in: data must be UInt64");
  }
  if (data.numel() != 1) {
    TP_THROW(RuntimeError, "_philox_key_fold_in: data must be a single value");
  }
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(key.shape()),
                             key.dtype(), key.device());
  const int64_t num_keys = key.numel() / 2;
  if (num_keys == 0) return out;
  Tensor key_c = materializeForGraph(key);
  Tensor data_dev = (data.device() == key.device()) ? data : data.to(key.device());
  Tensor data_c = materializeForGraph(data_dev);
  const uint64_t num_keys_u = static_cast<uint64_t>(num_keys);
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "philox_key_fold_in_tensor_u64");
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, key_c, out, data_c, num_keys_u);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(num_keys));
    }
  });
  return out;
}

Tensor& philox_uniform_inplace_kernel(Tensor& self, const Tensor& key,
                                      double low, double high) {
  check_philox_dist_key(self, key, "_philox_uniform_");
  const int64_t n = self.numel();
  if (n == 0) return self;
  MpsFactoryNoGradGuard no_grad;
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(RuntimeError,
             "_philox_uniform_: only float32, float16, bfloat16 are supported "
             "on MPS");
  }
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  Tensor key_c = materializeForGraph(key);
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const uint64_t groups = (numel_u + 3ULL) / 4ULL;
  const float lo_f = static_cast<float>(low);
  const float hi_f = static_cast<float>(high);
  const std::string kernel = "philox_uniform_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, target, key_c, numel_u, lo_f, hi_f);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(groups));
    }
  });
  if (!direct) self.copy_(target);
  return self;
}

Tensor& philox_normal_inplace_kernel(Tensor& self, const Tensor& key,
                                     double mean, double std) {
  check_philox_dist_key(self, key, "_philox_normal_");
  const int64_t n = self.numel();
  if (n == 0) return self;
  MpsFactoryNoGradGuard no_grad;
  const DType dt = self.dtype();
  if (dt != DType::Float32 && dt != DType::Float16 && dt != DType::BFloat16) {
    TP_THROW(RuntimeError,
             "_philox_normal_: only float32, float16, bfloat16 are supported "
             "on MPS");
  }
  const bool direct = self.is_contiguous() && self.storage_offset() == 0;
  Tensor target = direct
                      ? self
                      : Tensor(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
  Tensor key_c = materializeForGraph(key);
  const uint64_t numel_u = static_cast<uint64_t>(n);
  const uint64_t groups = (numel_u + 3ULL) / 4ULL;
  const float mean_f = static_cast<float>(mean);
  const float std_f = static_cast<float>(std);
  const std::string kernel = "philox_normal_" + scalarToMetalTypeString(dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      mtl_setArgs(enc, target, key_c, numel_u, mean_f, std_f);
      mtl_dispatch1DJob(enc, pso, static_cast<NSUInteger>(groups));
    }
  });
  if (!direct) self.copy_(target);
  return self;
}

namespace {

Tensor empty_stub(const std::vector<int64_t>& size, std::optional<DType> dtype,
                  std::optional<Device> device, bool pin_memory) {
  return empty_kernel(size, resolve_factory_dtype(dtype),
                      device.value_or(Device(DeviceType::MPS)), pin_memory);
}

Tensor empty_memory_format_stub(const std::vector<int64_t>& size,
                                std::optional<DType> dtype,
                                std::optional<int64_t> layout,
                                std::optional<Device> device,
                                std::optional<bool> pin_memory,
                                std::optional<int64_t> memory_format) {
  if (layout.has_value() && *layout != 5) {
    TP_THROW(NotImplementedError,
             "empty is only implemented for strided (dense) layout tensors");
  }
  const DType dt = resolve_factory_dtype(dtype);
  Tensor out = empty_kernel(size, dt,
                            device.value_or(Device(DeviceType::MPS)),
                            pin_memory.value_or(false));
  const auto format = static_cast<MemoryFormat>(
      memory_format.value_or(static_cast<int64_t>(MemoryFormat::Contiguous)));
  TP_CHECK(format != MemoryFormat::Preserve,
           "empty: preserve memory format is unsupported");
  if (format == MemoryFormat::ChannelsLast ||
      format == MemoryFormat::ChannelsLast3d) {
    out = out.as_strided(size, get_channels_last_strides(size));
  }
  return out;
}

Tensor zeros_stub(const std::vector<int64_t>& size, std::optional<DType> dtype,
                  std::optional<Device> device, bool pin_memory) {
  return zeros_kernel(size, resolve_factory_dtype(dtype),
                      device.value_or(Device(DeviceType::MPS)), pin_memory);
}

Tensor ones_stub(const std::vector<int64_t>& size, std::optional<DType> dtype,
                 std::optional<Device> device, bool pin_memory) {
  return ones_kernel(size, resolve_factory_dtype(dtype),
                     device.value_or(Device(DeviceType::MPS)), pin_memory);
}

Tensor full_stub(const std::vector<int64_t>& size, const Scalar& fill_value,
                 DType dtype, std::optional<Device> device, bool pin_memory) {
  return full_kernel(size, fill_value, dtype,
                     device.value_or(Device(DeviceType::MPS)), pin_memory);
}

Tensor eye_stub(int64_t n, int64_t m, DType dtype,
                std::optional<Device> device) {
  return eye_kernel(n, m, dtype,
                    device.value_or(Device(DeviceType::MPS)));
}

Tensor arange_start_step_stub(const Scalar& start, const Scalar& end,
                              const Scalar& step, DType dtype,
                              std::optional<Device> device) {
  return arange_start_step_kernel(start, end, step, dtype,
                                  device.value_or(Device(DeviceType::MPS)));
}

Tensor arange_end_stub(const Scalar& end, DType dtype,
                       std::optional<Device> device) {
  return arange_kernel(end, dtype,
                       device.value_or(Device(DeviceType::MPS)));
}

Tensor linspace_stub(const Scalar& start, const Scalar& end, int64_t steps,
                     DType dtype, std::optional<Device> device) {
  return linspace_kernel(start, end, steps, dtype,
                         device.value_or(Device(DeviceType::MPS)));
}

Tensor logspace_stub(const Scalar& start, const Scalar& end, int64_t steps,
                     double base, DType dtype,
                     std::optional<Device> device) {
  return logspace_kernel(start, end, steps, base, dtype,
                         device.value_or(Device(DeviceType::MPS)));
}

Tensor rand_stub(const std::vector<int64_t>& size, std::optional<DType> dtype,
                 std::optional<Device> device) {
  return rand_kernel(size, resolve_factory_dtype(dtype),
                     device.value_or(Device(DeviceType::MPS)));
}

Tensor randn_stub(const std::vector<int64_t>& size, std::optional<DType> dtype,
                  std::optional<Device> device) {
  return randn_kernel(size, resolve_factory_dtype(dtype),
                      device.value_or(Device(DeviceType::MPS)));
}

Tensor randn_generator_stub(const std::vector<int64_t>& size,
                            std::optional<Generator> generator,
                            std::optional<DType> dtype,
                            std::optional<int64_t> layout,
                            std::optional<Device> device,
                            std::optional<bool> pin_memory) {
  if (layout.has_value() && *layout != 5) {
    TP_THROW(NotImplementedError,
             "randn is only implemented for strided (dense) layout tensors");
  }
  if (pin_memory.value_or(false)) {
    TP_THROW(RuntimeError, "pin_memory is only valid for CPU tensors");
  }
  return randn_kernel_with_gen(size, resolve_factory_dtype(dtype),
                               device.value_or(Device(DeviceType::MPS)),
                               std::move(generator));
}

Tensor randint_stub(int64_t low, int64_t high,
                    const std::vector<int64_t>& size, DType dtype,
                    std::optional<Device> device) {
  return randint_kernel(low, high, size, dtype,
                        device.value_or(Device(DeviceType::MPS)));
}

Tensor randperm_stub(int64_t n, DType dtype,
                     std::optional<Device> device) {
  return randperm_kernel(n, dtype,
                         device.value_or(Device(DeviceType::MPS)));
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(MPS, FactoryKernels) {
  m.impl("zeros", zeros_stub);
  m.impl("ones", ones_stub);
  m.impl("full", full_stub);
  m.impl("empty", empty_stub);
  m.impl("empty.memory_format", empty_memory_format_stub);
  m.impl("fill_.Scalar", fill_kernel);
  m.impl("zero_", zero_inplace_kernel);
  m.impl("empty_like", empty_like_kernel);
  m.impl("zeros_like", zeros_like_kernel);
  m.impl("ones_like", ones_like_kernel);
  m.impl("full_like", full_like_kernel);
  m.impl("eye", eye_stub);
  m.impl("arange", arange_start_step_stub);
  m.impl("arange.end", arange_end_stub);
  m.impl("linspace", linspace_stub);
  m.impl("logspace", logspace_stub);
  m.impl("rand", rand_stub);
  m.impl("randn", randn_stub);
  m.impl("randn.generator", randn_generator_stub);
  m.impl("randint", randint_stub);
  m.impl("randperm", randperm_stub);
  m.impl("rand_like", rand_like_kernel);
  m.impl("randn_like", randn_like_kernel);
  m.impl("randint_like", randint_like_kernel);
  m.impl("normal_", normal_inplace_kernel);
  m.impl("uniform_", uniform_inplace_kernel);
  m.impl("exponential_", exponential_inplace_kernel);
  m.impl("cauchy_", cauchy_inplace_kernel);
  m.impl("log_normal_", log_normal_inplace_kernel);
  m.impl("geometric_", geometric_inplace_kernel);
  m.impl("random_", random_inplace_kernel);
  m.impl("random_.from", random_from_inplace_kernel);
  m.impl("random_.to", random_to_inplace_kernel);
  m.impl("bernoulli", bernoulli_kernel);
  m.impl("bernoulli.p", bernoulli_p_kernel);
  m.impl("bernoulli.out", bernoulli_out_kernel);
  m.impl("bernoulli_.Tensor", bernoulli_tensor_inplace_kernel);
  m.impl("bernoulli_.float", bernoulli_scalar_inplace_kernel);
  m.impl("poisson", poisson_kernel);
  m.impl("binomial", binomial_kernel);
  m.impl("_standard_gamma", standard_gamma_kernel);
  m.impl("_standard_gamma_grad", standard_gamma_grad_kernel);
  m.impl("_sample_dirichlet", sample_dirichlet_kernel);
  m.impl("_dirichlet_grad", dirichlet_grad_kernel);
  m.impl("_philox_key_split", philox_key_split_kernel);
  m.impl("_philox_key_fold_in", philox_key_fold_in_kernel);
  m.impl("_philox_key_fold_in.Tensor", philox_key_fold_in_tensor_kernel);
  m.impl("_philox_uniform_", philox_uniform_inplace_kernel);
  m.impl("_philox_normal_", philox_normal_inplace_kernel);
}

} // namespace mps
} // namespace tensorplay
