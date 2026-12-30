#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "GradMode.h"
#include "OutWrite.h"

#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"

#include <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace ops = tpx::ops;

static inline MetalShaderLibrary& lib() {
  return MetalShaderLibrary::getBundledLibrary();
}

namespace {

struct MpsIndexNoGradGuard {
  bool prev;
  MpsIndexNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~MpsIndexNoGradGuard() {
    GradMode::set_enabled(prev);
  }
};

int64_t wrap_dim(int64_t dim, int64_t ndim) {
  if (ndim == 0) return 0;
  int64_t d = dim;
  if (d < 0) d += ndim;
  if (d < 0 || d >= ndim) {
    TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
             -ndim, ", ", ndim - 1, "], but got ", dim, ")");
  }
  return d;
}

// Returns a contiguous int64 copy of `index`. Short indices are checked on the
// host; longer ones are checked inside the access kernel itself, which reports
// a bad entry into the stream's error buffer while reading the index for the
// access. The access kernels wrap and clamp, so an entry that is still in
// flight while the report is pending stays inside the storage.
Tensor normalize_index(const Tensor& index, int64_t dim_size) {
  Tensor idx = index;
  if (idx.dtype() != DType::Int64) {
    idx = idx.to(DType::Int64);
  }
  idx = materializeForGraph(idx);
  const int64_t n = idx.numel();
  if (n == 0) {
    return idx;
  }
  constexpr int64_t kHostScanLimit = 4096;
  // The scan reads shared storage from the host, so it is only safe while no
  // work that may write those bytes is in flight. A busy stream leaves the
  // entries to the access kernel, which reports the same error as it reads
  // them; draining the stream here instead would serialize every call in a
  // chain of back-to-back accesses.
  if (n <= kHostScanLimit && !getCurrentMPSStream()->hasPendingWork()) {
    const int64_t* p = idx.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) {
      const int64_t v = p[i];
      if (v < -dim_size || v >= dim_size) {
        TP_THROW(IndexError, "index ", v, " is out of bounds for dimension ",
                 dim_size);
      }
    }
    return idx;
  }
  return idx;
}

// Reports an out-of-range entry for a result with no elements for the access
// kernel to visit. The report goes onto the stream right before the wait that
// raises it.
void dispatch_bounds_check(const Tensor& idx, int64_t dim_size) {
  Tensor idx_c = materializeForGraph(idx);
  const std::string kernel =
      "index_bounds_check_" + scalarToMetalTypeString(idx_c.dtype());
  auto pso = lib().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, idx_c, dim_size, stream->errorBuffer());
      mtl_dispatch1DJob(encoder, pso,
                        static_cast<NSUInteger>(idx_c.numel()));
    }
  });
}

// Dispatches a dense indexing kernel that reads one element of `input` per
// output element. The grid is (inner, indexed dim, outer), the layout the
// kernels address directly. The kernels also report an out-of-range index
// entry into the stream's error buffer as they read it.
void dispatch_indexing(const std::string& kernel, const Tensor& output,
                       const Tensor& input, const Tensor& index,
                       int64_t inner, int64_t dim_size, int64_t idx_dim,
                       int64_t length) {
  Tensor in_c = materializeForGraph(input);
  Tensor idx_c = materializeForGraph(index);
  auto pso = lib().getPipelineStateForFunc(kernel);
  const int64_t outer = length / (inner * idx_dim);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, in_c, idx_c, inner, dim_size, idx_dim,
                  stream->errorBuffer());
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(inner),
                        static_cast<NSUInteger>(idx_dim),
                        static_cast<NSUInteger>(outer));
    }
  });
}

// Dispatches the byte-wise index_select when the row span and both base
// addresses admit a 16-, 8- or 4-byte unit; returns false when the row has to
// be copied one element at a time.
bool dispatch_index_select_wide(const Tensor& output, const Tensor& input,
                                const Tensor& index, int64_t inner,
                                int64_t dim_size, int64_t idx_dim) {
  Tensor in_c = materializeForGraph(input);
  Tensor idx_c = materializeForGraph(index);
  const int64_t row_bytes = inner * output.itemsize();
  const uintptr_t src_bits = reinterpret_cast<uintptr_t>(in_c.data_ptr());
  const uintptr_t dst_bits = reinterpret_cast<uintptr_t>(output.data_ptr());
  int64_t unit = 0;
  id<MTLComputePipelineState> pso = nil;
  if (row_bytes % 16 == 0 && ((src_bits | dst_bits) & 15) == 0) {
    unit = 16;
    static id<MTLComputePipelineState> pso16 =
        lib().getPipelineStateForFunc("index_select_vec16_long");
    pso = pso16;
  } else if (row_bytes % 8 == 0 && ((src_bits | dst_bits) & 7) == 0) {
    unit = 8;
    static id<MTLComputePipelineState> pso8 =
        lib().getPipelineStateForFunc("index_select_vec8_long");
    pso = pso8;
  } else if (row_bytes % 4 == 0 && ((src_bits | dst_bits) & 3) == 0) {
    unit = 4;
    static id<MTLComputePipelineState> pso4 =
        lib().getPipelineStateForFunc("index_select_vec4_long");
    pso = pso4;
  }
  if (unit == 0) {
    return false;
  }
  const int64_t units = row_bytes / unit;
  const int64_t outer = output.numel() / (inner * idx_dim);
  constexpr int64_t kMaxGrid =
      static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
  if (units > kMaxGrid || idx_dim > kMaxGrid || outer > kMaxGrid) {
    return false;
  }
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, in_c, idx_c, units, dim_size, idx_dim,
                  stream->errorBuffer());
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(units),
                        static_cast<NSUInteger>(idx_dim),
                        static_cast<NSUInteger>(outer));
    }
  });
  return true;
}

// Dispatches the byte-wise index_copy when the row span and both base
// addresses admit a 16-, 8- or 4-byte unit; returns false when the row has to
// be copied one element at a time.
bool dispatch_index_copy_wide(const Tensor& output, const Tensor& src,
                              const Tensor& index, int64_t inner,
                              int64_t out_dim, int64_t idx_dim) {
  Tensor src_c = materializeForGraph(src);
  Tensor idx_c = materializeForGraph(index);
  const int64_t row_bytes = inner * output.itemsize();
  const uintptr_t src_bits = reinterpret_cast<uintptr_t>(src_c.data_ptr());
  const uintptr_t dst_bits = reinterpret_cast<uintptr_t>(output.data_ptr());
  const char* suffix = nullptr;
  int64_t unit = 0;
  if (row_bytes % 16 == 0 && ((src_bits | dst_bits) & 15) == 0) {
    unit = 16;
    suffix = "16";
  } else if (row_bytes % 8 == 0 && ((src_bits | dst_bits) & 7) == 0) {
    unit = 8;
    suffix = "8";
  } else if (row_bytes % 4 == 0 && ((src_bits | dst_bits) & 3) == 0) {
    unit = 4;
    suffix = "4";
  }
  if (unit == 0) {
    return false;
  }
  const int64_t units = row_bytes / unit;
  const int64_t outer = src_c.numel() / (inner * idx_dim);
  constexpr int64_t kMaxGrid =
      static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
  if (units > kMaxGrid || idx_dim > kMaxGrid || outer > kMaxGrid) {
    return false;
  }
  const std::string kernel =
      std::string("index_copy_vec") + suffix + "_long";
  auto pso = lib().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, src_c, idx_c, units, out_dim, idx_dim,
                  stream->errorBuffer());
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(units),
                        static_cast<NSUInteger>(idx_dim),
                        static_cast<NSUInteger>(outer));
    }
  });
  return true;
}

// Dispatches the scalar-value scatter (or 1D-index fill) kernel. `value` is
// converted to the output's dtype on the host so the shader reads the right
// byte width.
template <typename T>
void dispatch_scatter_value(const std::string& kernel, const Tensor& output,
                            T value, const Tensor& index, int64_t inner,
                            int64_t out_dim, int64_t idx_dim,
                            int64_t outer = -1) {
  Tensor idx_c = materializeForGraph(index);
  auto pso = lib().getPipelineStateForFunc(kernel);
  const int64_t n_outer =
      (outer >= 0) ? outer : (idx_c.numel() / (inner * idx_dim));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, output, value, idx_c, inner, out_dim, idx_dim,
                  stream->errorBuffer());
      mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(inner),
                        static_cast<NSUInteger>(idx_dim),
                        static_cast<NSUInteger>(n_outer));
    }
  });
}

// Dispatches the elementwise masked fill over two matching-shape tensors.
template <typename T>
void dispatch_masked_fill(const Tensor& out, const Tensor& mask,
                          const Tensor& input, T value) {
  Tensor mask_c = materializeForGraph(mask);
  Tensor in_c = materializeForGraph(input);
  auto pso = lib().getPipelineStateForFunc(
      "masked_fill_scalar_" + scalarToMetalTypeString(out.dtype()));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, out, mask_c, in_c, value);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(out.numel()));
    }
  });
}

} // namespace

// ---------------------------------------------------------------------------
// masked_fill / masked_fill_
// ---------------------------------------------------------------------------

Tensor masked_fill_kernel(const Tensor& self, const Tensor& mask,
                          const Scalar& value) {
  if (mask.dtype() != DType::Bool) {
    TP_THROW(TypeError, "masked_fill only supports boolean masks");
  }
  const std::vector<int64_t> self_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  // A mask that already has the input's shape needs no broadcast: one thread
  // selects one element.
  if (self.device().is_mps() && mask.device().is_mps() &&
      static_cast<std::vector<int64_t>>(mask.shape()) == self_shape) {
    Tensor self_c = materializeForGraph(self);
    Tensor mask_c = materializeForGraph(mask);
    Tensor result = Tensor(self_shape, self.dtype(), self.device());
    if (result.numel() == 0) {
      return result;
    }
    switch (self.dtype()) {
      case DType::Float32:
        dispatch_masked_fill(result, mask_c, self_c, value.to<float>());
        return result;
      case DType::Float16:
        dispatch_masked_fill(result, mask_c, self_c, value.to<Half>());
        return result;
      case DType::BFloat16:
        dispatch_masked_fill(result, mask_c, self_c, value.to<BFloat16>());
        return result;
      case DType::Int64:
        dispatch_masked_fill(result, mask_c, self_c, value.to<int64_t>());
        return result;
      case DType::Int32:
        dispatch_masked_fill(result, mask_c, self_c, value.to<int32_t>());
        return result;
      case DType::Int16:
        dispatch_masked_fill(result, mask_c, self_c, value.to<int16_t>());
        return result;
      case DType::Int8:
        dispatch_masked_fill(result, mask_c, self_c, value.to<int8_t>());
        return result;
      case DType::UInt8:
        dispatch_masked_fill(result, mask_c, self_c, value.to<uint8_t>());
        return result;
      case DType::Bool:
        dispatch_masked_fill(result, mask_c, self_c, value.to<bool>());
        return result;
      default:
        break;
    }
  }
  Tensor value_t = Tensor::full({}, value, self.dtype(), self.device());
  return whereOp(mask, value_t, self);
}

Tensor& masked_fill__kernel(Tensor& self, const Tensor& mask,
                            const Scalar& value) {
  Tensor r = masked_fill_kernel(self, mask, value);
  self.copy_(r);
  return self;
}

Tensor masked_fill_tensor_kernel(const Tensor& self, const Tensor& mask,
                                 const Tensor& value) {
  if (mask.dtype() != DType::Bool) {
    TP_THROW(TypeError, "masked_fill only supports boolean masks");
  }
  if (value.dim() != 0) {
    TP_THROW(RuntimeError,
             "masked_fill only supports a 0-dimensional value tensor, but got tensor with ",
             value.dim(), " dimension(s).");
  }
  // Keep 0-d MPS value tensors entirely on GPU to avoid a `.item()` host sync.
  if (value.device().is_mps() && self.device().is_mps() &&
      mask.device().is_mps()) {
    Tensor v =
        (value.dtype() == self.dtype()) ? value : value.to(self.dtype());
    return whereOp(mask, v, self);
  }
  return masked_fill_kernel(self, mask, value.item());
}

Tensor& masked_fill_tensor__kernel(Tensor& self, const Tensor& mask,
                                   const Tensor& value) {
  Tensor r = masked_fill_tensor_kernel(self, mask, value);
  self.copy_(r);
  return self;
}

// ---------------------------------------------------------------------------
// index_select
// ---------------------------------------------------------------------------

Tensor index_select_kernel(const Tensor& self, int64_t dim,
                           const Tensor& index) {
  const int64_t nd = self.dim();
  dim = wrap_dim(dim, nd);
  Tensor idx = index;
  if (idx.dim() == 0) {
    idx = idx.reshape({1});
  } else if (idx.dim() != 1) {
    TP_THROW(IndexError, "index_select(): index should be a vector");
  }
  Tensor idx_c = normalize_index(idx, self.size(dim));
  const int64_t n_idx = idx_c.numel();
  const int64_t row = self.size(dim);

  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  out_shape[dim] = n_idx;
  Tensor result = Tensor::empty(out_shape, self.dtype(), self.device());
  if (result.numel() == 0) {
    return result;
  }
  Tensor self_c = materializeForGraph(self);
  // With the indexed dimension empty and n_idx > 0 (since result.numel() > 0),
  // every entry is unconditionally out of bounds for dimension 0.
  if (self.numel() == 0) {
    TP_THROW(IndexError, "index is out of bounds for dimension ", row);
  }
  int64_t inner = 1;
  for (int64_t i = dim + 1; i < nd; ++i) {
    inner *= self.size(i);
  }
  if (!dispatch_index_select_wide(result, self_c, idx_c, inner, row, n_idx)) {
    const std::string kernel =
        "index_select_dense_" + scalarToMetalTypeString(result.dtype()) +
        "_long";
    dispatch_indexing(kernel, result, self_c, idx_c, inner, row, n_idx,
                      result.numel());
  }
  return result;
}

// ---------------------------------------------------------------------------
// index_copy / index_copy_
// ---------------------------------------------------------------------------

void index_copy_impl(Tensor& dst, int64_t dim, const Tensor& index,
                     const Tensor& source) {
  const int64_t nd = dst.dim();
  dim = wrap_dim(dim, nd);
  Tensor idx = index;
  if (idx.dim() == 0) {
    idx = idx.reshape({1});
  } else if (idx.dim() != 1) {
    TP_THROW(IndexError, "index_copy(): index should be a 1D tensor");
  }
  const int64_t n_idx = idx.numel();
  if (source.dim() != nd) {
    TP_THROW(RuntimeError,
             "index_copy(): source and self must have the same number of "
             "dimensions");
  }
  for (int64_t i = 0; i < nd; ++i) {
    const int64_t expected = (i == dim) ? n_idx : dst.size(i);
    if (source.size(i) != expected) {
      TP_THROW(RuntimeError, "index_copy(): source size mismatch at dim ", i,
               " (expected ", expected, ", got ", source.size(i), ")");
    }
  }
  Tensor idx_c = normalize_index(idx, dst.size(dim));
  if (n_idx == 0) {
    return;
  }
  const int64_t out_dim = dst.size(dim);
  if (dst.numel() == 0) {
    if (out_dim == 0) {
      TP_THROW(IndexError, "index is out of bounds for dimension 0");
    }
    dispatch_bounds_check(idx_c, out_dim);
    return;
  }
  Tensor src_cast =
      (source.dtype() == dst.dtype()) ? source : source.to(dst.dtype());
  Tensor src_c = materializeForGraph(src_cast);
  int64_t inner = 1;
  for (int64_t i = dim + 1; i < nd; ++i) {
    inner *= dst.size(i);
  }
  if (!dispatch_index_copy_wide(dst, src_c, idx_c, inner, out_dim, n_idx)) {
    const std::string kernel =
        "index_copy_dense_" + scalarToMetalTypeString(dst.dtype()) + "_long";
    dispatch_indexing(kernel, dst, src_c, idx_c, inner, out_dim, n_idx,
                      src_c.numel());
  }
}

Tensor index_copy_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                         const Tensor& source) {
  Tensor result = self.clone();
  index_copy_impl(result, dim, index, source);
  return result;
}

Tensor& index_copy_inplace_kernel(Tensor& self, int64_t dim,
                                  const Tensor& index, const Tensor& source) {
  if (self.is_contiguous() && self.storage_offset() == 0) {
    index_copy_impl(self, dim, index, source);
  } else {
    Tensor c = self.clone();
    index_copy_impl(c, dim, index, source);
    self.copy_(c);
  }
  return self;
}

// ---------------------------------------------------------------------------
// gather
// ---------------------------------------------------------------------------

// Returns a 1D view of `index` along dim 0 when `dim == 0`, `nd >= 2`, and
// `index` is broadcast (stride == 0) across all trailing dimensions `1..nd-1`
// with sizes matching `ref` on those trailing dimensions.
std::optional<Tensor> try_collapse_broadcast_inner_dim0(
    const Tensor& ref, int64_t dim, const Tensor& index) {
  const int64_t nd = ref.dim();
  if (dim != 0 || nd < 2 || index.dim() != nd) {
    return std::nullopt;
  }
  for (int64_t i = 1; i < nd; ++i) {
    if (index.size(i) != ref.size(i) || index.stride(i) != 0) {
      return std::nullopt;
    }
  }
  Tensor idx_1d = index;
  for (int64_t i = nd - 1; i >= 1; --i) {
    idx_1d = idx_1d.select(i, 0);
  }
  return idx_1d;
}

// Forward declaration so scatter_impl can fast-path broadcast-inner dim-0 adds.
void index_add_impl(Tensor& dst, int64_t dim, const Tensor& index,
                    const Tensor& source);

Tensor gather_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
  const int64_t nd = self.dim();
  dim = wrap_dim(dim, nd);
  if (index.dim() != nd) {
    TP_THROW(IndexError,
             "Index must have same number of dimensions as input tensor");
  }
  for (int64_t i = 0; i < nd; ++i) {
    if (i != dim && index.size(i) > self.size(i)) {
      TP_THROW(IndexError, "Size does not match at dimension ", i);
    }
  }
  // Fast path: broadcast-inner dim-0 gather (e.g. GNN edge_dst.expand(E,H,D))
  // avoids expanding and copying the index tensor by routing to vectorized
  // index_select directly.
  if (auto idx_1d = try_collapse_broadcast_inner_dim0(self, dim, index)) {
    return index_select_kernel(self, 0, *idx_1d);
  }
  Tensor idx_c = normalize_index(index, self.size(dim));
  Tensor self_view = self;
  for (int64_t i = 0; i < nd; ++i) {
    if (i != dim && idx_c.size(i) < self_view.size(i)) {
      self_view = self_view.narrow(i, 0, idx_c.size(i));
    }
  }
  Tensor self_c = materializeForGraph(self_view);
  Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(idx_c.shape()),
                                self.dtype(), self.device());
  if (result.numel() == 0) {
    return result;
  }
  int64_t idx_inner = 1;
  for (int64_t i = dim + 1; i < nd; ++i) {
    idx_inner *= idx_c.size(i);
  }
  const int64_t idx_dim = idx_c.size(dim);
  const int64_t self_dim = self.size(dim);
  const std::string kernel =
      "gather_dense_" + scalarToMetalTypeString(result.dtype()) + "_long";
  dispatch_indexing(kernel, result, self_c, idx_c, idx_inner, self_dim,
                    idx_dim, result.numel());
  return result;
}

// ---------------------------------------------------------------------------
// scatter / scatter_add
// ---------------------------------------------------------------------------

enum class ScatterMode { Assign, Add, Amax, Amin, Prod };

// Broadcasts two shapes according to right-aligned broadcasting rules.
std::vector<int64_t> broadcast_shapes_mps(const std::vector<int64_t>& a,
                                          const std::vector<int64_t>& b) {
  const size_t nd = std::max(a.size(), b.size());
  std::vector<int64_t> out(nd, 1);
  for (size_t i = 0; i < nd; ++i) {
    const int64_t da = (i < a.size()) ? a[a.size() - 1 - i] : 1;
    const int64_t db = (i < b.size()) ? b[b.size() - 1 - i] : 1;
    if (da != db && da != 1 && db != 1) {
      TP_THROW(RuntimeError,
               "The size of tensor a (", da,
               ") must match the size of tensor b (", db,
               ") at non-singleton dimension ", nd - 1 - i);
    }
    out[nd - 1 - i] = (da == 1) ? db : da;
  }
  return out;
}

// Slices `src` to `target_shape` along every dim where `src` is wider than
// `target_shape` and casts to `dst_dtype`.
Tensor align_scatter_src(const Tensor& src,
                         const std::vector<int64_t>& target_shape,
                         DType dst_dtype) {
  Tensor s = src;
  for (int64_t d = 0; d < static_cast<int64_t>(target_shape.size()); ++d) {
    if (s.size(d) > target_shape[d]) {
      s = s.narrow(d, 0, target_shape[d]);
    }
  }
  if (s.dtype() != dst_dtype) {
    s = s.to(dst_dtype);
  }
  return materializeForGraph(s);
}

// Applies scatter with source values from `src` (or a constant `value` when
// `src` is undefined) into `result`, walking the index tensor on the GPU.
void scatter_impl(Tensor& result, int64_t dim, const Tensor& index,
                  const Tensor* src, const Scalar* value, ScatterMode mode) {
  const int64_t nd = result.dim();
  dim = wrap_dim(dim, nd);
  if (index.dim() != nd) {
    TP_THROW(RuntimeError,
             "scatter: index must have the same number of dimensions as self");
  }
  // Fast path: broadcast-inner dim-0 scatter (e.g. GNN
  // edge_dst.view(E,1,1).expand(E,H,D) or edge_dst.unsqueeze(1).expand(E,H))
  // routes straight to 1D-index Metal kernels without materializing an E*H*D
  // copy of the index buffer.
  if (auto idx_1d = try_collapse_broadcast_inner_dim0(result, dim, index)) {
    const int64_t self_dim = result.size(0);
    const int64_t n_idx = idx_1d->numel();
    int64_t inner = 1;
    for (int64_t i = 1; i < nd; ++i) {
      inner *= result.size(i);
    }
    if (mode == ScatterMode::Add && src != nullptr) {
      const std::vector<int64_t> idx_shape =
          static_cast<std::vector<int64_t>>(index.shape());
      Tensor src_c = align_scatter_src(*src, idx_shape, result.dtype());
      index_add_impl(result, 0, *idx_1d, src_c);
      return;
    }
    if (mode == ScatterMode::Assign && value != nullptr) {
      Tensor idx_c = normalize_index(*idx_1d, self_dim);
      if (n_idx == 0) {
        return;
      }
      if (result.numel() == 0) {
        if (self_dim == 0) {
          TP_THROW(IndexError, "index is out of bounds for dimension 0");
        }
        dispatch_bounds_check(idx_c, self_dim);
        return;
      }
      const std::string suffix = scalarToMetalTypeString(result.dtype());
      const std::string kernel = "index_set_dense_value_" + suffix + "_long";
      switch (result.dtype()) {
        case DType::Float32:
          dispatch_scatter_value(kernel, result, value->to<float>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::Float16:
          dispatch_scatter_value(kernel, result, value->to<Half>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::BFloat16:
          dispatch_scatter_value(kernel, result, value->to<BFloat16>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::Int64:
          dispatch_scatter_value(kernel, result, value->to<int64_t>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::Int32:
          dispatch_scatter_value(kernel, result, value->to<int32_t>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::Int16:
          dispatch_scatter_value(kernel, result, value->to<int16_t>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::Int8:
          dispatch_scatter_value(kernel, result, value->to<int8_t>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::UInt8:
          dispatch_scatter_value(kernel, result, value->to<uint8_t>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        case DType::Bool:
          dispatch_scatter_value(kernel, result, value->to<bool>(), idx_c,
                                 inner, self_dim, n_idx, /*outer=*/1);
          return;
        default:
          break;
      }
    }
    if ((mode == ScatterMode::Amax || mode == ScatterMode::Amin ||
         mode == ScatterMode::Prod) &&
        src != nullptr) {
      Tensor idx_c = normalize_index(*idx_1d, self_dim);
      if (n_idx == 0) {
        return;
      }
      if (result.numel() == 0) {
        if (self_dim == 0) {
          TP_THROW(IndexError, "index is out of bounds for dimension 0");
        }
        dispatch_bounds_check(idx_c, self_dim);
        return;
      }
      const std::vector<int64_t> idx_shape =
          static_cast<std::vector<int64_t>>(index.shape());
      Tensor src_c = align_scatter_src(*src, idx_shape, result.dtype());
      const std::string suffix = scalarToMetalTypeString(result.dtype());
      const std::string kernel =
          (mode == ScatterMode::Amax)
              ? ("index_reduce_amax_dense_" + suffix + "_long")
              : ((mode == ScatterMode::Amin)
                     ? ("index_reduce_amin_dense_" + suffix + "_long")
                     : ("index_reduce_prod_dense_" + suffix + "_long"));
      dispatch_indexing(kernel, result, src_c, idx_c, inner, self_dim, n_idx,
                        src_c.numel());
      return;
    }
  }
  Tensor idx_c = normalize_index(index, result.size(dim));
  if (idx_c.numel() == 0) {
    return;
  }
  const int64_t self_dim = result.size(dim);
  // If the indexed dimension is empty while idx_c is non-empty, every index is
  // unconditionally out of bounds; otherwise queue the GPU bounds check on the
  // stream's error buffer without stalling the host.
  if (result.numel() == 0) {
    if (self_dim == 0) {
      TP_THROW(IndexError, "index is out of bounds for dimension 0");
    }
    dispatch_bounds_check(idx_c, self_dim);
    return;
  }

  // If `index` is narrower than `result` along any non-`dim` axis, narrow
  // `result` to the matching subview so the dense 3D grid matches exact strides.
  bool need_subview = false;
  for (int64_t i = 0; i < nd; ++i) {
    if (i != dim && idx_c.size(i) != result.size(i)) {
      if (idx_c.size(i) > result.size(i)) {
        TP_THROW(IndexError, "scatter: index size at dim ", i,
                 " exceeds self size");
      }
      need_subview = true;
    }
  }
  if (need_subview) {
    Tensor sub = result;
    for (int64_t i = 0; i < nd; ++i) {
      if (i != dim && idx_c.size(i) < sub.size(i)) {
        sub = sub.narrow(i, 0, idx_c.size(i));
      }
    }
    Tensor sub_c = sub.clone();
    scatter_impl(sub_c, dim, idx_c, src, value, mode);
    sub.copy_(sub_c);
    return;
  }

  int64_t idx_inner = 1;
  for (int64_t i = dim + 1; i < nd; ++i) {
    idx_inner *= idx_c.size(i);
  }
  const int64_t idx_dim = idx_c.size(dim);
  const std::string suffix = scalarToMetalTypeString(result.dtype());

  if (mode == ScatterMode::Assign && value != nullptr) {
    const std::string kernel = "scatter_set_dense_value_" + suffix + "_long";
    switch (result.dtype()) {
      case DType::Float32:
        dispatch_scatter_value(kernel, result, value->to<float>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::Float16:
        dispatch_scatter_value(kernel, result, value->to<Half>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::BFloat16:
        dispatch_scatter_value(kernel, result, value->to<BFloat16>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::Int64:
        dispatch_scatter_value(kernel, result, value->to<int64_t>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::Int32:
        dispatch_scatter_value(kernel, result, value->to<int32_t>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::Int16:
        dispatch_scatter_value(kernel, result, value->to<int16_t>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::Int8:
        dispatch_scatter_value(kernel, result, value->to<int8_t>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::UInt8:
        dispatch_scatter_value(kernel, result, value->to<uint8_t>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      case DType::Bool:
        dispatch_scatter_value(kernel, result, value->to<bool>(), idx_c,
                               idx_inner, self_dim, idx_dim);
        return;
      default:
        break;
    }
  } else {
    const std::vector<int64_t> idx_shape =
        static_cast<std::vector<int64_t>>(idx_c.shape());
    Tensor src_c = align_scatter_src(*src, idx_shape, result.dtype());
    std::string kernel;
    switch (mode) {
      case ScatterMode::Assign:
        kernel = "scatter_set_dense_" + suffix + "_long";
        break;
      case ScatterMode::Add:
        kernel = "scatter_add_dense_" + suffix + "_long";
        break;
      case ScatterMode::Amax:
        kernel = "scatter_reduce_amax_dense_" + suffix + "_long";
        break;
      case ScatterMode::Amin:
        kernel = "scatter_reduce_amin_dense_" + suffix + "_long";
        break;
      case ScatterMode::Prod:
        kernel = "scatter_reduce_prod_dense_" + suffix + "_long";
        break;
    }
    dispatch_indexing(kernel, result, src_c, idx_c, idx_inner, self_dim,
                      idx_dim, idx_c.numel());
    return;
  }
  TP_THROW(RuntimeError,
           "scatter: unsupported dtype for the MPS shader: ",
           toString(result.dtype()));
}

Tensor scatter_src_kernel(const Tensor& self, int64_t dim,
                          const Tensor& index, const Tensor& src) {
  Tensor result = self.clone();
  scatter_impl(result, dim, index, &src, nullptr, ScatterMode::Assign);
  return result;
}

Tensor scatter_value_kernel(const Tensor& self, int64_t dim,
                            const Tensor& index, const Scalar& value) {
  Tensor result = self.clone();
  scatter_impl(result, dim, index, nullptr, &value, ScatterMode::Assign);
  return result;
}

Tensor& scatter_inplace_src_kernel(Tensor& self, int64_t dim,
                                   const Tensor& index, const Tensor& src) {
  if (self.is_contiguous() && self.storage_offset() == 0) {
    scatter_impl(self, dim, index, &src, nullptr, ScatterMode::Assign);
  } else {
    Tensor c = self.clone();
    scatter_impl(c, dim, index, &src, nullptr, ScatterMode::Assign);
    self.copy_(c);
  }
  return self;
}

Tensor& scatter_inplace_value_kernel(Tensor& self, int64_t dim,
                                     const Tensor& index,
                                     const Scalar& value) {
  if (self.is_contiguous() && self.storage_offset() == 0) {
    scatter_impl(self, dim, index, nullptr, &value, ScatterMode::Assign);
  } else {
    Tensor c = self.clone();
    scatter_impl(c, dim, index, nullptr, &value, ScatterMode::Assign);
    self.copy_(c);
  }
  return self;
}

Tensor scatter_add_kernel(const Tensor& self, int64_t dim,
                          const Tensor& index, const Tensor& src) {
  Tensor result = self.clone();
  scatter_impl(result, dim, index, &src, nullptr, ScatterMode::Add);
  return result;
}

Tensor& scatter_add_inplace_kernel(Tensor& self, int64_t dim,
                                   const Tensor& index, const Tensor& src) {
  MpsIndexNoGradGuard no_grad;
  if (self.is_contiguous() && self.storage_offset() == 0) {
    scatter_impl(self, dim, index, &src, nullptr, ScatterMode::Add);
  } else {
    Tensor c = self.clone();
    scatter_impl(c, dim, index, &src, nullptr, ScatterMode::Add);
    self.copy_(c);
  }
  return self;
}

// ---------------------------------------------------------------------------
// index_add / index_add_
// ---------------------------------------------------------------------------

void index_add_impl(Tensor& dst, int64_t dim, const Tensor& index,
                    const Tensor& source) {
  const int64_t nd = dst.dim();
  dim = wrap_dim(dim, nd);
  Tensor idx = index;
  if (idx.dim() == 0) {
    idx = idx.reshape({1});
  } else if (idx.dim() != 1) {
    TP_THROW(IndexError, "index_add(): index should be a 1D tensor");
  }
  const int64_t n_idx = idx.numel();
  Tensor src_aligned = source;
  if (src_aligned.dim() == 0) {
    std::vector<int64_t> expected_shape =
        static_cast<std::vector<int64_t>>(dst.shape());
    if (nd > 0) {
      expected_shape[dim] = n_idx;
    }
    src_aligned = src_aligned.expand(expected_shape);
  } else {
    if (src_aligned.dim() != nd) {
      TP_THROW(RuntimeError,
               "index_add(): source and self must have the same number of "
               "dimensions");
    }
    for (int64_t i = 0; i < nd; ++i) {
      const int64_t expected = (i == dim) ? n_idx : dst.size(i);
      if (src_aligned.size(i) != expected) {
        TP_THROW(RuntimeError, "index_add(): source size mismatch at dim ", i,
                 " (expected ", expected, ", got ", src_aligned.size(i), ")");
      }
    }
  }
  Tensor idx_c = normalize_index(idx, dst.size(dim));
  if (n_idx == 0) {
    return;
  }
  const int64_t out_dim = dst.size(dim);
  if (dst.numel() == 0) {
    if (out_dim == 0) {
      TP_THROW(IndexError, "index is out of bounds for dimension 0");
    }
    dispatch_bounds_check(idx_c, out_dim);
    return;
  }
  Tensor src_cast = (src_aligned.dtype() == dst.dtype())
      ? src_aligned
      : src_aligned.to(dst.dtype());
  Tensor src_c = materializeForGraph(src_cast);
  int64_t inner = 1;
  for (int64_t i = dim + 1; i < nd; ++i) {
    inner *= dst.size(i);
  }
  // Paired 16-bit atomic path eliminates adjacent-column 32-bit CAS collisions
  // for half/bfloat when inner is even and both base pointers are 4B-aligned.
  if ((dst.dtype() == DType::Float16 || dst.dtype() == DType::BFloat16) &&
      (inner & 1) == 0 && inner > 0) {
    const uintptr_t src_bits = reinterpret_cast<uintptr_t>(src_c.data_ptr());
    const uintptr_t dst_bits = reinterpret_cast<uintptr_t>(dst.data_ptr());
    if (((src_bits | dst_bits) & 3u) == 0u) {
      const int64_t inner_pairs = inner / 2;
      const int64_t outer = src_c.numel() / (inner * n_idx);
      constexpr int64_t kMaxGrid =
          static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
      if (inner_pairs <= kMaxGrid && n_idx <= kMaxGrid && outer <= kMaxGrid) {
        static id<MTLComputePipelineState> pso_half =
            lib().getPipelineStateForFunc("index_add_pair16_half_long");
        static id<MTLComputePipelineState> pso_bf16 =
            lib().getPipelineStateForFunc("index_add_pair16_bfloat_long");
        id<MTLComputePipelineState> pso =
            (dst.dtype() == DType::Float16) ? pso_half : pso_bf16;
        MPSStream* stream = getCurrentMPSStream();
        run_serialized(stream->queue(), ^() {
          @autoreleasepool {
            auto encoder = stream->commandEncoder();
            [encoder setComputePipelineState:pso];
            mtl_setArgs(encoder, dst, src_c, idx_c, inner_pairs, out_dim, n_idx,
                        stream->errorBuffer());
            mtl_dispatch3DJob(encoder, pso, static_cast<NSUInteger>(inner_pairs),
                              static_cast<NSUInteger>(n_idx),
                              static_cast<NSUInteger>(outer));
          }
        });
        return;
      }
    }
  }
  const std::string kernel =
      "index_add_dense_" + scalarToMetalTypeString(dst.dtype()) + "_long";
  dispatch_indexing(kernel, dst, src_c, idx_c, inner, out_dim, n_idx,
                    src_c.numel());
}

Tensor index_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                        const Tensor& source) {
  Tensor result = self.clone();
  index_add_impl(result, dim, index, source);
  return result;
}

Tensor& index_add_inplace_kernel(Tensor& self, int64_t dim,
                                 const Tensor& index, const Tensor& source) {
  MpsIndexNoGradGuard no_grad;
  if (self.is_contiguous() && self.storage_offset() == 0) {
    index_add_impl(self, dim, index, source);
  } else {
    Tensor c = self.clone();
    index_add_impl(c, dim, index, source);
    self.copy_(c);
  }
  return self;
}

// ---------------------------------------------------------------------------
// scatter_reduce / index_reduce
// ---------------------------------------------------------------------------

Scalar scatter_reduce_identity(DType dt, const std::string& reduce) {
  if (reduce == "sum" || reduce == "mean") {
    return Scalar(0);
  }
  if (reduce == "prod") {
    return Scalar(1);
  }
  const bool is_amax = (reduce == "amax");
  switch (dt) {
    case DType::Float32:
    case DType::Float16:
    case DType::BFloat16:
      return Scalar(is_amax ? -std::numeric_limits<double>::infinity()
                            : std::numeric_limits<double>::infinity());
    case DType::Int64:
      return Scalar(is_amax ? std::numeric_limits<int64_t>::lowest()
                            : std::numeric_limits<int64_t>::max());
    case DType::Int32:
      return Scalar(is_amax ? std::numeric_limits<int32_t>::lowest()
                            : std::numeric_limits<int32_t>::max());
    case DType::Int16:
      return Scalar(is_amax ? std::numeric_limits<int16_t>::lowest()
                            : std::numeric_limits<int16_t>::max());
    case DType::Int8:
      return Scalar(is_amax ? std::numeric_limits<int8_t>::lowest()
                            : std::numeric_limits<int8_t>::max());
    case DType::UInt8:
      return Scalar(is_amax ? std::numeric_limits<uint8_t>::lowest()
                            : std::numeric_limits<uint8_t>::max());
    case DType::Bool:
      return Scalar(!is_amax);
    default:
      TP_THROW(TypeError, "scatter_reduce: unsupported dtype ", toString(dt));
  }
}

Tensor scatter_reduce_kernel(const Tensor& self, int64_t dim,
                             const Tensor& index, const Tensor& src,
                             const std::string& reduce, bool include_self) {
  if (reduce != "sum" && reduce != "prod" && reduce != "mean" &&
      reduce != "amax" && reduce != "amin") {
    TP_THROW(ValueError,
             "scatter_reduce(): reduce must be one of 'sum', 'prod', 'mean', "
             "'amax', 'amin', got '", reduce, "'");
  }
  const int64_t nd = self.dim();
  dim = wrap_dim(dim, nd);
  Tensor result = self.clone();
  if (index.numel() == 0) {
    return result;
  }

  // Avoid materializing a non-contiguous general index tensor twice when
  // `!include_self` needs both an identity reset and a reduction pass.
  // Broadcast-inner dim-0 indices stay unmaterialized so scatter_impl routes
  // straight to the zero-copy 1D-index Metal kernels.
  Tensor idx_work = index;
  if (!include_self && !try_collapse_broadcast_inner_dim0(result, dim, index)) {
    idx_work = normalize_index(index, result.size(dim));
  }

  // When !include_self, reset only destination slots referenced by `index` to
  // the reduction identity so untouched elements preserve `self`.
  if (!include_self) {
    const Scalar id_val = scatter_reduce_identity(result.dtype(), reduce);
    scatter_impl(result, dim, idx_work, nullptr, &id_val, ScatterMode::Assign);
  }

  if (reduce == "sum") {
    scatter_impl(result, dim, idx_work, &src, nullptr, ScatterMode::Add);
    return result;
  }

  if (reduce == "mean") {
    scatter_impl(result, dim, idx_work, &src, nullptr, ScatterMode::Add);
    const std::vector<int64_t> self_shape =
        static_cast<std::vector<int64_t>>(result.shape());
    const std::vector<int64_t> idx_shape =
        static_cast<std::vector<int64_t>>(idx_work.shape());
    const DType cnt_dt = isFloatingType(result.dtype())
        ? DType::Float32
        : DType::Int32;
    Tensor counts = Tensor::full(self_shape, Scalar(1), cnt_dt, result.device());
    if (!include_self) {
      const Scalar zero(0);
      scatter_impl(counts, dim, idx_work, nullptr, &zero, ScatterMode::Assign);
    }
    Tensor ones = Tensor::full(idx_shape, Scalar(1), cnt_dt, result.device());
    scatter_impl(counts, dim, idx_work, &ones, nullptr, ScatterMode::Add);
    if (isFloatingType(result.dtype())) {
      Tensor counts_dt =
          (counts.dtype() == result.dtype()) ? counts : counts.to(result.dtype());
      return ops::div(result, counts_dt);
    }
    return ops::div(result.to(DType::Float32), counts.to(DType::Float32))
        .to(result.dtype());
  }

  const ScatterMode mode = (reduce == "amax")
      ? ScatterMode::Amax
      : ((reduce == "amin") ? ScatterMode::Amin : ScatterMode::Prod);

  if (result.dtype() == DType::Int64) {
    // 64-bit integer CAS is not available on Metal; narrow to int32 when safe.
    Tensor r32 = result.to(DType::Int32);
    Tensor s32 = src.to(DType::Int32);
    scatter_impl(r32, dim, idx_work, &s32, nullptr, mode);
    return r32.to(DType::Int64);
  }

  scatter_impl(result, dim, idx_work, &src, nullptr, mode);
  return result;
}

Tensor index_reduce_kernel(const Tensor& self, int64_t dim,
                           const Tensor& index, const Tensor& source,
                           const std::string& reduce, bool include_self) {
  if (reduce != "prod" && reduce != "mean" && reduce != "amax" &&
      reduce != "amin") {
    TP_THROW(ValueError,
             "index_reduce(): Expected reduce to be one of prod, mean, amax or "
             "amin but got ", reduce);
  }
  const int64_t nd = self.dim();
  dim = wrap_dim(dim, nd);
  Tensor idx = (index.dim() == 0) ? index.reshape({1}) : index;
  if (idx.dim() != 1) {
    TP_THROW(IndexError, "index_reduce(): index must be 1D");
  }
  std::vector<int64_t> view_shape(static_cast<size_t>(nd), 1);
  view_shape[static_cast<size_t>(dim)] = idx.numel();
  std::vector<int64_t> exp_shape =
      static_cast<std::vector<int64_t>>(source.shape());
  Tensor exp_idx = idx.reshape(view_shape).expand(exp_shape);
  return scatter_reduce_kernel(self, dim, exp_idx, source, reduce,
                               include_self);
}

// ---------------------------------------------------------------------------
// masked_select / masked_scatter / masked_scatter_
// ---------------------------------------------------------------------------

Tensor masked_select_kernel(const Tensor& self, const Tensor& mask) {
  if (mask.dtype() != DType::Bool && mask.dtype() != DType::UInt8) {
    TP_THROW(TypeError, "masked_select: mask must be Bool or UInt8");
  }
  const std::vector<int64_t> self_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> mask_shape =
      static_cast<std::vector<int64_t>>(mask.shape());
  const std::vector<int64_t> bcast =
      broadcast_shapes_mps(self_shape, mask_shape);
  Tensor mask_bool =
      (mask.dtype() == DType::Bool) ? mask : mask.to(DType::Bool);
  Tensor self_c = materializeForGraph(self.expand(bcast));
  Tensor mask_c = materializeForGraph(mask_bool.expand(bcast));
  const int64_t numel = self_c.numel();
  if (numel == 0) {
    return Tensor::empty({0}, self.dtype(), self.device());
  }
  TP_CHECK(numel <= std::numeric_limits<uint32_t>::max(),
           "masked_select: MPS supports up to 2^32-1 elements");
  Tensor flags = mask_c.reshape({numel}).to(DType::Int32);
  Tensor prefix = ops::cumsum(flags, 0, DType::Int32);
  Tensor prefix_c = materializeForGraph(prefix);
  synchronizeHostAccess();
  const int64_t nnz =
      static_cast<int64_t>(prefix_c.data_ptr<int32_t>()[numel - 1]);
  if (nnz == 0) {
    return Tensor::empty({0}, self.dtype(), self.device());
  }
  Tensor out = Tensor::empty({nnz}, self.dtype(), self.device());
  const uint32_t n_u = static_cast<uint32_t>(numel);
  const std::string kernel =
      "masked_select_gather_" + scalarToMetalTypeString(out.dtype());
  auto pso = lib().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, out, self_c, mask_c, prefix_c, n_u);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n_u));
    }
  });
  return out;
}

Tensor masked_scatter_kernel(const Tensor& self, const Tensor& mask,
                             const Tensor& source) {
  if (mask.dtype() != DType::Bool && mask.dtype() != DType::UInt8) {
    TP_THROW(TypeError, "masked_scatter: mask must be Bool or UInt8");
  }
  if (source.dtype() != self.dtype()) {
    TP_THROW(TypeError,
             "masked_scatter: self and source must have the same dtype");
  }
  const std::vector<int64_t> self_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> mask_shape =
      static_cast<std::vector<int64_t>>(mask.shape());
  const std::vector<int64_t> bcast =
      broadcast_shapes_mps(self_shape, mask_shape);
  if (bcast != self_shape) {
    TP_THROW(RuntimeError,
             "masked_scatter: mask shape is not broadcastable to self shape");
  }
  Tensor self_c = materializeForGraph(self);
  Tensor out = Tensor::empty(self_shape, self.dtype(), self.device());
  const int64_t numel = self_c.numel();
  if (numel == 0) {
    return out;
  }
  TP_CHECK(numel <= std::numeric_limits<uint32_t>::max(),
           "masked_scatter: MPS supports up to 2^32-1 elements");
  Tensor mask_bool =
      (mask.dtype() == DType::Bool) ? mask : mask.to(DType::Bool);
  Tensor mask_c = materializeForGraph(mask_bool.expand(self_shape));
  Tensor src_c = materializeForGraph(source);
  Tensor flags = mask_c.reshape({numel}).to(DType::Int32);
  Tensor prefix = ops::cumsum(flags, 0, DType::Int32);
  Tensor prefix_c = materializeForGraph(prefix);

  // Completely asynchronous on GPU: output has static shape `self_shape`.
  const uint32_t n_u = static_cast<uint32_t>(numel);
  const uint32_t src_n_u = static_cast<uint32_t>(src_c.numel());
  const Tensor src_buf = (src_n_u > 0) ? src_c : self_c;
  const std::string kernel =
      "masked_scatter_write_" + scalarToMetalTypeString(out.dtype());
  auto pso = lib().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, out, self_c, mask_c, prefix_c, src_buf, n_u,
                  src_n_u);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n_u));
    }
  });
  return out;
}

Tensor& masked_scatter_inplace_kernel(Tensor& self, const Tensor& mask,
                                      const Tensor& source) {
  MpsIndexNoGradGuard no_grad;
  Tensor r = masked_scatter_kernel(self, mask, source);
  self.copy_(r);
  return self;
}

// ---------------------------------------------------------------------------
// index.Tensor / _index_put_impl_
// ---------------------------------------------------------------------------

namespace {

// Converts any boolean/uint8 mask entries inside `indices` into their
// equivalent integer coordinate tensors via GPU `nonzero`.
std::vector<std::optional<Tensor>> expand_bool_indices(
    const Tensor& self,
    const std::vector<std::optional<Tensor>>& indices) {
  std::vector<std::optional<Tensor>> out;
  int64_t dim = 0;
  for (const auto& opt : indices) {
    if (!opt.has_value() || !opt->defined()) {
      out.emplace_back(std::nullopt);
      ++dim;
      continue;
    }
    const Tensor& idx = *opt;
    if (idx.dtype() == DType::Bool || idx.dtype() == DType::UInt8) {
      const int64_t mask_ndim = idx.dim();
      if (dim + mask_ndim > self.dim()) {
        TP_THROW(IndexError, "too many indices for tensor of dimension ",
                 self.dim());
      }
      for (int64_t k = 0; k < mask_ndim; ++k) {
        if (idx.size(k) != self.size(dim + k)) {
          TP_THROW(IndexError, "The shape of the mask at index ", k, " (",
                   idx.size(k), ") does not match the shape of the indexed "
                   "tensor at index ", dim + k, " (", self.size(dim + k), ")");
        }
      }
      Tensor nz = ops::nonzero(idx);  // [nnz, mask_ndim]
      for (int64_t k = 0; k < mask_ndim; ++k) {
        out.emplace_back(nz.select(1, k));
      }
      dim += mask_ndim;
    } else {
      out.emplace_back(idx);
      ++dim;
    }
  }
  return out;
}

// Checks whether `indices` contains a single boolean mask covering `self`
// completely (same shape as `self`).
std::optional<Tensor> try_full_bool_mask(
    const Tensor& self,
    const std::vector<std::optional<Tensor>>& indices) {
  if (indices.size() != 1 || !indices[0].has_value() ||
      !indices[0]->defined()) {
    return std::nullopt;
  }
  const Tensor& m = *indices[0];
  if (m.dtype() != DType::Bool && m.dtype() != DType::UInt8) {
    return std::nullopt;
  }
  if (static_cast<std::vector<int64_t>>(m.shape()) ==
      static_cast<std::vector<int64_t>>(self.shape())) {
    return (m.dtype() == DType::Bool) ? m : m.to(DType::Bool);
  }
  return std::nullopt;
}

// Checks whether `indices` has a single non-null integer index tensor at `axis`.
std::optional<int64_t> find_single_int_axis(
    const std::vector<std::optional<Tensor>>& indices) {
  std::optional<int64_t> found;
  for (size_t i = 0; i < indices.size(); ++i) {
    if (!indices[i].has_value() || !indices[i]->defined()) {
      continue;
    }
    if (found.has_value()) {
      return std::nullopt;
    }
    found = static_cast<int64_t>(i);
  }
  return found;
}

// Builds the output shape when indexing `self` along `axis` with `idx`.
std::vector<int64_t> single_axis_indexed_shape(const Tensor& self, int64_t axis,
                                               const Tensor& idx) {
  const std::vector<int64_t> self_shape =
      static_cast<std::vector<int64_t>>(self.shape());
  const std::vector<int64_t> idx_shape =
      static_cast<std::vector<int64_t>>(idx.shape());
  std::vector<int64_t> out;
  out.reserve(self_shape.size() - 1 + idx_shape.size());
  for (int64_t d = 0; d < axis; ++d) {
    out.push_back(self_shape[static_cast<size_t>(d)]);
  }
  for (int64_t s : idx_shape) {
    out.push_back(s);
  }
  for (int64_t d = axis + 1; d < self.dim(); ++d) {
    out.push_back(self_shape[static_cast<size_t>(d)]);
  }
  return out;
}

} // namespace

Tensor index_tensor_kernel(const Tensor& self,
                           const std::vector<std::optional<Tensor>>& indices) {
  if (auto full_mask = try_full_bool_mask(self, indices)) {
    return masked_select_kernel(self, *full_mask);
  }

  const auto expanded = expand_bool_indices(self, indices);
  if (expanded.size() > static_cast<size_t>(self.dim())) {
    TP_THROW(IndexError, "too many indices for tensor of dimension ",
             self.dim(), " (got ", expanded.size(), ")");
  }

  // Fast path: zero tensor indices -> clone.
  bool any_present = false;
  for (const auto& opt : expanded) {
    if (opt.has_value() && opt->defined()) {
      any_present = true;
      break;
    }
  }
  if (!any_present) {
    return self.clone();
  }

  // Fast path: single integer tensor at `axis` (handles `logits[train_mask]`,
  // `b_obs[mb_idx]`, `arr[t]`, `x[:, idx]`) -> zero-sync vectorized index_select!
  if (auto axis = find_single_int_axis(expanded)) {
    const Tensor& idx = *expanded[static_cast<size_t>(*axis)];
    if (idx.dim() == 1) {
      return index_select_kernel(self, *axis, idx);
    }
    const std::vector<int64_t> out_shape =
        single_axis_indexed_shape(self, *axis, idx);
    if (idx.numel() == 0) {
      return Tensor::empty(out_shape, self.dtype(), self.device());
    }
    Tensor picked = index_select_kernel(self, *axis, idx.reshape({idx.numel()}));
    return picked.reshape(out_shape);
  }

  // General N-D advanced indexing: permute indexed dims to the front,
  // flatten indexed dims into axis 0, compute combined 1D index on GPU,
  // run index_select, and reshape/permute to final layout.
  std::vector<int64_t> idx_dims;
  std::vector<int64_t> rest_dims;
  std::vector<Tensor> idx_tensors;
  for (int64_t d = 0; d < self.dim(); ++d) {
    const bool has_idx = (static_cast<size_t>(d) < expanded.size() &&
                          expanded[static_cast<size_t>(d)].has_value() &&
                          expanded[static_cast<size_t>(d)]->defined());
    if (has_idx) {
      idx_dims.push_back(d);
      idx_tensors.push_back(*expanded[static_cast<size_t>(d)]);
    } else {
      rest_dims.push_back(d);
    }
  }

  // Determine whether indexed dimensions are contiguous (subspace stays in
  // place) or non-contiguous (subspace moves to dim 0).
  bool contiguous_subspace = true;
  for (size_t i = 1; i < idx_dims.size(); ++i) {
    if (idx_dims[i] != idx_dims[i - 1] + 1) {
      contiguous_subspace = false;
      break;
    }
  }

  // Broadcast all integer index tensors.
  std::vector<int64_t> bcast_shape =
      static_cast<std::vector<int64_t>>(idx_tensors[0].shape());
  for (size_t i = 1; i < idx_tensors.size(); ++i) {
    bcast_shape = broadcast_shapes_mps(
        bcast_shape,
        static_cast<std::vector<int64_t>>(idx_tensors[i].shape()));
  }

  // Permute `self` so indexed dims come first, then rest dims.
  std::vector<int64_t> perm;
  perm.reserve(static_cast<size_t>(self.dim()));
  for (int64_t d : idx_dims) perm.push_back(d);
  for (int64_t d : rest_dims) perm.push_back(d);
  Tensor permuted = self.permute(perm).contiguous();

  int64_t flat_idx_dim = 1;
  std::vector<int64_t> idx_strides(idx_dims.size(), 1);
  for (int64_t i = static_cast<int64_t>(idx_dims.size()) - 1; i >= 0; --i) {
    idx_strides[static_cast<size_t>(i)] = flat_idx_dim;
    flat_idx_dim *= self.size(idx_dims[static_cast<size_t>(i)]);
  }

  std::vector<int64_t> flat_self_shape;
  flat_self_shape.push_back(flat_idx_dim);
  for (int64_t d : rest_dims) {
    flat_self_shape.push_back(self.size(d));
  }
  Tensor flat_self = permuted.reshape(flat_self_shape);

  int64_t bcast_numel = 1;
  for (int64_t s : bcast_shape) bcast_numel *= s;

  std::vector<int64_t> pre_perm_shape = bcast_shape;
  for (int64_t d : rest_dims) {
    pre_perm_shape.push_back(self.size(d));
  }

  Tensor result;
  if (bcast_numel == 0) {
    result = Tensor::empty(pre_perm_shape, self.dtype(), self.device());
  } else {
    Tensor linear =
        Tensor::zeros({bcast_numel}, DType::Int64, self.device());
    for (size_t i = 0; i < idx_tensors.size(); ++i) {
      const int64_t dim_sz = self.size(idx_dims[i]);
      Tensor t_idx = idx_tensors[i];
      if (t_idx.dtype() != DType::Int64) {
        t_idx = t_idx.to(DType::Int64);
      }
      t_idx = t_idx.expand(bcast_shape).reshape({bcast_numel});
      // Wrap negative indices on GPU with zero host sync.
      Tensor wrapped = ops::where(ops::lt(t_idx, Scalar(0)),
                                  ops::add(t_idx, Scalar(dim_sz)), t_idx);
      if (idx_strides[i] != 1) {
        wrapped = ops::mul(wrapped, Scalar(idx_strides[i]));
      }
      linear = ops::add(linear, wrapped);
    }
    result = index_select_kernel(flat_self, 0, linear).reshape(pre_perm_shape);
  }

  if (contiguous_subspace && idx_dims[0] > 0) {
    const int64_t lead = idx_dims[0];
    const int64_t bnd = static_cast<int64_t>(bcast_shape.size());
    const int64_t rnd = static_cast<int64_t>(rest_dims.size());
    std::vector<int64_t> out_perm;
    out_perm.reserve(static_cast<size_t>(bnd + rnd));
    for (int64_t i = 0; i < lead; ++i) out_perm.push_back(bnd + i);
    for (int64_t i = 0; i < bnd; ++i) out_perm.push_back(i);
    for (int64_t i = lead; i < rnd; ++i) out_perm.push_back(bnd + i);
    result = result.permute(out_perm).contiguous();
  }
  return result;
}

Tensor& index_put_impl_kernel(
    Tensor& self,
    const std::vector<std::optional<Tensor>>& indices,
    const Tensor& values,
    bool accumulate,
    bool unsafe) {
  (void)unsafe;
  MpsIndexNoGradGuard no_grad;

  // Fast path: full-shape boolean mask.
  if (auto full_mask = try_full_bool_mask(self, indices)) {
    Tensor val =
        (values.device() != self.device() && values.numel() == 1 &&
         values.dim() == 0)
            ? values.to(self.device())
            : values;
    if (val.dtype() != self.dtype()) {
      val = val.to(self.dtype());
    }
    if (!accumulate) {
      if (val.dim() == 0 || val.numel() == 1) {
        return masked_fill_tensor__kernel(self, *full_mask, val.reshape({}));
      }
      return masked_scatter_inplace_kernel(self, *full_mask, val);
    }
    if (val.dim() == 0 || val.numel() == 1) {
      Tensor zeros = Tensor::zeros({}, self.dtype(), self.device());
      Tensor delta = whereOp(*full_mask, val.reshape({}), zeros);
      ops::add_(self, delta);
      return self;
    }
    Tensor delta = masked_scatter_kernel(ops::zeros_like(self), *full_mask, val);
    ops::add_(self, delta);
    return self;
  }

  const auto expanded = expand_bool_indices(self, indices);
  if (expanded.size() > static_cast<size_t>(self.dim())) {
    TP_THROW(IndexError, "too many indices for tensor of dimension ",
             self.dim(), " (got ", expanded.size(), ")");
  }

  bool any_present = false;
  for (const auto& opt : expanded) {
    if (opt.has_value() && opt->defined()) {
      any_present = true;
      break;
    }
  }
  if (!any_present) {
    Tensor val = (values.dtype() == self.dtype()) ? values : values.to(self.dtype());
    if (accumulate) {
      ops::add_(self, val);
    } else {
      self.copy_(val);
    }
    return self;
  }

  Tensor val_dev =
      (values.device() != self.device() && values.numel() == 1 &&
       values.dim() == 0)
          ? values.to(self.device())
          : values;
  if (val_dev.dtype() != self.dtype()) {
    val_dev = val_dev.to(self.dtype());
  }

  // Fast path: single integer tensor at `axis` (handles `logits[train_mask]`
  // backward, `x[idx] = val`, `x[idx] += val`!).
  if (auto axis = find_single_int_axis(expanded)) {
    const Tensor& idx = *expanded[static_cast<size_t>(*axis)];
    if (idx.numel() == 0) {
      return self;
    }
    const std::vector<int64_t> target_shape =
        single_axis_indexed_shape(self, *axis, idx);
    Tensor val_bcast = val_dev.expand(target_shape).contiguous();
    std::vector<int64_t> flat_val_shape =
        static_cast<std::vector<int64_t>>(self.shape());
    flat_val_shape[static_cast<size_t>(*axis)] = idx.numel();
    val_bcast = val_bcast.reshape(flat_val_shape);
    Tensor flat_idx = idx.reshape({idx.numel()});
    if (accumulate) {
      return index_add_inplace_kernel(self, *axis, flat_idx, val_bcast);
    }
    return index_copy_inplace_kernel(self, *axis, flat_idx, val_bcast);
  }

  // General N-D advanced index_put_: permute indexed dims to front, compute
  // linear index on GPU, scatter via index_add_ / index_copy_, write back.
  std::vector<int64_t> idx_dims;
  std::vector<int64_t> rest_dims;
  std::vector<Tensor> idx_tensors;
  for (int64_t d = 0; d < self.dim(); ++d) {
    const bool has_idx = (static_cast<size_t>(d) < expanded.size() &&
                          expanded[static_cast<size_t>(d)].has_value() &&
                          expanded[static_cast<size_t>(d)]->defined());
    if (has_idx) {
      idx_dims.push_back(d);
      idx_tensors.push_back(*expanded[static_cast<size_t>(d)]);
    } else {
      rest_dims.push_back(d);
    }
  }
  bool contiguous_subspace = true;
  for (size_t i = 1; i < idx_dims.size(); ++i) {
    if (idx_dims[i] != idx_dims[i - 1] + 1) {
      contiguous_subspace = false;
      break;
    }
  }

  std::vector<int64_t> bcast_shape =
      static_cast<std::vector<int64_t>>(idx_tensors[0].shape());
  for (size_t i = 1; i < idx_tensors.size(); ++i) {
    bcast_shape = broadcast_shapes_mps(
        bcast_shape,
        static_cast<std::vector<int64_t>>(idx_tensors[i].shape()));
  }
  int64_t bcast_numel = 1;
  for (int64_t s : bcast_shape) bcast_numel *= s;
  if (bcast_numel == 0) {
    return self;
  }

  // Expected shape of `values` in the caller's coordinate order.
  std::vector<int64_t> expected_val_shape;
  const int64_t lead = contiguous_subspace ? idx_dims[0] : 0;
  for (int64_t i = 0; i < lead; ++i) {
    expected_val_shape.push_back(self.size(rest_dims[static_cast<size_t>(i)]));
  }
  for (int64_t s : bcast_shape) expected_val_shape.push_back(s);
  for (size_t i = static_cast<size_t>(lead); i < rest_dims.size(); ++i) {
    expected_val_shape.push_back(self.size(rest_dims[i]));
  }
  Tensor val_bcast = val_dev.expand(expected_val_shape);
  if (contiguous_subspace && lead > 0) {
    const int64_t bnd = static_cast<int64_t>(bcast_shape.size());
    const int64_t rnd = static_cast<int64_t>(rest_dims.size());
    std::vector<int64_t> vperm;
    vperm.reserve(static_cast<size_t>(bnd + rnd));
    for (int64_t i = 0; i < bnd; ++i) vperm.push_back(lead + i);
    for (int64_t i = 0; i < lead; ++i) vperm.push_back(i);
    for (int64_t i = lead; i < rnd; ++i) vperm.push_back(bnd + i);
    val_bcast = val_bcast.permute(vperm);
  }
  std::vector<int64_t> flat_val_shape;
  flat_val_shape.push_back(bcast_numel);
  for (int64_t d : rest_dims) flat_val_shape.push_back(self.size(d));
  val_bcast = val_bcast.contiguous().reshape(flat_val_shape);

  std::vector<int64_t> perm;
  perm.reserve(static_cast<size_t>(self.dim()));
  for (int64_t d : idx_dims) perm.push_back(d);
  for (int64_t d : rest_dims) perm.push_back(d);
  Tensor work = self.permute(perm).contiguous();

  int64_t flat_idx_dim = 1;
  std::vector<int64_t> idx_strides(idx_dims.size(), 1);
  for (int64_t i = static_cast<int64_t>(idx_dims.size()) - 1; i >= 0; --i) {
    idx_strides[static_cast<size_t>(i)] = flat_idx_dim;
    flat_idx_dim *= self.size(idx_dims[static_cast<size_t>(i)]);
  }
  std::vector<int64_t> flat_self_shape;
  flat_self_shape.push_back(flat_idx_dim);
  for (int64_t d : rest_dims) flat_self_shape.push_back(self.size(d));
  Tensor flat_work = work.reshape(flat_self_shape);

  Tensor linear = Tensor::zeros({bcast_numel}, DType::Int64, self.device());
  for (size_t i = 0; i < idx_tensors.size(); ++i) {
    const int64_t dim_sz = self.size(idx_dims[i]);
    Tensor t_idx = idx_tensors[i];
    if (t_idx.dtype() != DType::Int64) {
      t_idx = t_idx.to(DType::Int64);
    }
    t_idx = t_idx.expand(bcast_shape).reshape({bcast_numel});
    Tensor wrapped = ops::where(ops::lt(t_idx, Scalar(0)),
                                ops::add(t_idx, Scalar(dim_sz)), t_idx);
    if (idx_strides[i] != 1) {
      wrapped = ops::mul(wrapped, Scalar(idx_strides[i]));
    }
    linear = ops::add(linear, wrapped);
  }

  if (accumulate) {
    index_add_inplace_kernel(flat_work, 0, linear, val_bcast);
  } else {
    index_copy_inplace_kernel(flat_work, 0, linear, val_bcast);
  }

  std::vector<int64_t> inv_perm(static_cast<size_t>(self.dim()));
  for (size_t i = 0; i < perm.size(); ++i) {
    inv_perm[static_cast<size_t>(perm[i])] = static_cast<int64_t>(i);
  }
  self.copy_(work.permute(inv_perm));
  return self;
}

// ---------------------------------------------------------------------------
// index_fill / index_fill_ (Scalar & 0-D Tensor)
// ---------------------------------------------------------------------------

void index_fill_impl(Tensor& dst, int64_t dim, const Tensor& index,
                     const Scalar& value) {
  const int64_t nd = dst.dim();
  if (nd == 0) {
    if (dim != 0 && dim != -1) {
      TP_THROW(IndexError, "Dimension out of range (expected to be in range of [-1, 0], but got ", dim, ")");
    }
    Tensor idx = (index.dim() == 0) ? index.reshape({1}) : index;
    if (idx.dim() != 1) {
      TP_THROW(IndexError, "index_fill(): index should be a 1D tensor");
    }
    Tensor idx_c = normalize_index(idx, 1);
    if (idx_c.numel() > 0) {
      dst.fill_(value);
    }
    return;
  }
  dim = wrap_dim(dim, nd);
  Tensor idx = index;
  if (idx.dim() == 0) {
    idx = idx.reshape({1});
  } else if (idx.dim() != 1) {
    TP_THROW(IndexError, "index_fill(): index should be a 1D tensor");
  }
  if (idx.dtype() != DType::Int64 && idx.dtype() != DType::Int32) {
    TP_THROW(TypeError, "index_fill(): expected index dtype int32 or int64");
  }
  const int64_t out_dim = dst.size(dim);
  Tensor idx_c = normalize_index(idx, out_dim);
  const int64_t n_idx = idx_c.numel();
  if (n_idx == 0) {
    return;
  }
  if (dst.numel() == 0) {
    if (out_dim == 0) {
      TP_THROW(IndexError, "index is out of bounds for dimension 0");
    }
    dispatch_bounds_check(idx_c, out_dim);
    return;
  }
  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t i = 0; i < dim; ++i) outer *= dst.size(i);
  for (int64_t i = dim + 1; i < nd; ++i) inner *= dst.size(i);

  const std::string kernel =
      "index_set_dense_value_" + scalarToMetalTypeString(dst.dtype()) + "_long";
  switch (dst.dtype()) {
    case DType::Float32:
      dispatch_scatter_value(kernel, dst, value.to<float>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::Float16:
      dispatch_scatter_value(kernel, dst, value.to<Half>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::BFloat16:
      dispatch_scatter_value(kernel, dst, value.to<BFloat16>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::Int64:
      dispatch_scatter_value(kernel, dst, value.to<int64_t>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::Int32:
      dispatch_scatter_value(kernel, dst, value.to<int32_t>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::Int16:
      dispatch_scatter_value(kernel, dst, value.to<int16_t>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::Int8:
      dispatch_scatter_value(kernel, dst, value.to<int8_t>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::UInt8:
      dispatch_scatter_value(kernel, dst, value.to<uint8_t>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    case DType::Bool:
      dispatch_scatter_value(kernel, dst, value.to<bool>(), idx_c, inner,
                             out_dim, n_idx, outer);
      return;
    default:
      TP_THROW(TypeError,
               "index_fill: unsupported dtype for the MPS shader: ",
               toString(dst.dtype()));
  }
}

Tensor index_fill_scalar_kernel(const Tensor& self, int64_t dim,
                                const Tensor& index, const Scalar& value) {
  Tensor result = self.clone();
  index_fill_impl(result, dim, index, value);
  return result;
}

Tensor index_fill_tensor_kernel(const Tensor& self, int64_t dim,
                                const Tensor& index, const Tensor& value) {
  if (value.dim() != 0) {
    TP_THROW(RuntimeError,
             "index_fill only supports a 0-dimensional value tensor, but got "
             "tensor with ",
             value.dim(), " dimension(s).");
  }
  return index_fill_scalar_kernel(self, dim, index, value.item());
}

Tensor& index_fill_scalar_inplace_kernel(Tensor& self, int64_t dim,
                                         const Tensor& index,
                                         const Scalar& value) {
  MpsIndexNoGradGuard no_grad;
  if (self.is_contiguous() && self.storage_offset() == 0) {
    index_fill_impl(self, dim, index, value);
  } else {
    Tensor c = self.clone();
    index_fill_impl(c, dim, index, value);
    self.copy_(c);
  }
  return self;
}

Tensor& index_fill_tensor_inplace_kernel(Tensor& self, int64_t dim,
                                         const Tensor& index,
                                         const Tensor& value) {
  if (value.dim() != 0) {
    TP_THROW(RuntimeError,
             "index_fill_ only supports a 0-dimensional value tensor, but got "
             "tensor with ",
             value.dim(), " dimension(s).");
  }
  return index_fill_scalar_inplace_kernel(self, dim, index, value.item());
}

// ---------------------------------------------------------------------------
// take
// ---------------------------------------------------------------------------

Tensor take_kernel(const Tensor& self, const Tensor& index) {
  if (index.dtype() != DType::Int64 && index.dtype() != DType::Int32) {
    TP_THROW(TypeError, "take(): expected index dtype int32 or int64");
  }
  Tensor flat = self.reshape({self.numel()});
  Tensor flat_idx = index.reshape({index.numel()});
  return index_select_kernel(flat, 0, flat_idx)
      .reshape(static_cast<std::vector<int64_t>>(index.shape()));
}

// ---------------------------------------------------------------------------
// index_reduce_ & backward helpers
// ---------------------------------------------------------------------------

Tensor& index_reduce_inplace_kernel(Tensor& self, int64_t dim,
                                    const Tensor& index, const Tensor& source,
                                    const std::string& reduce,
                                    bool include_self) {
  MpsIndexNoGradGuard no_grad;
  Tensor result =
      index_reduce_kernel(self, dim, index, source, reduce, include_self);
  self.copy_(result);
  return self;
}

Tensor index_reduce_backward_self_kernel(const Tensor& grad,
                                         const Tensor& self, int64_t dim,
                                         const Tensor& index,
                                         const Tensor& source,
                                         const std::string& reduce,
                                         bool include_self) {
  if (reduce == "sum") {
    if (!include_self) {
      return index_fill_scalar_kernel(grad, dim, index, Scalar(0));
    }
    return grad;
  }
  if (reduce == "mean") {
    Tensor N = include_self
        ? Tensor::ones_like(grad, grad.dtype(), grad.device())
        : Tensor::zeros_like(grad, grad.dtype(), grad.device());
    N = index_add_kernel(
        N, dim, index, Tensor::ones_like(source, source.dtype(), source.device()));
    N = masked_fill_kernel(N, ops::eq(N, Scalar(0)), Scalar(1.0));
    Tensor gself = ops::div(grad, N);
    if (!include_self) {
      gself = index_fill_scalar_kernel(gself, dim, index, Scalar(0.0));
    }
    return gself;
  }
  if (reduce == "amin" || reduce == "amax") {
    Tensor result =
        index_reduce_kernel(self, dim, index, source, reduce, include_self);
    Tensor value = index_select_kernel(result, dim, index);
    Tensor self_is_result = ops::eq(self, result).to(self.dtype());
    Tensor source_is_result = ops::eq(source, value).to(self.dtype());
    Tensor n_dist = index_add_kernel(self_is_result, dim, index, source_is_result);
    Tensor distributed = ops::div(grad, n_dist);
    Tensor out = ops::mul(self_is_result, distributed);
    if (!include_self) {
      out = index_fill_scalar_kernel(out, dim, index, Scalar(0.0));
    }
    return out;
  }
  if (reduce == "prod") {
    Tensor masked_self =
        masked_fill_kernel(self, ops::eq(self, Scalar(0)), Scalar(1.0));
    Tensor masked_result = index_reduce_kernel(masked_self, dim, index, source,
                                               reduce, include_self);
    Tensor gself = ops::div(ops::mul(grad, masked_result), masked_self);
    if (!include_self) {
      gself = index_fill_scalar_kernel(gself, dim, index, Scalar(0.0));
    }
    return gself;
  }
  TP_THROW(ValueError,
           "index_reduce_backward: expected reduce in {'sum', 'prod', 'mean', "
           "'amin', 'amax'}, got '",
           reduce, "'");
}

Tensor index_reduce_backward_src_kernel(const Tensor& grad,
                                        const Tensor& self, int64_t dim,
                                        const Tensor& index,
                                        const Tensor& source,
                                        const std::string& reduce,
                                        bool include_self) {
  if (reduce == "sum") {
    return index_select_kernel(grad, dim, index);
  }
  if (reduce == "mean") {
    Tensor N = include_self
        ? Tensor::ones_like(grad, grad.dtype(), grad.device())
        : Tensor::zeros_like(grad, grad.dtype(), grad.device());
    N = index_add_kernel(
        N, dim, index, Tensor::ones_like(source, source.dtype(), source.device()));
    N = masked_fill_kernel(N, ops::eq(N, Scalar(0)), Scalar(1.0));
    return ops::div(index_select_kernel(grad, dim, index),
                    index_select_kernel(N, dim, index));
  }
  if (reduce == "amin" || reduce == "amax") {
    Tensor result =
        index_reduce_kernel(self, dim, index, source, reduce, include_self);
    Tensor value = index_select_kernel(result, dim, index);
    Tensor self_is_result = ops::eq(self, result).to(self.dtype());
    Tensor source_is_result = ops::eq(source, value).to(self.dtype());
    Tensor n_dist = index_add_kernel(self_is_result, dim, index, source_is_result);
    Tensor distributed = ops::div(grad, n_dist);
    return ops::mul(source_is_result, index_select_kernel(distributed, dim, index));
  }
  if (reduce == "prod") {
    Tensor result =
        index_reduce_kernel(self, dim, index, source, reduce, include_self);
    Tensor src_zero = ops::eq(source, Scalar(0));
    Tensor num_zeros = index_select_kernel(
        index_add_kernel(Tensor::zeros_like(self, self.dtype(), self.device()),
                         dim, index, src_zero.to(self.dtype())),
        dim, index);
    Tensor single_zero = ops::logical_and(src_zero, ops::eq(num_zeros, Scalar(1)));
    Tensor masked_source = masked_fill_kernel(source, single_zero, Scalar(1.0));
    Tensor masked_result = index_reduce_kernel(
        self, dim, index, masked_source, reduce, include_self);
    Tensor denom = masked_fill_kernel(source, src_zero, Scalar(1.0));
    return whereOp(
        single_zero,
        index_select_kernel(ops::mul(grad, masked_result), dim, index),
        ops::div(index_select_kernel(ops::mul(grad, result), dim, index), denom));
  }
  TP_THROW(ValueError,
           "index_reduce_backward: expected reduce in {'sum', 'prod', 'mean', "
           "'amin', 'amax'}, got '",
           reduce, "'");
}

// ---------------------------------------------------------------------------
// searchsorted / bucketize out= overloads
// ---------------------------------------------------------------------------

void check_bucketize_out_dtype(const Tensor& out, bool out_int32,
                               const char* op) {
  const DType expected = out_int32 ? DType::Int32 : DType::Int64;
  if (out.defined() && out.dtype() != expected) {
    TP_THROW(RuntimeError, op, ": output tensor dtype must be ",
             toString(expected), " when out_int32=",
             out_int32 ? "True" : "False", ", got ", toString(out.dtype()));
  }
}

Tensor& searchsorted_tensor_out_kernel(
    const Tensor& sorted_sequence, const Tensor& self, bool out_int32,
    bool right, const std::optional<std::string>& side_opt,
    const std::optional<Tensor>& sorter_opt, Tensor& out) {
  check_bucketize_out_dtype(out, out_int32, "searchsorted");
  Tensor res = ops::searchsorted(sorted_sequence, self, out_int32, right,
                                 side_opt, sorter_opt);
  return write_out(out, res);
}

Tensor& searchsorted_scalar_out_kernel(
    const Tensor& sorted_sequence, const Scalar& self, bool out_int32,
    bool right, const std::optional<std::string>& side_opt,
    const std::optional<Tensor>& sorter_opt, Tensor& out) {
  check_bucketize_out_dtype(out, out_int32, "searchsorted");
  Tensor res = ops::searchsorted(sorted_sequence, self, out_int32, right,
                                 side_opt, sorter_opt);
  return write_out(out, res);
}

Tensor& bucketize_tensor_out_kernel(const Tensor& self,
                                    const Tensor& boundaries, bool out_int32,
                                    bool right, Tensor& out) {
  check_bucketize_out_dtype(out, out_int32, "bucketize");
  Tensor res = ops::bucketize(self, boundaries, out_int32, right);
  return write_out(out, res);
}

TENSORPLAY_LIBRARY_IMPL(MPS, IndexingKernels) {
  m.impl("masked_fill", masked_fill_kernel);
  m.impl("masked_fill_", masked_fill__kernel);
  m.impl("masked_fill.Tensor", masked_fill_tensor_kernel);
  m.impl("masked_fill_.Tensor", masked_fill_tensor__kernel);
  m.impl("masked_select", masked_select_kernel);
  m.impl("masked_scatter", masked_scatter_kernel);
  m.impl("masked_scatter_", masked_scatter_inplace_kernel);
  m.impl("index_select", index_select_kernel);
  m.impl("index_copy", index_copy_kernel);
  m.impl("index_copy_", index_copy_inplace_kernel);
  m.impl("index_fill.Scalar", index_fill_scalar_kernel);
  m.impl("index_fill.Tensor", index_fill_tensor_kernel);
  m.impl("index_fill_.Scalar", index_fill_scalar_inplace_kernel);
  m.impl("index_fill_.Tensor", index_fill_tensor_inplace_kernel);
  m.impl("take", take_kernel);
  m.impl("index_add", index_add_kernel);
  m.impl("index_add_", index_add_inplace_kernel);
  m.impl("index_reduce", index_reduce_kernel);
  m.impl("index_reduce_", index_reduce_inplace_kernel);
  m.impl("_index_reduce_backward_self", index_reduce_backward_self_kernel);
  m.impl("_index_reduce_backward_src", index_reduce_backward_src_kernel);
  m.impl("gather", gather_kernel);
  m.impl("scatter.src", scatter_src_kernel);
  m.impl("scatter.value", scatter_value_kernel);
  m.impl("scatter_.src", scatter_inplace_src_kernel);
  m.impl("scatter_.value", scatter_inplace_value_kernel);
  m.impl("scatter_add", scatter_add_kernel);
  m.impl("scatter_add_", scatter_add_inplace_kernel);
  m.impl("scatter_reduce", scatter_reduce_kernel);
  m.impl("index.Tensor", index_tensor_kernel);
  m.impl("_index_put_impl_", index_put_impl_kernel);
  m.impl("searchsorted.Tensor_out", searchsorted_tensor_out_kernel);
  m.impl("searchsorted.Scalar_out", searchsorted_scalar_out_kernel);
  m.impl("bucketize.Tensor_out", bucketize_tensor_out_kernel);
}

} // namespace mps
} // namespace tensorplay