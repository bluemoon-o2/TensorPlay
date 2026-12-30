#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "OutWrite.h"
#include "SetStorage.h"
#include "TypePromotion.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/kernels/Copy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace mps {

namespace ops = tpx::ops;

namespace {

void check_cat_inputs(const std::vector<Tensor>& tensors, int64_t dim) {
  if (tensors.empty()) {
    TP_THROW(RuntimeError, "cat(): expected a non-empty list of tensors");
  }
  const Tensor& first = tensors[0];
  const int64_t ndim = first.dim();
  if (dim < 0) dim += ndim;
  if (dim < 0 || dim >= ndim) {
    TP_THROW(IndexError, "Dimension out of range in cat");
  }
  for (size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& t = tensors[i];
    if (!t.device().is_mps()) {
      TP_THROW(RuntimeError, "cat(): all tensors must be on the MPS device");
    }
    if (t.dim() != ndim) {
      TP_THROW(RuntimeError,
               "cat(): tensors must have the same number of dimensions");
    }
    for (int64_t d = 0; d < ndim; ++d) {
      if (d != dim && t.size(d) != first.size(d)) {
        TP_THROW(RuntimeError,
                 "cat(): sizes of tensors must match except in dimension ",
                 dim);
      }
    }
  }
}

// Promoted storage dtype for a list of tensors being joined.
DType cat_promote_dtype(const std::vector<Tensor>& tensors) {
  DType out = tensors[0].dtype();
  for (size_t i = 1; i < tensors.size(); ++i) {
    out = promoteTypes(out, tensors[i].dtype());
  }
  return out;
}

// Element count of the trailing dimensions strictly after `dim`.
int64_t trailing_numel(const std::vector<int64_t>& shape, int64_t dim) {
  int64_t n = 1;
  for (size_t i = static_cast<size_t>(dim) + 1; i < shape.size(); ++i) {
    n *= shape[i];
  }
  return n;
}

using BlockCopyPipeline = id<MTLComputePipelineState>;

// Encodes `input`'s bytes into the output blocks described by the geometry.
// The launch is chunked so the byte length fits its 32-bit field.
void encode_block_copy(id<MTLComputeCommandEncoder> encoder,
                       BlockCopyPipeline pso, const Tensor& input,
                       const Tensor& output, int64_t slice_bytes,
                       int64_t out_stride_bytes, int64_t off_bytes) {
  const int64_t nbytes = input.numel() * input.itemsize();
  if (nbytes == 0) {
    return;
  }
  constexpr int64_t kChunkBytes = int64_t{1} << 30;
  for (int64_t base = 0; base < nbytes; base += kChunkBytes) {
    StridedBlockCopyParams params{};
    params.base = static_cast<uint64_t>(base);
    params.slice_bytes = static_cast<uint64_t>(slice_bytes);
    params.out_stride_bytes = static_cast<uint64_t>(out_stride_bytes);
    params.off_bytes = static_cast<uint64_t>(off_bytes);
    params.nbytes = static_cast<uint32_t>(
        std::min<int64_t>(kChunkBytes, nbytes - base));
    params.flat = slice_bytes >= nbytes ? 1u : 0u;
    mtl_setArgs(encoder, input, output, params);
    mtl_dispatch1DJob(encoder, pso,
                      (static_cast<NSUInteger>(params.nbytes) + 15) / 16);
  }
}

} // namespace

Tensor cat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
  const Tensor& first = tensors[0];
  const int64_t ndim = first.dim();
  if (dim < 0) dim += ndim;
  check_cat_inputs(tensors, dim);

  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(first.shape());
  int64_t cat_size = 0;
  for (const Tensor& t : tensors) {
    cat_size += t.size(dim);
  }
  out_shape[dim] = cat_size;

  const DType out_dtype = cat_promote_dtype(tensors);
  Tensor output = Tensor(out_shape, out_dtype, first.device());
  if (output.numel() == 0) {
    return output;
  }

  // The inputs are copied on the GPU into their slots of the output: each is
  // one contiguous run of `size(dim)` slices, and consecutive slices sit
  // `output.size(dim)` apart.
  std::vector<Tensor> prepared;
  prepared.reserve(tensors.size());
  for (const Tensor& t : tensors) {
    if (t.size(dim) == 0) continue;
    Tensor tc = t.is_contiguous() ? t : t.contiguous();
    if (tc.dtype() != out_dtype) {
      tc = tc.to(out_dtype);
    }
    tc = materializeForGraph(tc);
    prepared.push_back(tc);
  }

  const int64_t itemsize = output.itemsize();
  const int64_t inner_bytes = trailing_numel(out_shape, dim) * itemsize;
  const int64_t out_stride_bytes = output.size(dim) * inner_bytes;
  const BlockCopyPipeline pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          "strided_block_copy");
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      int64_t offset = 0;
      for (const Tensor& tc : prepared) {
        const int64_t slice_bytes = tc.size(dim) * inner_bytes;
        encode_block_copy(encoder, pso, tc, output, slice_bytes,
                          out_stride_bytes, offset * inner_bytes);
        offset += tc.size(dim);
      }
    }
  });
  return output;
}

Tensor stack_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
  if (tensors.empty()) {
    TP_THROW(RuntimeError, "stack(): expected a non-empty list of tensors");
  }
  const Tensor& first = tensors[0];
  const int64_t ndim = first.dim();
  if (dim < 0) dim += ndim + 1;
  if (dim < 0 || dim > ndim) {
    TP_THROW(IndexError, "Dimension out of range in stack");
  }
  for (const Tensor& t : tensors) {
    if (!t.device().is_mps()) {
      TP_THROW(RuntimeError, "stack(): all tensors must be on the MPS device");
    }
    if (t.dim() != ndim ||
        static_cast<std::vector<int64_t>>(t.shape()) !=
            static_cast<std::vector<int64_t>>(first.shape())) {
      TP_THROW(RuntimeError,
               "stack(): all tensors must have the same shape");
    }
  }

  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(first.shape());
  out_shape.insert(out_shape.begin() + dim, static_cast<int64_t>(tensors.size()));

  const DType out_dtype = cat_promote_dtype(tensors);
  Tensor output = Tensor(out_shape, out_dtype, first.device());
  if (output.numel() == 0) {
    return output;
  }

  std::vector<Tensor> prepared;
  prepared.reserve(tensors.size());
  for (const Tensor& t : tensors) {
    Tensor tc = t.is_contiguous() ? t : t.contiguous();
    if (tc.dtype() != out_dtype) {
      tc = tc.to(out_dtype);
    }
    tc = materializeForGraph(tc);
    prepared.push_back(tc);
  }

  // Each input is [outer, inner] when the trailing dims from `dim` on are
  // flattened; the j-th input fills the j-th block of the new axis.
  const int64_t itemsize = output.itemsize();
  int64_t inner_bytes = itemsize;
  for (int64_t d = dim; d < ndim; ++d) {
    inner_bytes *= first.size(d);
  }
  const int64_t out_stride_bytes =
      static_cast<int64_t>(tensors.size()) * inner_bytes;
  const BlockCopyPipeline pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
          "strided_block_copy");
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      int64_t off_bytes = 0;
      for (const Tensor& tc : prepared) {
        encode_block_copy(encoder, pso, tc, output, inner_bytes,
                          out_stride_bytes, off_bytes);
        off_bytes += inner_bytes;
      }
    }
  });
  return output;
}

Tensor embedding_kernel(const Tensor& weight, const Tensor& indices,
                        int64_t padding_idx, bool scale_grad_by_freq,
                        bool sparse) {
  (void)padding_idx;
  (void)scale_grad_by_freq;
  (void)sparse;
  if (!weight.device().is_mps() || !indices.device().is_mps()) {
    TP_THROW(RuntimeError, "embedding(): tensors must be on the MPS device");
  }
  if (indices.dtype() != DType::Int64 && indices.dtype() != DType::Int32) {
    TP_THROW(RuntimeError,
             "embedding(): indices must be int32 or int64");
  }
  Tensor indices_c = indices.is_contiguous() ? indices : indices.contiguous();
  Tensor weight_c = weight.is_contiguous() ? weight : weight.contiguous();
  indices_c = materializeForGraph(indices_c);
  weight_c = materializeForGraph(weight_c);

  std::vector<int64_t> out_shape =
      static_cast<std::vector<int64_t>>(indices.shape());
  out_shape.push_back(weight.size(1));
  Tensor output = Tensor(out_shape, weight.dtype(), weight.device());
  if (output.numel() == 0) {
    return output;
  }

  const int64_t emb_dim = weight.size(1);
  const int64_t num_embeddings = weight.size(0);
  const int64_t n = indices_c.numel();

  if (num_embeddings == 0) {
    TP_THROW(IndexError, "embedding(): index out of range in self");
  }

  // When the stream is already idle, short index lists can be range-checked on
  // the host at zero synchronization cost. Whenever GPU work is in flight (or
  // for larger index lists), skip the host scan completely so embedding never
  // stalls the GPU pipeline: `embedding_forward` performs the exact same range
  // check on GPU into `mpsStream->errorBuffer()` and clamps out-of-range
  // indices safely until the next wait raises the report.
  constexpr int64_t kHostIndexScanLimit = 4096;
  if (n <= kHostIndexScanLimit && !getCurrentMPSStream()->hasPendingWork()) {
    if (indices_c.dtype() == DType::Int64) {
      const int64_t* idx = indices_c.data_ptr<int64_t>();
      for (int64_t i = 0; i < n; ++i) {
        const int64_t ix = idx[i] < 0 ? idx[i] + num_embeddings : idx[i];
        if (ix < 0 || ix >= num_embeddings) {
          TP_THROW(IndexError, "embedding(): index out of range in self");
        }
      }
    } else {
      const int32_t* idx = indices_c.data_ptr<int32_t>();
      for (int64_t i = 0; i < n; ++i) {
        const int64_t ix = idx[i] < 0 ? static_cast<int64_t>(idx[i]) + num_embeddings
                                      : static_cast<int64_t>(idx[i]);
        if (ix < 0 || ix >= num_embeddings) {
          TP_THROW(IndexError, "embedding(): index out of range in self");
        }
      }
    }
  }

  const int64_t row_bytes = emb_dim * weight.itemsize();
  const NSUInteger chunks = static_cast<NSUInteger>(row_bytes + 15) / 16;
  const std::string kernel = "embedding_forward_" +
      scalarToMetalTypeString(indices_c.dtype());
  auto pso = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      kernel);
  MPSStream* mpsStream = getCurrentMPSStream();
  run_serialized(mpsStream->queue(), ^() {
    @autoreleasepool {
      auto computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:pso];
      mtl_setArgs(computeEncoder, weight_c, indices_c, output,
                  static_cast<uint32_t>(num_embeddings),
                  static_cast<uint32_t>(row_bytes),
                  mpsStream->errorBuffer());
      mtl_dispatch3DJob(computeEncoder, pso, chunks,
                        static_cast<NSUInteger>(n), 1);
    }
  });
  return output;
}

Tensor flip_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "flip(): tensor must be on the MPS device");
  }
  const int64_t nd = self.dim();
  if (nd > 16) {
    TP_THROW(RuntimeError, "flip(): MPS supports up to 16 dimensions");
  }
  uint32_t flip_mask = 0u;
  for (int64_t d : dims) {
    int64_t w = d;
    if (nd == 0) {
      if (d != 0 && d != -1) {
        TP_THROW(IndexError, "Dimension out of range");
      }
      continue;
    }
    if (w < 0) w += nd;
    if (w < 0 || w >= nd) {
      TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
               -nd, ", ", nd - 1, "], but got ", d, ")");
    }
    const uint32_t bit = 1u << static_cast<uint32_t>(w);
    if ((flip_mask & bit) != 0u) {
      TP_THROW(RuntimeError, "dim ", w,
               " appears multiple times in the list of dims");
    }
    flip_mask |= bit;
  }
  if (nd == 0 || self.numel() == 0 || flip_mask == 0u) {
    return self.clone();
  }
  Tensor in_c = materializeForGraph(self);
  const int64_t numel = in_c.numel();
  TP_CHECK(numel <= std::numeric_limits<uint32_t>::max(),
           "flip(): MPS supports up to 2^32-1 elements");
  Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(in_c.shape()),
                             in_c.dtype(), in_c.device());
  std::array<uint32_t, 16> sizes{};
  for (int64_t d = 0; d < nd; ++d) {
    sizes[static_cast<size_t>(d)] = static_cast<uint32_t>(in_c.size(d));
  }
  const uint32_t n_u = static_cast<uint32_t>(numel);
  const uint32_t nd_u = static_cast<uint32_t>(nd);
  const std::string kernel =
      "flip_nd_" + scalarToMetalTypeString(out.dtype());
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, out, in_c, n_u, nd_u, sizes, flip_mask);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(n_u));
    }
  });
  return out;
}

Tensor roll_kernel(const Tensor& self, const std::vector<int64_t>& shifts,
                   const std::vector<int64_t>& dims) {
  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "roll(): tensor must be on the MPS device");
  }
  if (shifts.empty()) {
    TP_THROW(RuntimeError, "`shifts` required");
  }
  if (dims.empty() && shifts.size() == 1) {
    if (self.numel() == 0) {
      return self.clone();
    }
    const std::vector<int64_t> orig_shape =
        static_cast<std::vector<int64_t>>(self.shape());
    Tensor flat = self.contiguous().reshape({self.numel()});
    return roll_kernel(flat, {shifts[0]}, {0}).reshape(orig_shape);
  }
  if (shifts.size() != dims.size()) {
    TP_THROW(RuntimeError, "shifts and dimensions must align. shifts: ",
             shifts.size(), ", dims: ", dims.size());
  }
  if (dims.size() > 1) {
    Tensor cur = self;
    for (size_t i = 0; i < dims.size(); ++i) {
      cur = roll_kernel(cur, {shifts[i]}, {dims[i]});
    }
    return cur;
  }
  if (self.numel() == 0) {
    return self.clone();
  }
  const int64_t nd = self.dim();
  if (nd == 0) {
    TP_THROW(IndexError, "Dimension specified as ", dims[0],
             " but tensor has no dimensions");
  }
  int64_t dim = dims[0];
  if (dim < 0) dim += nd;
  if (dim < 0 || dim >= nd) {
    TP_THROW(IndexError, "Dimension out of range in roll");
  }
  const int64_t size = self.size(dim);
  if (size <= 1) {
    return self.clone();
  }
  const int64_t shift = ((shifts[0] % size) + size) % size;
  if (shift == 0) {
    return self.clone();
  }
  const int64_t start = size - shift;
  return cat_kernel({self.narrow(dim, start, size - start),
                     self.narrow(dim, 0, start)},
                    dim);
}

Tensor narrow_kernel(const Tensor& self, int64_t dim, int64_t start,
                     int64_t length) {
  if (self.dim() == 0) {
    TP_THROW(RuntimeError, "narrow() cannot be applied to a 0-dim tensor.");
  }
  if (length < 0) {
    TP_THROW(RuntimeError, "narrow(): length must be non-negative.");
  }
  const int64_t nd = self.dim();
  if (dim < 0) dim += nd;
  if (dim < 0 || dim >= nd) {
    TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
             -nd, ", ", nd - 1, "], but got ", dim, ")");
  }
  const int64_t cur_size = self.size(dim);
  if (start < -cur_size || start > cur_size) {
    TP_THROW(IndexError, "start out of range (expected to be in range of [",
             -cur_size, ", ", cur_size, "], but got ", start, ")");
  }
  if (start < 0) start += cur_size;
  if (start > cur_size - length) {
    TP_THROW(RuntimeError, "start (", start, ") + length (", length,
             ") exceeds dimension size (", cur_size, ").");
  }
  return self.slice(dim, start, start + length, 1);
}

std::vector<Tensor> split_with_sizes_kernel(
    const Tensor& self, const std::vector<int64_t>& split_sizes,
    int64_t dim) {
  if (self.dim() == 0) {
    TP_THROW(RuntimeError, "split expects at least a 1-dimensional tensor");
  }
  const int64_t nd = self.dim();
  if (dim < 0) dim += nd;
  if (dim < 0 || dim >= nd) {
    TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
             -nd, ", ", nd - 1, "], but got ", dim, ")");
  }
  const int64_t dim_size = self.size(dim);
  int64_t total = 0;
  for (int64_t s : split_sizes) {
    if (s < 0) {
      TP_THROW(RuntimeError,
               "split_with_sizes expects split_sizes to have only non-negative "
               "entries");
    }
    total += s;
  }
  if (total != dim_size) {
    TP_THROW(RuntimeError, "split_with_sizes expects split_sizes to sum "
             "exactly to ", dim_size, " (input tensor's size at dimension ",
             dim, "), but got ", total);
  }
  std::vector<Tensor> outs;
  outs.reserve(split_sizes.size());
  int64_t start = 0;
  for (int64_t s : split_sizes) {
    outs.push_back(self.slice(dim, start, start + s, 1));
    start += s;
  }
  return outs;
}

std::vector<Tensor> broadcast_tensors_kernel(
    const std::vector<Tensor>& tensors) {
  std::vector<int64_t> shape;
  for (const Tensor& t : tensors) {
    const std::vector<int64_t> ts =
        static_cast<std::vector<int64_t>>(t.shape());
    const size_t nd = std::max(shape.size(), ts.size());
    std::vector<int64_t> next(nd, 1);
    for (size_t i = 0; i < nd; ++i) {
      const int64_t da = (i < shape.size()) ? shape[shape.size() - 1 - i] : 1;
      const int64_t db = (i < ts.size()) ? ts[ts.size() - 1 - i] : 1;
      if (da != db && da != 1 && db != 1) {
        TP_THROW(RuntimeError,
                 "The size of tensor a (", da,
                 ") must match the size of tensor b (", db,
                 ") at non-singleton dimension ", nd - 1 - i);
      }
      next[nd - 1 - i] = (da == 1) ? db : da;
    }
    shape = std::move(next);
  }
  std::vector<Tensor> outs;
  outs.reserve(tensors.size());
  for (const Tensor& t : tensors) {
    const std::vector<int64_t> ts =
        static_cast<std::vector<int64_t>>(t.shape());
    if (ts == shape) {
      outs.push_back(t);
    } else {
      outs.push_back(t.expand(shape));
    }
  }
  return outs;
}

// ---------------------------------------------------------------------------
// concat / concatenate / _chunk_cat / _chunk_cat.out
// ---------------------------------------------------------------------------

Tensor concat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
  return cat_kernel(tensors, dim);
}

Tensor concatenate_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
  return cat_kernel(tensors, dim);
}

Tensor chunk_cat_kernel(const std::vector<Tensor>& tensors, int64_t dim,
                        int64_t num_chunks) {
  if (tensors.empty()) {
    TP_THROW(RuntimeError, "expected a non-empty list of Tensors");
  }
  if (num_chunks <= 0) {
    TP_THROW(RuntimeError, "num_chunks must be positive, got ", num_chunks);
  }
  std::vector<Tensor> parts;
  parts.reserve(static_cast<size_t>(num_chunks));
  const int64_t per =
      (static_cast<int64_t>(tensors.size()) + num_chunks - 1) / num_chunks;
  for (int64_t c = 0; c < num_chunks; ++c) {
    const int64_t begin = c * per;
    const int64_t end =
        std::min<int64_t>(begin + per, static_cast<int64_t>(tensors.size()));
    if (begin >= end) break;
    parts.push_back(cat_kernel(
        std::vector<Tensor>(tensors.begin() + begin, tensors.begin() + end),
        dim));
  }
  return cat_kernel(parts, dim);
}

Tensor& chunk_cat_out_kernel(const std::vector<Tensor>& tensors, int64_t dim,
                             int64_t num_chunks, Tensor& out) {
  return write_out(out, chunk_cat_kernel(tensors, dim, num_chunks));
}

// ---------------------------------------------------------------------------
// trace / diagflat / rot90 / pixel_shuffle / pixel_unshuffle / channel_shuffle
// ---------------------------------------------------------------------------

namespace {

int64_t wrap_shape_dim(int64_t dim, int64_t ndim) {
  if (dim < -ndim || dim >= ndim) {
    TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
             -ndim, ", ", ndim - 1, "], but got ", dim, ")");
  }
  return dim < 0 ? dim + ndim : dim;
}

int64_t checked_pixel_factor(int64_t factor, const char* op) {
  if (factor <= 0) {
    TP_THROW(RuntimeError, op, " expects a positive factor, but got ", factor);
  }
  if (factor > std::numeric_limits<int64_t>::max() / factor) {
    TP_THROW(ValueError, op, ": factor is too large");
  }
  return factor * factor;
}

int64_t checked_pixel_extent(int64_t extent, int64_t factor, const char* op) {
  if (extent > std::numeric_limits<int64_t>::max() / factor) {
    TP_THROW(ValueError, op, ": output dimension is too large");
  }
  return extent * factor;
}

int64_t checked_shape_add(int64_t lhs, int64_t rhs, const char* op) {
  if (lhs < 0 || rhs < 0 ||
      lhs > std::numeric_limits<int64_t>::max() - rhs) {
    TP_THROW(ValueError, op, ": output size is too large");
  }
  return lhs + rhs;
}

template <typename T>
T cast_jagged_pad_val(double v) {
  if constexpr (std::is_same_v<T, bool>) {
    return v != 0.0;
  } else if constexpr (std::is_integral_v<T>) {
    if (std::isinf(v)) {
      return v > 0.0 ? std::numeric_limits<T>::max()
                     : std::numeric_limits<T>::lowest();
    }
    return static_cast<T>(v);
  } else {
    return Scalar(v).to<T>();
  }
}

template <typename T>
void dispatch_jagged_to_padded(const Tensor& values_c, const Tensor& offsets_c,
                               const Tensor& padded, T pad_val, uint64_t total,
                               uint64_t max_len, uint64_t inner,
                               uint64_t total_values_rows) {
  const std::string kernel =
      "jagged_to_padded_dense_" + scalarToMetalTypeString(padded.dtype());
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, values_c, offsets_c, padded, pad_val, total,
                  max_len, inner, total_values_rows);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total));
    }
  });
}

template <typename T>
void dispatch_padded_to_jagged(const Tensor& padded_c, const Tensor& offsets_c,
                               const Tensor& values, T zero_val, uint64_t total,
                               uint64_t batch, uint64_t max_len,
                               uint64_t inner) {
  const std::string kernel =
      "padded_dense_to_jagged_" + scalarToMetalTypeString(values.dtype());
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, padded_c, offsets_c, values, zero_val, total, batch,
                  max_len, inner);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total));
    }
  });
}

} // namespace

Tensor trace_kernel(const Tensor& self) {
  if (self.dim() != 2) {
    TP_THROW(RuntimeError,
             "trace: expected a matrix, but got tensor with dim ", self.dim());
  }
  return self.diagonal().sum();
}

Tensor diagflat_kernel(const Tensor& self, int64_t offset) {
  Tensor flat = ops::reshape(self, {-1});
  return ops::diag(flat, offset);
}

Tensor rot90_kernel(const Tensor& self, int64_t k,
                    const std::vector<int64_t>& dims) {
  const int64_t total_dims = self.dim();
  if (dims.size() != 2) {
    TP_THROW(RuntimeError, "expected total rotation dims == 2, but got dims = ",
             dims.size());
  }
  if (total_dims < 2) {
    TP_THROW(RuntimeError,
             "expected total dims >= 2, but got total dims = ", total_dims);
  }
  const int64_t dim0 = wrap_shape_dim(dims[0], total_dims);
  const int64_t dim1 = wrap_shape_dim(dims[1], total_dims);
  if (dim0 == dim1) {
    TP_THROW(RuntimeError,
             "expected rotation dims to be different, but got dim0 = ", dims[0],
             " and dim1 = ", dims[1]);
  }
  k = ((k % 4) + 4) % 4;
  switch (k) {
    case 1:
      return flip_kernel(self, {dim1}).transpose(dim0, dim1);
    case 2:
      return flip_kernel(self, {dim0, dim1});
    case 3:
      return flip_kernel(self, {dim0}).transpose(dim0, dim1);
    default:
      return self.clone();
  }
}

Tensor pixel_shuffle_kernel(const Tensor& self, int64_t upscale_factor) {
  if (self.dim() < 3) {
    TP_THROW(RuntimeError,
             "pixel_shuffle expects input to have at least 3 dimensions, but "
             "got input with ",
             self.dim(), " dimension(s)");
  }
  const int64_t r = upscale_factor;
  const int64_t r2 = checked_pixel_factor(r, "pixel_shuffle");
  const int64_t in_c = self.size(-3);
  if (in_c % r2 != 0) {
    TP_THROW(RuntimeError,
             "pixel_shuffle: channel dim must be divisible by r^2");
  }
  const int64_t out_c = in_c / r2;
  const int64_t h = self.size(-2);
  const int64_t w = self.size(-1);
  const int64_t out_h = checked_pixel_extent(h, r, "pixel_shuffle");
  const int64_t out_w = checked_pixel_extent(w, r, "pixel_shuffle");

  const int64_t batch_dims = self.dim() - 3;
  std::vector<int64_t> view_shape;
  view_shape.reserve(static_cast<size_t>(batch_dims + 5));
  std::vector<int64_t> out_shape;
  out_shape.reserve(static_cast<size_t>(batch_dims + 3));
  for (int64_t i = 0; i < batch_dims; ++i) {
    view_shape.push_back(self.size(i));
    out_shape.push_back(self.size(i));
  }
  view_shape.insert(view_shape.end(), {out_c, r, r, h, w});
  out_shape.insert(out_shape.end(), {out_c, out_h, out_w});
  if (self.numel() == 0) {
    return Tensor::empty(out_shape, self.dtype(), self.device());
  }
  std::vector<int64_t> perm;
  perm.reserve(static_cast<size_t>(batch_dims + 5));
  for (int64_t i = 0; i < batch_dims; ++i) perm.push_back(i);
  // [..., C, r_h, r_w, H, W] -> [..., C, H, r_h, W, r_w]
  perm.insert(perm.end(), {batch_dims, batch_dims + 3, batch_dims + 1,
                           batch_dims + 4, batch_dims + 2});
  return self.contiguous().reshape(view_shape).permute(perm).contiguous().reshape(
      out_shape);
}

Tensor pixel_unshuffle_kernel(const Tensor& self, int64_t downscale_factor) {
  if (self.dim() < 3) {
    TP_THROW(RuntimeError,
             "pixel_unshuffle expects input to have at least 3 dimensions, but "
             "got input with ",
             self.dim(), " dimension(s)");
  }
  const int64_t r = downscale_factor;
  const int64_t r2 = checked_pixel_factor(r, "pixel_unshuffle");
  const int64_t in_c = self.size(-3);
  const int64_t in_h = self.size(-2);
  const int64_t in_w = self.size(-1);
  if (in_h % r != 0 || in_w % r != 0) {
    TP_THROW(RuntimeError,
             "pixel_unshuffle: spatial dims must be divisible by r");
  }
  if (in_c > std::numeric_limits<int64_t>::max() / r2) {
    TP_THROW(ValueError,
             "pixel_unshuffle: output channel dimension is too large");
  }
  const int64_t out_c = in_c * r2;
  const int64_t out_h = in_h / r;
  const int64_t out_w = in_w / r;

  const int64_t batch_dims = self.dim() - 3;
  std::vector<int64_t> view_shape;
  view_shape.reserve(static_cast<size_t>(batch_dims + 5));
  std::vector<int64_t> out_shape;
  out_shape.reserve(static_cast<size_t>(batch_dims + 3));
  for (int64_t i = 0; i < batch_dims; ++i) {
    view_shape.push_back(self.size(i));
    out_shape.push_back(self.size(i));
  }
  view_shape.insert(view_shape.end(), {in_c, out_h, r, out_w, r});
  out_shape.insert(out_shape.end(), {out_c, out_h, out_w});
  if (self.numel() == 0) {
    return Tensor::empty(out_shape, self.dtype(), self.device());
  }
  std::vector<int64_t> perm;
  perm.reserve(static_cast<size_t>(batch_dims + 5));
  for (int64_t i = 0; i < batch_dims; ++i) perm.push_back(i);
  // [..., C, H_out, r_h, W_out, r_w] -> [..., C, r_h, r_w, H_out, W_out]
  perm.insert(perm.end(), {batch_dims, batch_dims + 2, batch_dims + 4,
                           batch_dims + 1, batch_dims + 3});
  return self.contiguous().reshape(view_shape).permute(perm).contiguous().reshape(
      out_shape);
}

Tensor channel_shuffle_kernel(const Tensor& self, int64_t groups) {
  if (self.dim() <= 2) {
    TP_THROW(RuntimeError,
             "channel_shuffle expects input with more than 2 dimensions");
  }
  if (groups <= 0) {
    TP_THROW(RuntimeError, "channel_shuffle: groups must be positive, but got ",
             groups);
  }
  const int64_t N = self.size(0);
  const int64_t C = self.size(1);
  if (C % groups != 0) {
    TP_THROW(RuntimeError,
             "channel_shuffle: channel dim not divisible by groups");
  }
  const auto out_shape = static_cast<std::vector<int64_t>>(self.shape());
  if (self.numel() == 0) {
    return Tensor::empty(out_shape, self.dtype(), self.device());
  }
  const int64_t cg = C / groups;
  std::vector<int64_t> view_shape{N, groups, cg};
  for (int64_t i = 2; i < self.dim(); ++i) view_shape.push_back(self.size(i));
  return self.contiguous()
      .reshape(view_shape)
      .transpose(1, 2)
      .contiguous()
      .reshape(out_shape);
}

// ---------------------------------------------------------------------------
// select_scatter / slice_scatter / select_backward / squeeze_backward
// ---------------------------------------------------------------------------

Tensor select_scatter_kernel(const Tensor& self, const Tensor& src, int64_t dim,
                             int64_t index) {
  dim = wrap_shape_dim(dim, self.dim());
  Tensor output = self.clone();
  Tensor target = output.select(dim, index);
  if (target.shape() != src.shape()) {
    TP_THROW(RuntimeError,
             "expected src to have a size equal to the target slice");
  }
  target.copy_(src);
  return output;
}

Tensor slice_scatter_kernel(const Tensor& self, const Tensor& src, int64_t dim,
                            std::optional<int64_t> start,
                            std::optional<int64_t> end, int64_t step) {
  if (step <= 0) {
    TP_THROW(RuntimeError, "slice_scatter: step must be positive");
  }
  dim = wrap_shape_dim(dim, self.dim());
  const int64_t length = self.size(dim);
  int64_t begin = start.value_or(0);
  int64_t finish = end.value_or(length);
  if (begin < 0) begin += length;
  if (finish < 0) finish += length;
  begin = std::max<int64_t>(0, std::min<int64_t>(begin, length));
  finish = std::max<int64_t>(0, std::min<int64_t>(finish, length));
  if (finish < begin) finish = begin;
  Tensor output = self.clone();
  Tensor target = output.slice(dim, begin, finish, step);
  if (target.shape() != src.shape()) {
    TP_THROW(RuntimeError,
             "expected src to have a size equal to the target slice");
  }
  target.copy_(src);
  return output;
}

Tensor select_backward_kernel(const Tensor& grad_output, const Tensor& self,
                              int64_t dim, int64_t index) {
  if (self.is_sparse()) {
    TP_THROW(RuntimeError,
             "select(): gradient w.r.t. sparse COO tensors is not supported");
  }
  Tensor grad_input = Tensor::zeros(
      static_cast<std::vector<int64_t>>(self.shape()), grad_output.dtype(),
      grad_output.device());
  grad_input.select(dim, index).copy_(grad_output);
  return grad_input;
}

Tensor squeeze_backward_kernel(const Tensor& grad, const Tensor& self) {
  return grad.reshape(static_cast<std::vector<int64_t>>(self.shape()));
}

// ---------------------------------------------------------------------------
// block_diag / cartesian_prod / repeat_interleave.Tensor
// ---------------------------------------------------------------------------

Tensor block_diag_kernel(const std::vector<Tensor>& tensors) {
  if (tensors.empty()) {
    return Tensor::empty({1, 0}, DType::Float32, Device(DeviceType::MPS));
  }
  const Device device = tensors[0].device();
  DType out_dtype = tensors[0].dtype();
  int64_t rows = 0;
  int64_t cols = 0;
  std::vector<Tensor> blocks2d;
  blocks2d.reserve(tensors.size());
  for (size_t idx = 0; idx < tensors.size(); ++idx) {
    const Tensor& t = tensors[idx];
    if (t.device() != device) {
      TP_THROW(RuntimeError,
               "block_diag: input tensors must all be on the same device.");
    }
    out_dtype = promoteTypes(out_dtype, t.dtype());
    const int64_t nd = t.dim();
    if (nd > 2) {
      TP_THROW(RuntimeError,
               "block_diag: Input tensors must have 2 or fewer dimensions. "
               "Input ",
               static_cast<int64_t>(idx), " has ", nd, " dimensions");
    }
    Tensor b2 = t;
    if (nd == 1) {
      b2 = t.expand({1, t.size(0)});
    } else if (nd == 0) {
      b2 = t.expand({1, 1});
    }
    blocks2d.push_back(b2);
    rows = checked_shape_add(rows, b2.size(0), "block_diag");
    cols = checked_shape_add(cols, b2.size(1), "block_diag");
  }
  Tensor out = Tensor::zeros({rows, cols}, out_dtype, device);
  int64_t off0 = 0;
  int64_t off1 = 0;
  for (const Tensor& b : blocks2d) {
    out.slice(0, off0, off0 + b.size(0))
        .slice(1, off1, off1 + b.size(1))
        .copy_(b);
    off0 = checked_shape_add(off0, b.size(0), "block_diag");
    off1 = checked_shape_add(off1, b.size(1), "block_diag");
  }
  return out;
}

Tensor cartesian_prod_kernel(const std::vector<Tensor>& tensors) {
  for (const Tensor& t : tensors) {
    if (t.dim() != 1) {
      TP_THROW(RuntimeError, "Expect a 1D vector, but got shape ",
               t.shape().toString());
    }
  }
  if (tensors.size() == 1) {
    return tensors[0];
  }
  std::vector<Tensor> grids = ops::meshgrid(tensors, "ij");
  for (Tensor& g : grids) {
    g = ops::flatten(g, 0, -1);
  }
  return stack_kernel(grids, 1);
}

Tensor repeat_interleave_tensor_kernel(const Tensor& repeats,
                                       std::optional<int64_t> output_size) {
  TP_CHECK(repeats.dim() == 1,
           "repeat_interleave: repeats must be 1-dimensional");
  TP_CHECK(repeats.dtype() == DType::Int8 || repeats.dtype() == DType::UInt8 ||
               repeats.dtype() == DType::Int16 ||
               repeats.dtype() == DType::Int32 ||
               repeats.dtype() == DType::Int64,
           "repeats must have an 8/16/32/64-bit integer dtype");
  if (repeats.numel() == 0) {
    return Tensor::empty({0}, repeats.dtype(), repeats.device());
  }

  const DType orig_dt = repeats.dtype();
  const DType work_dt =
      (orig_dt == DType::Int64) ? DType::Int64 : DType::Int32;
  Tensor rep = (orig_dt == work_dt) ? repeats : repeats.to(work_dt);
  rep = materializeForGraph(rep);
  const int64_t size = rep.numel();
  Tensor ends = materializeForGraph(ops::cumsum(rep, 0, DType::Int64));

  int64_t total = 0;
  if (output_size.has_value()) {
    total = *output_size;
    TP_CHECK(total >= 0, "repeat_interleave: output_size must be non-negative");
  } else {
    TP_CHECK(!ops::any(ops::lt(rep, Scalar(0))).item().to<bool>(),
             "repeats can not be negative");
    synchronizeHostAccess();
    total = ends.data_ptr<int64_t>()[size - 1];
  }
  if (total == 0) {
    return Tensor::empty({0}, orig_dt, repeats.device());
  }

  Tensor result = Tensor::empty({total}, work_dt, repeats.device());
  const uint64_t size_u = static_cast<uint64_t>(size);
  const uint64_t total_u = static_cast<uint64_t>(total);
  const std::string kernel =
      "repeat_interleave_fill_" + scalarToMetalTypeString(work_dt);
  auto pso =
      MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(kernel);
  const NSUInteger num_warps =
      static_cast<NSUInteger>(std::min<int64_t>(size, 16384));
  const NSUInteger total_threads = num_warps * 32;
  const NSUInteger tg =
      std::min<NSUInteger>(total_threads,
                           std::min<NSUInteger>([pso maxTotalThreadsPerThreadgroup], 256));
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, rep, ends, result, size_u, total_u);
      [encoder dispatchThreads:MTLSizeMake(total_threads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
  });
  return (work_dt == orig_dt) ? result : result.to(orig_dt);
}

// ---------------------------------------------------------------------------
// set_ storage metadata ops
// ---------------------------------------------------------------------------

Tensor& set_tensor_kernel(Tensor& self, const Tensor& source) {
  return native::set_tensor_native(self, source);
}

Tensor& set_storage_kernel(Tensor& self, Storage source) {
  return native::set_storage_native(self, std::move(source));
}

Tensor& set_storage_offset_kernel(Tensor& self, Storage source,
                                  int64_t storage_offset,
                                  const std::vector<int64_t>& size,
                                  const std::vector<int64_t>& stride) {
  return native::set_storage_offset_native(self, std::move(source),
                                           storage_offset, size, stride);
}

Tensor& set_empty_kernel(Tensor& self) {
  return native::reset_tensor_storage_native(self, DeviceType::MPS);
}

// ---------------------------------------------------------------------------
// _jagged_to_padded_dense_forward / _padded_dense_to_jagged_forward
// ---------------------------------------------------------------------------

Tensor jagged_to_padded_dense_forward_kernel(
    const Tensor& values, const std::vector<Tensor>& offsets_list,
    const std::vector<int64_t>& max_lengths, double padding_value) {
  if (offsets_list.size() != 1 || max_lengths.size() != 1) {
    TP_THROW(RuntimeError,
             "_jagged_to_padded_dense_forward(): only a single jagged dim is "
             "supported for now");
  }
  const Tensor& offsets = offsets_list[0];
  if (offsets.dim() != 1 || offsets.dtype() != DType::Int64 ||
      offsets.size(0) < 1) {
    TP_THROW(RuntimeError,
             "_jagged_to_padded_dense_forward(): expected 1-D Int64 offsets");
  }
  if (values.dim() < 1) {
    TP_THROW(RuntimeError,
             "_jagged_to_padded_dense_forward(): expected values of rank at "
             "least 1");
  }
  const int64_t batch = offsets.size(0) - 1;
  const int64_t max_length = max_lengths[0];
  if (max_length < 0) {
    TP_THROW(ValueError,
             "_jagged_to_padded_dense_forward(): max_length must be "
             "non-negative");
  }
  std::vector<int64_t> padded_shape{batch, max_length};
  int64_t inner = 1;
  for (int64_t j = 1; j < values.dim(); ++j) {
    padded_shape.push_back(values.size(j));
    inner *= values.size(j);
  }
  Tensor padded = Tensor::empty(padded_shape, values.dtype(), values.device());
  const int64_t total = batch * max_length * inner;
  if (total == 0) {
    return padded;
  }
  Tensor values_c = materializeForGraph(values);
  Tensor offsets_dev = offsets.device() == values.device()
      ? offsets
      : offsets.to(values.device());
  Tensor offsets_c = materializeForGraph(offsets_dev);
  const uint64_t total_u = static_cast<uint64_t>(total);
  const uint64_t max_len_u = static_cast<uint64_t>(max_length);
  const uint64_t inner_u = static_cast<uint64_t>(inner);
  const uint64_t rows_u = static_cast<uint64_t>(values_c.size(0));

  switch (values.dtype()) {
    case DType::Float32:
      dispatch_jagged_to_padded<float>(
          values_c, offsets_c, padded, cast_jagged_pad_val<float>(padding_value),
          total_u, max_len_u, inner_u, rows_u);
      return padded;
    case DType::Float16:
      dispatch_jagged_to_padded<Half>(
          values_c, offsets_c, padded, cast_jagged_pad_val<Half>(padding_value),
          total_u, max_len_u, inner_u, rows_u);
      return padded;
    case DType::BFloat16:
      dispatch_jagged_to_padded<BFloat16>(
          values_c, offsets_c, padded,
          cast_jagged_pad_val<BFloat16>(padding_value), total_u, max_len_u,
          inner_u, rows_u);
      return padded;
    case DType::Int64:
      dispatch_jagged_to_padded<int64_t>(
          values_c, offsets_c, padded,
          cast_jagged_pad_val<int64_t>(padding_value), total_u, max_len_u,
          inner_u, rows_u);
      return padded;
    case DType::Int32:
      dispatch_jagged_to_padded<int32_t>(
          values_c, offsets_c, padded,
          cast_jagged_pad_val<int32_t>(padding_value), total_u, max_len_u,
          inner_u, rows_u);
      return padded;
    case DType::Int16:
      dispatch_jagged_to_padded<int16_t>(
          values_c, offsets_c, padded,
          cast_jagged_pad_val<int16_t>(padding_value), total_u, max_len_u,
          inner_u, rows_u);
      return padded;
    case DType::Int8:
      dispatch_jagged_to_padded<int8_t>(
          values_c, offsets_c, padded,
          cast_jagged_pad_val<int8_t>(padding_value), total_u, max_len_u,
          inner_u, rows_u);
      return padded;
    case DType::UInt8:
      dispatch_jagged_to_padded<uint8_t>(
          values_c, offsets_c, padded,
          cast_jagged_pad_val<uint8_t>(padding_value), total_u, max_len_u,
          inner_u, rows_u);
      return padded;
    case DType::Bool:
      dispatch_jagged_to_padded<bool>(
          values_c, offsets_c, padded, cast_jagged_pad_val<bool>(padding_value),
          total_u, max_len_u, inner_u, rows_u);
      return padded;
    default:
      TP_THROW(TypeError,
               "_jagged_to_padded_dense_forward: unsupported dtype on MPS");
  }
}

Tensor padded_dense_to_jagged_forward_kernel(
    const Tensor& padded, const std::vector<Tensor>& offsets_list,
    std::optional<int64_t> total_l) {
  if (offsets_list.size() != 1) {
    TP_THROW(RuntimeError,
             "_padded_dense_to_jagged_forward(): only a single jagged dim is "
             "supported for now");
  }
  const Tensor& offsets = offsets_list[0];
  if (offsets.dim() != 1 || offsets.dtype() != DType::Int64 ||
      offsets.size(0) < 1) {
    TP_THROW(RuntimeError,
             "_padded_dense_to_jagged_forward(): expected 1-D Int64 offsets");
  }
  if (padded.dim() < 2) {
    TP_THROW(RuntimeError,
             "_padded_dense_to_jagged_forward(): expected a padded batch of "
             "rank at least 2");
  }
  const int64_t batch = offsets.size(0) - 1;
  if (padded.size(0) != batch) {
    TP_THROW(RuntimeError,
             "_padded_dense_to_jagged_forward(): padded batch size must match "
             "offsets.size(0) - 1");
  }
  Tensor offsets_dev = offsets.device() == padded.device()
      ? offsets
      : offsets.to(padded.device());
  Tensor offsets_c = materializeForGraph(offsets_dev);
  int64_t total_length = 0;
  if (total_l.has_value()) {
    total_length = *total_l;
    if (total_length < 0) {
      TP_THROW(ValueError,
               "_padded_dense_to_jagged_forward(): total_L must be "
               "non-negative");
    }
  } else {
    synchronizeHostAccess();
    total_length = offsets_c.data_ptr<int64_t>()[batch];
  }
  std::vector<int64_t> values_shape{total_length};
  int64_t inner = 1;
  for (int64_t j = 2; j < padded.dim(); ++j) {
    values_shape.push_back(padded.size(j));
    inner *= padded.size(j);
  }
  Tensor values = Tensor::empty(values_shape, padded.dtype(), padded.device());
  const int64_t total = total_length * inner;
  if (total == 0) {
    return values;
  }
  Tensor padded_c = materializeForGraph(padded);
  const uint64_t total_u = static_cast<uint64_t>(total);
  const uint64_t batch_u = static_cast<uint64_t>(batch);
  const uint64_t max_len_u = static_cast<uint64_t>(padded_c.size(1));
  const uint64_t inner_u = static_cast<uint64_t>(inner);

  switch (padded.dtype()) {
    case DType::Float32:
      dispatch_padded_to_jagged<float>(padded_c, offsets_c, values, 0.0f,
                                       total_u, batch_u, max_len_u, inner_u);
      return values;
    case DType::Float16:
      dispatch_padded_to_jagged<Half>(padded_c, offsets_c, values, Half(0.0f),
                                      total_u, batch_u, max_len_u, inner_u);
      return values;
    case DType::BFloat16:
      dispatch_padded_to_jagged<BFloat16>(padded_c, offsets_c, values,
                                          BFloat16(0.0f), total_u, batch_u,
                                          max_len_u, inner_u);
      return values;
    case DType::Int64:
      dispatch_padded_to_jagged<int64_t>(padded_c, offsets_c, values, 0,
                                         total_u, batch_u, max_len_u, inner_u);
      return values;
    case DType::Int32:
      dispatch_padded_to_jagged<int32_t>(padded_c, offsets_c, values, 0,
                                         total_u, batch_u, max_len_u, inner_u);
      return values;
    case DType::Int16:
      dispatch_padded_to_jagged<int16_t>(padded_c, offsets_c, values, 0,
                                         total_u, batch_u, max_len_u, inner_u);
      return values;
    case DType::Int8:
      dispatch_padded_to_jagged<int8_t>(padded_c, offsets_c, values, 0,
                                        total_u, batch_u, max_len_u, inner_u);
      return values;
    case DType::UInt8:
      dispatch_padded_to_jagged<uint8_t>(padded_c, offsets_c, values, 0,
                                         total_u, batch_u, max_len_u, inner_u);
      return values;
    case DType::Bool:
      dispatch_padded_to_jagged<bool>(padded_c, offsets_c, values, false,
                                      total_u, batch_u, max_len_u, inner_u);
      return values;
    default:
      TP_THROW(TypeError,
               "_padded_dense_to_jagged_forward: unsupported dtype on MPS");
  }
}

TENSORPLAY_LIBRARY_IMPL(MPS, ShapeKernels) {
  m.impl("cat", cat_kernel);
  m.impl("concat", concat_kernel);
  m.impl("concatenate", concatenate_kernel);
  m.impl("_chunk_cat", chunk_cat_kernel);
  m.impl("_chunk_cat.out", chunk_cat_out_kernel);
  m.impl("stack", stack_kernel);
  m.impl("embedding", embedding_kernel);
  m.impl("flip", flip_kernel);
  m.impl("roll", roll_kernel);
  m.impl("rot90", rot90_kernel);
  m.impl("narrow", narrow_kernel);
  m.impl("split_with_sizes", split_with_sizes_kernel);
  m.impl("broadcast_tensors", broadcast_tensors_kernel);
  m.impl("trace", trace_kernel);
  m.impl("diagflat", diagflat_kernel);
  m.impl("pixel_shuffle", pixel_shuffle_kernel);
  m.impl("pixel_unshuffle", pixel_unshuffle_kernel);
  m.impl("channel_shuffle", channel_shuffle_kernel);
  m.impl("select_scatter", select_scatter_kernel);
  m.impl("slice_scatter", slice_scatter_kernel);
  m.impl("select_backward", select_backward_kernel);
  m.impl("squeeze_backward", squeeze_backward_kernel);
  m.impl("block_diag", block_diag_kernel);
  m.impl("cartesian_prod", cartesian_prod_kernel);
  m.impl("repeat_interleave.Tensor", repeat_interleave_tensor_kernel);
  m.impl("set_", set_empty_kernel);
  m.impl("set_.source_Storage", set_storage_kernel);
  m.impl("set_.source_Storage_storage_offset", set_storage_offset_kernel);
  m.impl("set_.source_Tensor", set_tensor_kernel);
  m.impl("_jagged_to_padded_dense_forward",
         jagged_to_padded_dense_forward_kernel);
  m.impl("_padded_dense_to_jagged_forward",
         padded_dense_to_jagged_forward_kernel);
}

} // namespace mps
} // namespace tensorplay