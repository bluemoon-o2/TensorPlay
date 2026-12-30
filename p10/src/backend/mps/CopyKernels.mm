#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "DistributionDispatch.h"
#include "Parallel.h"
#include "Quantizer.h"

#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MPSStream.h"
#include "backend/mps/MetalShaderLibrary.h"
#include "backend/mps/MetalUtils.h"
#include "backend/mps/kernels/Copy.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace tensorplay {
namespace mps {
namespace {

bool to_copy_dtype(DType dtype, CopyDType& out) {
  switch (dtype) {
    case DType::Float32:
      out = kCopyFloat32;
      return true;
    case DType::Float16:
      out = kCopyFloat16;
      return true;
    case DType::BFloat16:
      out = kCopyBFloat16;
      return true;
    case DType::Int64:
      out = kCopyInt64;
      return true;
    case DType::Int32:
      out = kCopyInt32;
      return true;
    case DType::Int16:
      out = kCopyInt16;
      return true;
    case DType::Int8:
      out = kCopyInt8;
      return true;
    case DType::UInt8:
      out = kCopyUInt8;
      return true;
    case DType::Bool:
      out = kCopyBool;
      return true;
    default:
      return false;
  }
}

// Collapses size-1 dimensions and merges adjacent dimensions that are mutually
// contiguous in both source and destination, minimizing index arithmetic in
// the strided Metal copy shader.
void collapse_copy_dims(const std::vector<int64_t>& sizes,
                        const std::vector<int64_t>& dst_strides,
                        const std::vector<int64_t>& src_strides,
                        std::vector<int64_t>& out_sizes,
                        std::vector<int64_t>& out_dst_strides,
                        std::vector<int64_t>& out_src_strides) {
  out_sizes.clear();
  out_dst_strides.clear();
  out_src_strides.clear();
  const size_t nd = sizes.size();
  out_sizes.reserve(nd);
  out_dst_strides.reserve(nd);
  out_src_strides.reserve(nd);

  for (size_t i = 0; i < nd; ++i) {
    if (sizes[i] == 1) {
      continue;
    }
    if (!out_sizes.empty() &&
        out_dst_strides.back() == dst_strides[i] * sizes[i] &&
        out_src_strides.back() == src_strides[i] * sizes[i]) {
      out_sizes.back() *= sizes[i];
      out_dst_strides.back() = dst_strides[i];
      out_src_strides.back() = src_strides[i];
    } else {
      out_sizes.push_back(sizes[i]);
      out_dst_strides.push_back(dst_strides[i]);
      out_src_strides.push_back(src_strides[i]);
    }
  }
}

template <typename self_t, typename src_t>
void strided_copy_mps(self_t* dst, const std::vector<int64_t>& dst_strides,
                      const src_t* src, const std::vector<int64_t>& src_strides,
                      const std::vector<int64_t>& sizes) {
  const int ndim = static_cast<int>(sizes.size());
  if (ndim == 0) {
    dst[0] = cast_value<self_t>(src[0]);
    return;
  }
  std::vector<int64_t> o_sizes, o_dstr, o_sstr;
  collapse_copy_dims(sizes, dst_strides, src_strides, o_sizes, o_dstr, o_sstr);
  const int m = static_cast<int>(o_sizes.size());
  if (m == 0) {
    *dst = cast_value<self_t>(src[0]);
    return;
  }
  std::function<void(int, int64_t, int64_t)> walk =
      [&](int dim, int64_t dst_off, int64_t src_off) {
        if (dim == m - 1) {
          const int64_t len = o_sizes[dim];
          const int64_t d_stride = o_dstr[dim];
          const int64_t s_stride = o_sstr[dim];
          for (int64_t i = 0; i < len; ++i) {
            dst[dst_off + i * d_stride] =
                cast_value<self_t>(src[src_off + i * s_stride]);
          }
          return;
        }
        for (int64_t i = 0; i < o_sizes[dim]; ++i) {
          walk(dim + 1, dst_off + i * o_dstr[dim],
               src_off + i * o_sstr[dim]);
        }
      };
  walk(0, 0, 0);
}

template <typename Func>
inline void dispatch_copy_host_dtype(DType dtype, Func&& fn) {
  switch (dtype) {
    case DType::ComplexFloat:
      fn(complex<float>{});
      return;
    case DType::ComplexDouble:
      fn(complex<double>{});
      return;
    default:
      distribution::dispatch_dtype(dtype, std::forward<Func>(fn));
      return;
  }
}

// Copies `src` into `self` through the host-visible mappings of the MPS
// shared-memory buffers. Used for non-Metal dtypes (Float64/Complex), foreign
// buffers, or idle-stream CPU->MPS unified-memory transfers.
void copy_via_host(Tensor& self, const Tensor& src) {
  const auto rm_strides = SizesAndStrides::compute_contiguous_strides(
      static_cast<std::vector<int64_t>>(self.shape()));
  const bool self_rm =
      static_cast<std::vector<int64_t>>(self.strides()) == rm_strides;
  const bool src_rm =
      static_cast<std::vector<int64_t>>(src.strides()) == rm_strides;

  // Same-dtype 1-byte Float8 transfers (CPU<->MPS / strided MPS<->MPS) copy
  // raw codes directly without going through distribution::dispatch_dtype.
  if (self.dtype() == src.dtype() && isFloat8Type(self.dtype())) {
    if (self_rm && src_rm) {
      std::memcpy(self.data_ptr(), src.data_ptr(),
                  static_cast<size_t>(self.numel()) * self.itemsize());
    } else {
      strided_copy_mps(
          static_cast<uint8_t*>(self.data_ptr()),
          static_cast<std::vector<int64_t>>(self.strides()),
          static_cast<const uint8_t*>(src.data_ptr()),
          static_cast<std::vector<int64_t>>(src.strides()),
          static_cast<std::vector<int64_t>>(self.shape()));
    }
    return;
  }

  dispatch_copy_host_dtype(self.dtype(), [&](auto self_tag) {
    using self_t = decltype(self_tag);
    dispatch_copy_host_dtype(src.dtype(), [&](auto src_tag) {
      using src_t = decltype(src_tag);
      if (self_rm && src_rm) {
        if (std::is_same_v<self_t, src_t>) {
          std::memcpy(self.data_ptr(), src.data_ptr(),
                      static_cast<size_t>(self.numel()) * self.itemsize());
          return;
        }
        self_t* d = self.data_ptr<self_t>();
        const src_t* s = src.data_ptr<src_t>();
        for (int64_t i = 0; i < self.numel(); ++i) {
          d[i] = cast_value<self_t>(s[i]);
        }
        return;
      }
      strided_copy_mps(
          self.data_ptr<self_t>(),
          static_cast<std::vector<int64_t>>(self.strides()),
          src.data_ptr<src_t>(),
          static_cast<std::vector<int64_t>>(src.strides()),
          static_cast<std::vector<int64_t>>(self.shape()));
    });
  });
}

// Stack-friendly dim collapse (zero heap allocations for ndim <= kMaxCopyDims).
// Collapses size-1 dimensions and merges adjacent mutually-contiguous dims.
size_t collapse_copy_dims_stack(const int64_t* sizes,
                                const int64_t* dst_strides,
                                const int64_t* src_strides,
                                size_t nd,
                                int64_t* out_sizes,
                                int64_t* out_dst_strides,
                                int64_t* out_src_strides) {
  size_t out_nd = 0;
  for (size_t i = 0; i < nd; ++i) {
    if (sizes[i] == 1) {
      continue;
    }
    if (out_nd > 0 &&
        out_dst_strides[out_nd - 1] == dst_strides[i] * sizes[i] &&
        out_src_strides[out_nd - 1] == src_strides[i] * sizes[i]) {
      out_sizes[out_nd - 1] *= sizes[i];
      out_dst_strides[out_nd - 1] = dst_strides[i];
      out_src_strides[out_nd - 1] = src_strides[i];
    } else {
      if (out_nd >= kMaxCopyDims) {
        return kMaxCopyDims + 1;
      }
      out_sizes[out_nd] = sizes[i];
      out_dst_strides[out_nd] = dst_strides[i];
      out_src_strides[out_nd] = src_strides[i];
      ++out_nd;
    }
  }
  return out_nd;
}

id<MTLComputePipelineState> get_block_copy_pso() {
  thread_local id<MTLComputePipelineState> cached = nil;
  if (!cached) {
    cached = MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
        "strided_block_copy");
  }
  return cached;
}

id<MTLComputePipelineState> get_strided_cast_copy_pso(CopyDType dst_dt,
                                                      CopyDType src_dt,
                                                      bool is_dense_1d) {
  // 9 CopyDType entries (0..8) x 9 x 2 dense/strided.
  thread_local id<MTLComputePipelineState> cache[9][9][2] = {};
  const uint32_t d = static_cast<uint32_t>(dst_dt);
  const uint32_t s = static_cast<uint32_t>(src_dt);
  const uint32_t f = is_dense_1d ? 1u : 0u;
  if (d < 9u && s < 9u) {
    if (!cache[d][s][f]) {
      FunctionConstantSpec spec;
      spec.setUInt32(0, d).setUInt32(1, s).setBool(2, is_dense_1d);
      cache[d][s][f] =
          MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
              "strided_cast_copy", spec);
    }
    return cache[d][s][f];
  }
  FunctionConstantSpec spec;
  spec.setUInt32(0, d).setUInt32(1, s).setBool(2, is_dense_1d);
  return MetalShaderLibrary::getBundledLibrary().getPipelineStateForFunc(
      "strided_cast_copy", spec);
}

// Fully asynchronous GPU copy (16-byte coalesced compute copy for contiguous /
// slice same-dtype transfers, blit for huge >32 MiB or graph-captured blits,
// and cached function-constant-specialized Metal shader for general strided
// and/or dtype-cast copies). Zero heap allocations on the hot path.
bool copy_mps_to_mps_gpu(Tensor& self, const Tensor& src) {
  void* src_raw = src.impl()->storage().data();
  void* dst_raw = self.impl()->storage().data();
  void* src_buf_ptr = getMTLBufferFromPointer(src_raw);
  void* dst_buf_ptr = getMTLBufferFromPointer(dst_raw);
  if (!src_buf_ptr || !dst_buf_ptr) {
    return false;
  }

  id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_ptr;
  id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_ptr;
  const uint64_t src_elem_off =
      static_cast<uint64_t>(src.impl()->storage_offset());
  const uint64_t dst_elem_off =
      static_cast<uint64_t>(self.impl()->storage_offset());

  const auto self_shape = self.shape();
  const auto self_strides_view = self.strides();
  const auto src_strides_view = src.strides();
  const size_t ndim = self_shape.size();

  // Fast exact identity check when aliasing the same buffer with identical layout.
  if (src_buf == dst_buf && self.dtype() == src.dtype() &&
      src_elem_off == dst_elem_off) {
    bool same_strides = true;
    for (size_t i = 0; i < ndim; ++i) {
      if (self_strides_view[i] != src_strides_view[i]) {
        same_strides = false;
        break;
      }
    }
    if (same_strides) {
      return true;
    }
  }

  // Fast path: contiguous same-dtype async GPU copy (ZERO COMMIT_AND_WAIT).
  // For <= 32 MiB eager copies, dispatch 16-byte-vectorized strided_block_copy
  // inside the active coalesced MTLComputeCommandEncoder so we NEVER tear down
  // kernel coalescing or switch to an MTLBlitCommandEncoder pass!
  if (self.dtype() == src.dtype() && self.is_contiguous() &&
      src.is_contiguous()) {
    const size_t itemsize = self.itemsize();
    const size_t nbytes = static_cast<size_t>(self.numel()) * itemsize;
    const size_t src_byte_off = static_cast<size_t>(src_elem_off) * itemsize;
    const size_t dst_byte_off = static_cast<size_t>(dst_elem_off) * itemsize;

    const bool overlaps =
        (src_buf == dst_buf) &&
        (src_byte_off < dst_byte_off + nbytes) &&
        (dst_byte_off < src_byte_off + nbytes);
    if (!overlaps) {
      MPSStream* stream = getCurrentMPSStream();
      constexpr size_t kCoalescedComputeCopyLimit = MB(32);
      if (nbytes <= kCoalescedComputeCopyLimit && !stream->isCapturing()) {
        id<MTLComputePipelineState> pso = get_block_copy_pso();
        if (pso) {
          run_serialized(stream->queue(), ^() {
            @autoreleasepool {
              id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
              StridedBlockCopyParams bparams{};
              bparams.base = 0;
              bparams.slice_bytes = static_cast<uint64_t>(nbytes);
              bparams.out_stride_bytes = static_cast<uint64_t>(nbytes);
              bparams.off_bytes = 0;
              bparams.nbytes = static_cast<uint32_t>(nbytes);
              bparams.flat = 1u;
              [encoder setComputePipelineState:pso];
              [encoder setBuffer:src_buf offset:src_byte_off atIndex:0];
              [encoder setBuffer:dst_buf offset:dst_byte_off atIndex:1];
              [encoder setBytes:&bparams
                         length:sizeof(StridedBlockCopyParams)
                        atIndex:2];
              mtl_dispatch1DJob(encoder, pso,
                                static_cast<NSUInteger>((nbytes + 15) / 16));
            }
          });
          return true;
        }
      }
      stream->copy(src_buf, dst_buf, nbytes, src_byte_off, dst_byte_off,
                   SyncType::NONE);
      return true;
    }
  }

  CopyDType dst_dt{};
  CopyDType src_dt{};
  if (!to_copy_dtype(self.dtype(), dst_dt) ||
      !to_copy_dtype(src.dtype(), src_dt)) {
    return false;
  }

  // Guard overlapping in-place strided/transposed copies (e.g. x.copy_(x.t()))
  // by routing through a temporary contiguous GPU buffer.
  if (src_buf == dst_buf) {
    Tensor tmp(static_cast<std::vector<int64_t>>(self_shape), src.dtype(),
               self.device());
    if (!copy_mps_to_mps_gpu(tmp, src)) {
      return false;
    }
    return copy_mps_to_mps_gpu(self, tmp);
  }

  if (ndim > kMaxCopyDims) {
    return false;
  }
  int64_t raw_sizes[kMaxCopyDims];
  int64_t raw_dstr[kMaxCopyDims];
  int64_t raw_sstr[kMaxCopyDims];
  for (size_t i = 0; i < ndim; ++i) {
    raw_sizes[i] = self_shape[i];
    raw_dstr[i] = self_strides_view[i];
    raw_sstr[i] = src_strides_view[i];
  }
  int64_t c_sizes[kMaxCopyDims];
  int64_t c_dstr[kMaxCopyDims];
  int64_t c_sstr[kMaxCopyDims];
  const size_t c_ndim = collapse_copy_dims_stack(
      raw_sizes, raw_dstr, raw_sstr, ndim, c_sizes, c_dstr, c_sstr);
  if (c_ndim > kMaxCopyDims) {
    return false;
  }

  // Fast 16-byte-vectorized path for regularly-strided 2D same-dtype slice
  // scatter copies (contiguous src -> strided dst slice with unit inner stride).
  if (self.dtype() == src.dtype() && c_ndim == 2 && c_dstr[1] == 1 &&
      c_sstr[1] == 1 && c_sstr[0] == c_sizes[1] && c_dstr[0] >= c_sizes[1]) {
    id<MTLComputePipelineState> bpso = get_block_copy_pso();
    if (bpso) {
      const size_t itemsize = self.itemsize();
      const size_t nbytes = static_cast<size_t>(self.numel()) * itemsize;
      const size_t src_byte_off = static_cast<size_t>(src_elem_off) * itemsize;
      const size_t dst_byte_off = static_cast<size_t>(dst_elem_off) * itemsize;
      const uint64_t slice_bytes = static_cast<uint64_t>(c_sizes[1]) * itemsize;
      const uint64_t out_stride_bytes =
          static_cast<uint64_t>(c_dstr[0]) * itemsize;
      constexpr size_t kChunkBytes = size_t{1} << 30;
      MPSStream* stream = getCurrentMPSStream();
      run_serialized(stream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
          [encoder setComputePipelineState:bpso];
          [encoder setBuffer:src_buf offset:src_byte_off atIndex:0];
          [encoder setBuffer:dst_buf offset:dst_byte_off atIndex:1];
          for (size_t base = 0; base < nbytes; base += kChunkBytes) {
            StridedBlockCopyParams bparams{};
            bparams.base = static_cast<uint64_t>(base);
            bparams.slice_bytes = slice_bytes;
            bparams.out_stride_bytes = out_stride_bytes;
            bparams.off_bytes = 0;
            bparams.nbytes = static_cast<uint32_t>(
                std::min<size_t>(kChunkBytes, nbytes - base));
            bparams.flat = 0u;
            [encoder setBytes:&bparams
                       length:sizeof(StridedBlockCopyParams)
                      atIndex:2];
            mtl_dispatch1DJob(
                encoder, bpso,
                static_cast<NSUInteger>((bparams.nbytes + 15) / 16));
          }
        }
      });
      return true;
    }
  }

  const bool is_dense_1d =
      c_ndim == 0 || (c_ndim == 1 && c_dstr[0] == 1 && c_sstr[0] == 1);

  id<MTLComputePipelineState> pso =
      get_strided_cast_copy_pso(dst_dt, src_dt, is_dense_1d);

  StridedCopyParams params{};
  params.dst_offset = dst_elem_off;
  params.src_offset = src_elem_off;
  params.ndim = static_cast<uint32_t>(c_ndim);
  for (size_t i = 0; i < c_ndim; ++i) {
    params.sizes[i] = static_cast<uint64_t>(c_sizes[i]);
    params.dst_strides[i] = c_dstr[i];
    params.src_strides[i] = c_sstr[i];
  }

  const uint64_t total_numel = static_cast<uint64_t>(self.numel());
  constexpr uint64_t kMaxChunk = uint64_t{1} << 30;
  MPSStream* stream = getCurrentMPSStream();
  run_serialized(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      [encoder setBuffer:src_buf offset:0 atIndex:0];
      [encoder setBuffer:dst_buf offset:0 atIndex:1];
      StridedCopyParams launch_params = params;
      for (uint64_t base = 0; base < total_numel; base += kMaxChunk) {
        launch_params.base_index = base;
        launch_params.chunk_numel = static_cast<uint32_t>(
            std::min<uint64_t>(kMaxChunk, total_numel - base));
        [encoder setBytes:&launch_params
                   length:sizeof(StridedCopyParams)
                  atIndex:2];
        mtl_dispatch1DJob(encoder, pso,
                          static_cast<NSUInteger>(launch_params.chunk_numel));
      }
    }
  });
  return true;
}

} // namespace

Tensor& copy_kernel(Tensor& self, const Tensor& src_in, bool non_blocking) {
  const bool self_q = self.impl()->quantizer() != nullptr;
  const bool src_q = src_in.impl()->quantizer() != nullptr;
  if (self_q != src_q) {
    TP_THROW(NotImplementedError,
             "mixed quantized/non-quantized copy is not implemented on the "
             "MPS backend");
  }
  if (self_q) {
    // Copy the underlying integer codes; the destination keeps its own
    // quantizer (the codes view aliases the quantized tensor's storage).
    Tensor self_codes = quantized::strip_quantizer(self);
    Tensor src_codes = quantized::strip_quantizer(src_in);
    return copy_kernel(self_codes, src_codes, non_blocking);
  }
  // The source broadcasts to the destination's shape; a source that does
  // not is refused rather than read past its own elements. When the source
  // holds the same number of elements but a different rank/shape (e.g. a
  // 1-element tensor copied into a 0-d scalar), reshape instead of expand,
  // which cannot add rank.
  const Tensor src =
      src_in.shape() == self.shape()
          ? src_in
          : (src_in.numel() == self.numel()
                 ? src_in.reshape(
                       static_cast<std::vector<int64_t>>(self.shape()))
                 : src_in.expand(
                       static_cast<std::vector<int64_t>>(self.shape())));

  if (!self.device().is_mps()) {
    TP_THROW(RuntimeError, "copy_kernel dispatched to MPS but dst is not MPS");
  }
  if (self.numel() == 0) {
    return self;
  }

  if (src.device().is_mps()) {
    if (copy_mps_to_mps_gpu(self, src)) {
      return self;
    }
    // Cold fallback for non-Metal dtypes (Float64/Complex) or foreign buffers.
    synchronizeHostAccess();
    copy_via_host(self, src);
    return self;
  }

  if (src.device().is_cpu()) {
    MPSStream* stream = getCurrentMPSStream();
    // Pinned unified-memory fast path: CPU tensors allocated through
    // MPSPinnedHostAllocator already carry a zero-copy shared MTLBuffer.
    // Encode an async GPU blit (SyncType::NONE) directly from the pinned host
    // buffer with zero staging allocation, zero 32 MiB ceiling, and zero host
    // sync when non_blocking=true (or while GPU work is already in flight).
    void* src_raw = src.impl()->storage().data();
    if (src_raw && getMTLBufferFromPointer(src_raw) != nullptr &&
        (non_blocking || stream->hasPendingWork())) {
      if (copy_mps_to_mps_gpu(self, src)) {
        if (!non_blocking) {
          stream->synchronize(SyncType::COMMIT_AND_WAIT);
        }
        return self;
      }
    }
    // Fast unified-memory path: when no GPU work is pending on the stream,
    // write directly into the shared-memory mapping with zero GPU sync.
    if (!stream->hasPendingWork()) {
      copy_via_host(self, src);
      return self;
    }
    // While GPU work is in flight, stage small/medium pageable transfers
    // through a freshly allocated pool buffer (guaranteed fence-complete by
    // the timeline allocator) followed by an async GPU copy so the GPU
    // pipeline never stalls on COMMIT_AND_WAIT.
    constexpr size_t kAsyncStagingLimit = MB(32);
    CopyDType dst_dt{};
    CopyDType src_dt{};
    const size_t src_bytes =
        static_cast<size_t>(self.numel()) * src.itemsize();
    if (src_bytes <= kAsyncStagingLimit &&
        to_copy_dtype(self.dtype(), dst_dt) &&
        to_copy_dtype(src.dtype(), src_dt)) {
      Tensor staging(static_cast<std::vector<int64_t>>(self.shape()),
                     src.dtype(), self.device());
      copy_via_host(staging, src);
      if (copy_mps_to_mps_gpu(self, staging)) {
        return self;
      }
    }
    // Large pageable transfers (> 32 MiB) or non-Metal dtypes sync before
    // writing to avoid doubling peak memory.
    synchronizeHostAccess();
    copy_via_host(self, src);
    return self;
  }

  TP_THROW(RuntimeError,
           "copy_kernel on MPS only supports CPU or MPS source, got ",
           src.device().toString());
}

TENSORPLAY_LIBRARY_IMPL(MPS, CopyKernels) {
  m.impl("copy_", copy_kernel);
}

} // namespace mps
} // namespace tensorplay
