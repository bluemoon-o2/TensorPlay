// Contiguous-input block copy (cat/stack) and general strided + dtype-cast
// copy kernels for the MPS backend.

#include <metal_stdlib>
#include "Copy.h"
#include "utils.h"

using namespace metal;
using namespace p10::metal;

// Contiguous-input block copy into a regularly strided destination.
//
// The input is a contiguous run of bytes. Consecutive `slice_bytes` runs land
// at `off_bytes + k * out_stride_bytes` in the destination; `base` is the
// offset of the chunk this launch covers, and `nbytes` its length. The copy
// unit is 16 bytes and the tail (or a run that would cross a slice boundary)
// falls back to per-byte stores.
kernel void strided_block_copy(
    device const uchar* input [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    constant StridedBlockCopyParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const uint pos = tid * 16u;
  if (pos >= params.nbytes) {
    return;
  }
  const ulong g = params.base + pos;
  const uint run = min(16u, params.nbytes - pos);
  // The whole input is one slice: the destination is a single run.
  if (params.flat != 0) {
    copy_bytes_aligned(output + params.off_bytes + g, input + g, run);
    return;
  }
  const ulong o = g / params.slice_bytes;
  const ulong j = g - o * params.slice_bytes;
  device uchar* dst =
      output + o * params.out_stride_bytes + params.off_bytes + j;
  device const uchar* src = input + g;
  if (params.slice_bytes - j >= run) {
    copy_bytes_aligned(dst, src, run);
    return;
  }
  for (uint i = 0; i < run; ++i) {
    const ulong gg = g + i;
    const ulong oo = gg / params.slice_bytes;
    output[oo * params.out_stride_bytes + params.off_bytes +
           (gg - oo * params.slice_bytes)] = input[gg];
  }
}

// ---------------------------------------------------------------------------
// Function-constant-specialized strided & dtype-converting copy kernel.
// Supports all 9 native Metal dtypes and arbitrary collapsed strides up to 16D.
// ---------------------------------------------------------------------------

constant uint kCopyDstDType [[function_constant(0)]];
constant uint kCopySrcDType [[function_constant(1)]];
constant bool kCopyDense1D [[function_constant(2)]];

inline bool is_copy_int_or_bool(uint dt) {
  return dt >= kCopyInt64;
}

inline long load_as_int64(const device uchar* base, long idx, uint dt) {
  switch (dt) {
    case kCopyInt64:
      return reinterpret_cast<const device long*>(base)[idx];
    case kCopyInt32:
      return static_cast<long>(reinterpret_cast<const device int*>(base)[idx]);
    case kCopyInt16:
      return static_cast<long>(reinterpret_cast<const device short*>(base)[idx]);
    case kCopyInt8:
      return static_cast<long>(reinterpret_cast<const device char*>(base)[idx]);
    case kCopyUInt8:
      return static_cast<long>(base[idx]);
    case kCopyBool:
      return base[idx] != 0 ? 1L : 0L;
    default:
      return 0L;
  }
}

inline void store_from_int64(device uchar* base, long idx, long v, uint dt) {
  switch (dt) {
    case kCopyInt64:
      reinterpret_cast<device long*>(base)[idx] = v;
      break;
    case kCopyInt32:
      reinterpret_cast<device int*>(base)[idx] = static_cast<int>(v);
      break;
    case kCopyInt16:
      reinterpret_cast<device short*>(base)[idx] = static_cast<short>(v);
      break;
    case kCopyInt8:
      reinterpret_cast<device char*>(base)[idx] = static_cast<char>(v);
      break;
    case kCopyUInt8:
      base[idx] = static_cast<uchar>(v);
      break;
    case kCopyBool:
      base[idx] = (v != 0L) ? uchar(1) : uchar(0);
      break;
    default:
      break;
  }
}

inline float load_as_float(const device uchar* base, long idx, uint dt) {
  switch (dt) {
    case kCopyFloat32:
      return reinterpret_cast<const device float*>(base)[idx];
    case kCopyFloat16:
      return static_cast<float>(reinterpret_cast<const device half*>(base)[idx]);
    case kCopyBFloat16:
      return static_cast<float>(reinterpret_cast<const device bfloat*>(base)[idx]);
    case kCopyInt64:
      return static_cast<float>(reinterpret_cast<const device long*>(base)[idx]);
    case kCopyInt32:
      return static_cast<float>(reinterpret_cast<const device int*>(base)[idx]);
    case kCopyInt16:
      return static_cast<float>(reinterpret_cast<const device short*>(base)[idx]);
    case kCopyInt8:
      return static_cast<float>(reinterpret_cast<const device char*>(base)[idx]);
    case kCopyUInt8:
      return static_cast<float>(base[idx]);
    case kCopyBool:
      return base[idx] != 0 ? 1.0f : 0.0f;
    default:
      return 0.0f;
  }
}

inline void store_from_float(device uchar* base, long idx, float v, uint dt) {
  switch (dt) {
    case kCopyFloat32:
      reinterpret_cast<device float*>(base)[idx] = v;
      break;
    case kCopyFloat16:
      reinterpret_cast<device half*>(base)[idx] = static_cast<half>(v);
      break;
    case kCopyBFloat16:
      reinterpret_cast<device bfloat*>(base)[idx] = static_cast<bfloat>(v);
      break;
    case kCopyInt64:
      reinterpret_cast<device long*>(base)[idx] = static_cast<long>(v);
      break;
    case kCopyInt32:
      reinterpret_cast<device int*>(base)[idx] = static_cast<int>(v);
      break;
    case kCopyInt16:
      reinterpret_cast<device short*>(base)[idx] = static_cast<short>(v);
      break;
    case kCopyInt8:
      reinterpret_cast<device char*>(base)[idx] = static_cast<char>(v);
      break;
    case kCopyUInt8:
      base[idx] = static_cast<uchar>(v);
      break;
    case kCopyBool:
      base[idx] = (v != 0.0f) ? uchar(1) : uchar(0);
      break;
    default:
      break;
  }
}

inline void copy_same_dtype(const device uchar* src, long src_idx,
                            device uchar* dst, long dst_idx, uint dt) {
  switch (dt) {
    case kCopyFloat32:
      reinterpret_cast<device float*>(dst)[dst_idx] =
          reinterpret_cast<const device float*>(src)[src_idx];
      break;
    case kCopyFloat16:
      reinterpret_cast<device half*>(dst)[dst_idx] =
          reinterpret_cast<const device half*>(src)[src_idx];
      break;
    case kCopyBFloat16:
      reinterpret_cast<device bfloat*>(dst)[dst_idx] =
          reinterpret_cast<const device bfloat*>(src)[src_idx];
      break;
    case kCopyInt64:
      reinterpret_cast<device long*>(dst)[dst_idx] =
          reinterpret_cast<const device long*>(src)[src_idx];
      break;
    case kCopyInt32:
      reinterpret_cast<device int*>(dst)[dst_idx] =
          reinterpret_cast<const device int*>(src)[src_idx];
      break;
    case kCopyInt16:
      reinterpret_cast<device short*>(dst)[dst_idx] =
          reinterpret_cast<const device short*>(src)[src_idx];
      break;
    case kCopyInt8:
      reinterpret_cast<device char*>(dst)[dst_idx] =
          reinterpret_cast<const device char*>(src)[src_idx];
      break;
    case kCopyUInt8:
      dst[dst_idx] = src[src_idx];
      break;
    case kCopyBool:
      dst[dst_idx] = src[src_idx] != 0 ? uchar(1) : uchar(0);
      break;
    default:
      break;
  }
}

kernel void strided_cast_copy(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant StridedCopyParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= params.chunk_numel) {
    return;
  }
  const ulong linear = params.base_index + static_cast<ulong>(tid);
  long src_idx;
  long dst_idx;
  if (kCopyDense1D) {
    src_idx = static_cast<long>(params.src_offset + linear);
    dst_idx = static_cast<long>(params.dst_offset + linear);
  } else if (params.base_index == 0ul && params.chunk_numel < (1u << 30)) {
    uint rem = tid;
    src_idx = static_cast<long>(params.src_offset);
    dst_idx = static_cast<long>(params.dst_offset);
    for (int d = static_cast<int>(params.ndim) - 1; d >= 0; --d) {
      const uint sz = static_cast<uint>(params.sizes[d]);
      const uint coord = rem % sz;
      rem /= sz;
      src_idx += static_cast<long>(coord) * params.src_strides[d];
      dst_idx += static_cast<long>(coord) * params.dst_strides[d];
    }
  } else {
    ulong rem = linear;
    src_idx = static_cast<long>(params.src_offset);
    dst_idx = static_cast<long>(params.dst_offset);
    for (int d = static_cast<int>(params.ndim) - 1; d >= 0; --d) {
      const ulong sz = params.sizes[d];
      const ulong coord = rem % sz;
      rem /= sz;
      src_idx += static_cast<long>(coord) * params.src_strides[d];
      dst_idx += static_cast<long>(coord) * params.dst_strides[d];
    }
  }

  if (kCopyDstDType == kCopySrcDType) {
    copy_same_dtype(src, src_idx, dst, dst_idx, kCopyDstDType);
  } else if (is_copy_int_or_bool(kCopyDstDType) &&
             is_copy_int_or_bool(kCopySrcDType)) {
    const long v = load_as_int64(src, src_idx, kCopySrcDType);
    store_from_int64(dst, dst_idx, v, kCopyDstDType);
  } else {
    const float v = load_as_float(src, src_idx, kCopySrcDType);
    store_from_float(dst, dst_idx, v, kCopyDstDType);
  }
}
