#pragma once
// The Metal Standard Library provides the fixed-width integer types; the host
// translation unit gets them from the standard header.
#ifndef __METAL__
#include <cstdint>
#endif

#include "common.h"

// Byte geometry for one launch of strided_block_copy: consecutive
// `slice_bytes` runs of the contiguous input are placed at
// `off_bytes + k * out_stride_bytes` in the destination. `base` and `nbytes`
// select the chunk the launch covers so a copy larger than the 32-bit length
// field is split across launches.
struct StridedBlockCopyParams {
  uint64_t base;
  uint64_t slice_bytes;
  uint64_t out_stride_bytes;
  uint64_t off_bytes;
  uint32_t nbytes;
  uint32_t flat;
};

// Maximum collapsed rank supported by the general strided / cast copy kernel.
#ifdef __METAL__
constant constexpr uint32_t kMaxCopyDims = 16;
#else
static constexpr uint32_t kMaxCopyDims = 16;
#endif

enum CopyDType : uint32_t {
  kCopyFloat32 = 0,
  kCopyFloat16 = 1,
  kCopyBFloat16 = 2,
  kCopyInt64 = 3,
  kCopyInt32 = 4,
  kCopyInt16 = 5,
  kCopyInt8 = 6,
  kCopyUInt8 = 7,
  kCopyBool = 8,
};

// Parameters for strided_cast_copy (natural 8-byte alignment, 416 bytes).
struct StridedCopyParams {
  uint64_t base_index;
  uint64_t dst_offset;
  uint64_t src_offset;
  uint32_t chunk_numel;
  uint32_t ndim;
  uint64_t sizes[kMaxCopyDims];
  int64_t dst_strides[kMaxCopyDims];
  int64_t src_strides[kMaxCopyDims];
};
