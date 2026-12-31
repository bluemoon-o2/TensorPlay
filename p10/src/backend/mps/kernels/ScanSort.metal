#include <metal_array>
#include <metal_simdgroup>
#include <metal_stdlib>

#include "common.h"

using namespace metal;
using p10::metal::simdgroup_size;

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ cumsum/cumprod ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Each thread owns one (outer, inner) slice and scans `dim_size` elements
// sequentially.  Consecutive elements along the scan dim are `inner` elements
// apart in the contiguous buffer.

template <typename T, typename AccT>
kernel void cumsum_kernel(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant int& dim_size [[buffer(2)]],
    constant int& inner [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const int base = pos.y * dim_size * inner + pos.x;
  AccT acc = 0;
  for (int j = 0; j < dim_size; ++j) {
    acc += static_cast<AccT>(input[base + j * inner]);
    output[base + j * inner] = static_cast<T>(acc);
  }
}

template <typename T, typename AccT>
kernel void cumprod_kernel(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant int& dim_size [[buffer(2)]],
    constant int& inner [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
  const int base = pos.y * dim_size * inner + pos.x;
  AccT acc = 1;
  for (int j = 0; j < dim_size; ++j) {
    acc *= static_cast<AccT>(input[base + j * inner]);
    output[base + j * inner] = static_cast<T>(acc);
  }
}

// A scan down a row of consecutive elements, the shape an innermost-axis scan
// takes. One threadgroup takes one row: its threads own consecutive runs of
// kScanReads elements, scan their run, then fold the run totals across the
// threadgroup, so the row's serial chain is as long as its share of it. Rows
// longer than one pass carry the solved prefix into the next pass.
//
// The running value is `acc` -- a sum or a product, chosen at compile time --
// and `identity` is its neutral element.

P10_METAL_CONSTEXPR int kScanReads = 4;
using ScanSizes = metal::array<uint32_t, 2>;

template <typename AccT, bool Product>
inline AccT scan_combine(AccT a, AccT b) {
  return Product ? a * b : a + b;
}

template <typename AccT, bool Product>
inline AccT scan_identity() {
  return Product ? AccT(1) : AccT(0);
}

// Shuffles move 32-bit values; a 64-bit accumulator travels as the two halves
// of its bit pattern.
inline long simd_shuffle_and_fill_up(long data, long filling, ushort delta) {
  return as_type<long>(metal::simd_shuffle_and_fill_up(
      as_type<uint2>(data), as_type<uint2>(filling), delta));
}

// Inclusive scan of one value per lane, folded across the SIMD group. The
// shifting step fills the lanes below the window with the identity, so the
// result in lane j covers lanes 0..j only.
template <typename AccT, bool Product>
inline AccT scan_inclusive(AccT x) {
  for (int delta = 1; delta <= 16; delta *= 2) {
    const AccT other = simd_shuffle_and_fill_up(
        x, scan_identity<AccT, Product>(), static_cast<ushort>(delta));
    x = scan_combine<AccT, Product>(x, other);
  }
  return x;
}

template <typename AccT, bool Product>
inline AccT scan_exclusive(AccT x) {
  return simd_shuffle_and_fill_up(scan_inclusive<AccT, Product>(x),
                                  scan_identity<AccT, Product>(),
                                  static_cast<ushort>(1));
}

template <typename T, typename AccT, bool Product>
kernel void scan_rows_inner(
    device const T* in [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant ScanSizes& sizes [[buffer(2)]],
    threadgroup AccT* partials [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  const uint len = sizes[1];
  device const T* src = in + (uint64_t)tgid * (uint64_t)len;
  device T* dst = out + (uint64_t)tgid * (uint64_t)len;
  const uint groups = tptg / simdgroup_size;
  const AccT identity = scan_identity<AccT, Product>();
  // Lanes past the last group hold no run total; the fold loads the identity
  // for them, so no entry needs pre-filling and no barrier is spent on it.
  AccT carried = identity;

  for (uint base = 0; base < len; base += tptg * kScanReads) {
    const uint offset = base + tid * kScanReads;
    AccT values[kScanReads];
    for (int i = 0; i < kScanReads; ++i) {
      const uint at = offset + static_cast<uint>(i);
      values[i] = at < len ? static_cast<AccT>(src[at]) : identity;
    }
    // The thread's own run is scanned in registers; the run total joins the
    // threadgroup-wide scan.
    for (int i = 1; i < kScanReads; ++i) {
      values[i] = scan_combine<AccT, Product>(values[i - 1], values[i]);
    }
    const AccT prior = scan_exclusive<AccT, Product>(values[kScanReads - 1]);
    if (lane == simdgroup_size - 1) {
      partials[group] =
          scan_combine<AccT, Product>(prior, values[kScanReads - 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
      const AccT run = lane < groups ? partials[lane] : identity;
      partials[lane] = scan_exclusive<AccT, Product>(run);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < kScanReads; ++i) {
      const uint at = offset + static_cast<uint>(i);
      if (at < len) {
        const AccT within_group =
            scan_combine<AccT, Product>(values[i], prior);
        const AccT within_pass =
            scan_combine<AccT, Product>(within_group, partials[group]);
        dst[at] = static_cast<T>(
            scan_combine<AccT, Product>(within_pass, carried));
      }
    }
    // A row that the pass above covered whole has no later pass to hand a
    // carry to, so the row is done once the stores land and the three
    // threadgroup-wide exchanges can be skipped.
    if (base + tptg * kScanReads >= len) {
      return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The last thread holds the largest prefix of this pass; it becomes the
    // carry of the next one.
    if (group == groups - 1 && lane == simdgroup_size - 1) {
      const AccT within_pass = scan_combine<AccT, Product>(
          scan_combine<AccT, Product>(values[kScanReads - 1], prior),
          partials[group]);
      partials[0] = scan_combine<AccT, Product>(within_pass, carried);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    carried = partials[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ sort ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// One threadgroup sorts one slice. Each thread keeps four consecutive elements
// in registers; a SIMD-group bitonic network orders 128 elements without a
// barrier, then pairwise merges of ordered runs double the span inside
// threadgroup memory until the slice is whole. The slice's elements are
// `inner` apart in the contiguous buffer (slice index = threadgroup id).

// Bit-level NaN predicates immune to MTLMathModeFast (-ffinite-math-only).
template <typename T>
inline bool scan_is_nan(T /*v*/) {
  return false;
}
inline bool scan_is_nan(float v) {
  const uint u = as_type<uint>(v);
  return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
}
inline bool scan_is_nan(half v) {
  const ushort u = as_type<ushort>(v);
  return ((u & 0x7C00u) == 0x7C00u) && ((u & 0x03FFu) != 0u);
}
inline bool scan_is_nan(bfloat v) {
  const ushort u = as_type<ushort>(v);
  return ((u & 0x7F80u) == 0x7F80u) && ((u & 0x007Fu) != 0u);
}

template <typename T, bool CheckNaN = true>
inline bool sort_less(T a, T b, bool desc) {
  if IF_CONSTEXPR (CheckNaN && metal::is_floating_point_v<T>) {
    // NaN takes the extreme position so the order stays a total order: last
    // ascending, first descending. Without it equal-pair decisions disagree
    // across lanes and the same position can be emitted twice.
    const bool a_nan = scan_is_nan(a);
    const bool b_nan = scan_is_nan(b);
    if (a_nan || b_nan) {
      return desc ? (a_nan && !b_nan) : (b_nan && !a_nan);
    }
  }
  return desc ? (a > b) : (a < b);
}

// Total order over (value, original position). Positions are unique, so equal
// values stay deterministic, and padding (the largest position) follows every
// real element that shares its value.
template <typename T, bool CheckNaN = true>
inline bool sort_before(T va, uint ia, T vb, uint ib, bool desc) {
  if IF_CONSTEXPR (!CheckNaN || !metal::is_floating_point_v<T>) {
    if (va != vb) {
      return desc ? (va > vb) : (va < vb);
    }
    return ia < ib;
  }
  if (sort_less<T, CheckNaN>(va, vb, desc)) {
    return true;
  }
  if (sort_less<T, CheckNaN>(vb, va, desc)) {
    return false;
  }
  return ia < ib;
}

template <typename T, metal::enable_if_t<sizeof(T) == 1, bool> = true>
inline T sort_shuffle(T v, ushort delta) {
  return as_type<T>(uchar(simd_shuffle_xor(uint(as_type<uchar>(v)), delta)));
}

template <typename T, metal::enable_if_t<sizeof(T) == 2, bool> = true>
inline T sort_shuffle(T v, ushort delta) {
  return as_type<T>(ushort(simd_shuffle_xor(uint(as_type<ushort>(v)), delta)));
}

template <typename T, metal::enable_if_t<sizeof(T) == 4, bool> = true>
inline T sort_shuffle(T v, ushort delta) {
  return as_type<T>(simd_shuffle_xor(as_type<uint>(v), delta));
}

template <typename T, metal::enable_if_t<sizeof(T) == 8, bool> = true>
inline T sort_shuffle(T v, ushort delta) {
  const ulong u = as_type<ulong>(v);
  const uint lo = simd_shuffle_xor(uint(u), delta);
  const uint hi = simd_shuffle_xor(uint(u >> 32), delta);
  return as_type<T>(ulong(lo) | (ulong(hi) << 32));
}

inline uint sort_shuffle_index(uint v, ushort delta) {
  return simd_shuffle_xor(v, delta);
}

// Exchange partner elements held by the same thread.
template <typename T, short TN, int K, int OFFSET, bool CheckNaN = true>
inline void sort_substage_reg(thread T (&v)[TN], thread uint (&idx)[TN],
                              uint lane, bool desc) {
  const uint pbase = lane * TN;
#pragma unroll
  for (short i = 0; i < TN; ++i) {
    const short pi = i ^ OFFSET;
    if (pi > i) {
      const bool ascending = (((pbase + i) & K) == 0);
      const bool before =
          sort_before<T, CheckNaN>(v[i], idx[i], v[pi], idx[pi], desc);
      const bool swap = ascending ? !before : before;
      const T tv = v[i];
      const uint ti = idx[i];
      v[i] = swap ? v[pi] : v[i];
      idx[i] = swap ? idx[pi] : idx[i];
      v[pi] = swap ? tv : v[pi];
      idx[pi] = swap ? ti : idx[pi];
    }
  }
}

// Exchange partner elements held by another lane of the SIMD group.
template <typename T, short TN, int K, int OFFSET, bool CheckNaN = true>
inline void sort_substage_simd(thread T (&v)[TN], thread uint (&idx)[TN],
                               uint lane, bool desc) {
  constexpr ushort kLaneOffset = OFFSET / TN;
  const bool low = (lane & uint(kLaneOffset)) == 0;
  const bool ascending = (((lane * TN) & K) == 0);
#pragma unroll
  for (short i = 0; i < TN; ++i) {
    const T vp = sort_shuffle(v[i], kLaneOffset);
    const uint ip = sort_shuffle_index(idx[i], kLaneOffset);
    const bool first = sort_before<T, CheckNaN>(v[i], idx[i], vp, ip, desc);
    const bool take = first != (ascending == low);
    v[i] = take ? vp : v[i];
    idx[i] = take ? ip : idx[i];
  }
}

// Sort 32 lanes of TN elements: a bitonic network over 128 positions whose
// cross-lane stages are register exchanges inside the SIMD group.
template <typename T, short TN, bool CheckNaN = true>
inline void sort_simd_group(thread T (&v)[TN], thread uint (&idx)[TN],
                            uint lane, bool desc) {
  sort_substage_reg<T, TN, 2, 1, CheckNaN>(v, idx, lane, desc);

  sort_substage_reg<T, TN, 4, 2, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 4, 1, CheckNaN>(v, idx, lane, desc);

  sort_substage_simd<T, TN, 8, 4, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 8, 2, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 8, 1, CheckNaN>(v, idx, lane, desc);

  sort_substage_simd<T, TN, 16, 8, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 16, 4, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 16, 2, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 16, 1, CheckNaN>(v, idx, lane, desc);

  sort_substage_simd<T, TN, 32, 16, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 32, 8, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 32, 4, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 32, 2, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 32, 1, CheckNaN>(v, idx, lane, desc);

  sort_substage_simd<T, TN, 64, 32, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 64, 16, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 64, 8, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 64, 4, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 64, 2, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 64, 1, CheckNaN>(v, idx, lane, desc);

  sort_substage_simd<T, TN, 128, 64, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 128, 32, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 128, 16, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 128, 8, CheckNaN>(v, idx, lane, desc);
  sort_substage_simd<T, TN, 128, 4, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 128, 2, CheckNaN>(v, idx, lane, desc);
  sort_substage_reg<T, TN, 128, 1, CheckNaN>(v, idx, lane, desc);
}

// Number of A elements among the first `diag` outputs of merging two ordered
// runs of `asz` and `bsz` elements.
template <typename T, bool CheckNaN = true>
inline int sort_partition(threadgroup const T* A, threadgroup const uint* ai,
                          threadgroup const T* B, threadgroup const uint* bi,
                          int asz, int bsz, int diag, bool desc) {
  int lo = max(0, diag - bsz);
  int hi = min(diag, asz);
  while (lo < hi) {
    const int m = lo + (hi - lo) / 2;
    if (sort_before<T, CheckNaN>(B[diag - 1 - m], bi[diag - 1 - m], A[m],
                                 ai[m], desc)) {
      hi = m;
    } else {
      lo = m + 1;
    }
  }
  return lo;
}

// Merges TN consecutive outputs starting at the run-local offsets (a0, b0).
template <typename T, short TN, bool CheckNaN = true>
inline void sort_merge_step(threadgroup const T* A, threadgroup const uint* ai,
                            threadgroup const T* B, threadgroup const uint* bi,
                            int asz, int bsz, int a0, int b0,
                            thread T (&v)[TN], thread uint (&idx)[TN],
                            bool desc) {
  int a = a0;
  int b = b0;
#pragma unroll
  for (short i = 0; i < TN; ++i) {
    const bool take_b =
        b < bsz && (a >= asz ||
                    sort_before<T, CheckNaN>(B[b], bi[b], A[a], ai[a], desc));
    v[i] = take_b ? B[min(b, bsz - 1)] : A[min(a, asz - 1)];
    idx[i] = take_b ? bi[min(b, bsz - 1)] : ai[min(a, asz - 1)];
    a += take_b ? 0 : 1;
    b += take_b ? 1 : 0;
  }
}

// Merges the two halves of every `MT * TN`-element group in threadgroup
// memory; each thread emits its TN outputs into registers.
template <typename T, short TN, int MT, bool CheckNaN = true>
inline void sort_merge_pass(threadgroup T* tv, threadgroup uint* ti, uint lid,
                            thread T (&v)[TN], thread uint (&idx)[TN],
                            bool desc) {
  constexpr int kRun = MT * TN;
  const uint grp = lid / uint(MT);
  const uint lane = lid % uint(MT);
  const int st = kRun * int(grp);
  constexpr int kHalf = kRun / 2;
  const int diag = TN * int(lane);
  const int p = sort_partition<T, CheckNaN>(
      tv + st, ti + st, tv + st + kHalf, ti + st + kHalf, kHalf, kHalf, diag,
      desc);
  sort_merge_step<T, TN, CheckNaN>(tv + st, ti + st, tv + st + kHalf,
                                   ti + st + kHalf, kHalf, kHalf, p, diag - p,
                                   v, idx, desc);
}

template <typename T, short TPTG, short TN, bool CheckNaN>
inline void sort_merge_body(threadgroup T* local_vals,
                            threadgroup uint* local_idx,
                            thread T (&v)[TN],
                            thread uint (&idx)[TN],
                            uint tid, uint pos0, bool desc) {
  sort_simd_group<T, TN, CheckNaN>(v, idx, tid & 31u, desc);

  if (TPTG >= 64) {
#pragma unroll
    for (short i = 0; i < TN; ++i) {
      local_vals[pos0 + i] = v[i];
      local_idx[pos0 + i] = idx[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sort_merge_pass<T, TN, 64, CheckNaN>(local_vals, local_idx, tid, v, idx,
                                         desc);
  }
  if (TPTG >= 128) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (short i = 0; i < TN; ++i) {
      local_vals[pos0 + i] = v[i];
      local_idx[pos0 + i] = idx[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sort_merge_pass<T, TN, 128, CheckNaN>(local_vals, local_idx, tid, v, idx,
                                          desc);
  }
  if (TPTG >= 256) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (short i = 0; i < TN; ++i) {
      local_vals[pos0 + i] = v[i];
      local_idx[pos0 + i] = idx[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sort_merge_pass<T, TN, 256, CheckNaN>(local_vals, local_idx, tid, v, idx,
                                          desc);
  }
}

template <typename T, short TPTG, short TN>
kernel void sort_merge_kernel(
    device const T* input [[buffer(0)]],
    device T* values [[buffer(1)]],
    device long* indices [[buffer(2)]],
    constant int& sort_size [[buffer(3)]],
    constant int& inner [[buffer(4)]],
    constant int& descending [[buffer(5)]],
    constant T& sentinel [[buffer(6)]],
    threadgroup T* local_vals [[threadgroup(0)]],
    threadgroup uint* local_idx [[threadgroup(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  const int base = (tgid / inner) * sort_size * inner + (tgid % inner);
  const bool desc = descending != 0;
  constexpr int kElems = TPTG * TN;
  constexpr int kNumSG = (TPTG + 31) / 32;
  const uint pos0 = tid * TN;

  // Stage the slice through threadgroup memory with grid-stride copies, so
  // each global load and store of a SIMD group covers consecutive elements.
  // Detect NaNs once during the load so clean slices run the fast NaN-free
  // comparator throughout the bitonic network and merge passes.
  threadgroup uint sg_nan[kNumSG];
  bool local_nan = false;
  for (int i = int(tid); i < kElems; i += int(TPTG)) {
    const T val = i < sort_size ? input[base + i * inner] : sentinel;
    if IF_CONSTEXPR (metal::is_floating_point_v<T>) {
      if (i < sort_size && scan_is_nan(val)) {
        local_nan = true;
      }
    }
    local_vals[i] = val;
    local_idx[i] = i < sort_size ? uint(i) : 0xFFFFFFFFu;
  }
  if IF_CONSTEXPR (metal::is_floating_point_v<T>) {
    const bool sg_has = simd_any(local_nan);
    if ((tid & 31u) == 0u) {
      sg_nan[tid >> 5] = sg_has ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bool has_nan = false;
  if IF_CONSTEXPR (metal::is_floating_point_v<T>) {
    uint any_nan = 0u;
#pragma unroll
    for (int s = 0; s < kNumSG; ++s) {
      any_nan |= sg_nan[s];
    }
    has_nan = (any_nan != 0u);
  }

  thread T v[TN];
  thread uint idx[TN];
#pragma unroll
  for (short i = 0; i < TN; ++i) {
    v[i] = local_vals[pos0 + i];
    idx[i] = local_idx[pos0 + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!has_nan) {
    if IF_CONSTEXPR (metal::is_floating_point_v<T>) {
      // Host passes NaN as the float sentinel so padding trails even NaNs in
      // the CheckNaN=true path. When the slice has no NaNs, substitute
      // +-INFINITY for padding so the fast NaN-free comparator orders every
      // real value (including +-INFINITY, via idx < 0xFFFFFFFFu) before it.
      const T pad_val = desc ? static_cast<T>(-INFINITY)
                             : static_cast<T>(INFINITY);
#pragma unroll
      for (short i = 0; i < TN; ++i) {
        if (idx[i] == 0xFFFFFFFFu) {
          v[i] = pad_val;
        }
      }
    }
    sort_merge_body<T, TPTG, TN, false>(local_vals, local_idx, v, idx, tid,
                                        pos0, desc);
  } else {
    sort_merge_body<T, TPTG, TN, true>(local_vals, local_idx, v, idx, tid,
                                       pos0, desc);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (short i = 0; i < TN; ++i) {
    local_vals[pos0 + i] = v[i];
    local_idx[pos0 + i] = idx[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < sort_size; i += int(TPTG)) {
    values[base + i * inner] = local_vals[i];
    indices[base + i * inner] = static_cast<long>(local_idx[i]);
  }
}

// ~~~~~~~~~~~~~~~~~~~~~~~ unbounded GPU bitonic sort ~~~~~~~~~~~~~~~~~~~~~~~~~
// Handles arbitrary slice lengths > 1024 on GPU with full stability (ties
// broken by original index via `sort_before`).

constexpr constant uint kBitonicBlockElems = 512u;
constexpr constant uint kBitonicBlockThreads = 256u;

template <typename T>
kernel void bitonic_init_kernel(
    device const T* input [[buffer(0)]],
    device T* buf_v [[buffer(1)]],
    device uint* buf_i [[buffer(2)]],
    constant uint& sort_size [[buffer(3)]],
    constant uint& padded_size [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant uint& num_slices [[buffer(6)]],
    constant T& sentinel [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = ulong(num_slices) * ulong(padded_size);
  if (ulong(tid) >= total) {
    return;
  }
  const uint slice = uint(ulong(tid) / ulong(padded_size));
  const uint pos = uint(ulong(tid) - ulong(slice) * ulong(padded_size));
  if (pos < sort_size) {
    const ulong base =
        ulong(slice / inner) * ulong(sort_size) * ulong(inner) +
        ulong(slice % inner);
    buf_v[tid] = input[base + ulong(pos) * ulong(inner)];
    buf_i[tid] = pos;
  } else {
    buf_v[tid] = sentinel;
    buf_i[tid] = 0xFFFFFFFFu;
  }
}

template <typename T>
kernel void bitonic_local_init_kernel(
    device T* buf_v [[buffer(0)]],
    device uint* buf_i [[buffer(1)]],
    constant uint& padded_size [[buffer(2)]],
    constant uint& descending [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup T lv[kBitonicBlockElems];
  threadgroup uint li[kBitonicBlockElems];

  const uint blocks_per_slice = padded_size / kBitonicBlockElems;
  const uint slice = tgid / blocks_per_slice;
  const uint local_block = tgid - slice * blocks_per_slice;
  const uint block_offset = local_block * kBitonicBlockElems;
  const ulong slice_base = ulong(slice) * ulong(padded_size) + ulong(block_offset);

  lv[tid] = buf_v[slice_base + tid];
  li[tid] = buf_i[slice_base + tid];
  lv[tid + kBitonicBlockThreads] = buf_v[slice_base + tid + kBitonicBlockThreads];
  li[tid + kBitonicBlockThreads] = buf_i[slice_base + tid + kBitonicBlockThreads];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool desc = descending != 0u;
  for (uint k = 2u; k <= kBitonicBlockElems; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      const uint low_mask = j - 1u;
      const uint i0 = ((tid & ~low_mask) << 1u) | (tid & low_mask);
      const uint i1 = i0 | j;
      const bool ascending = (((block_offset + i0) & k) == 0u);
      const T v0 = lv[i0];
      const uint id0 = li[i0];
      const T v1 = lv[i1];
      const uint id1 = li[i1];
      const bool before = sort_before(v0, id0, v1, id1, desc);
      if (ascending ? !before : before) {
        lv[i0] = v1;
        li[i0] = id1;
        lv[i1] = v0;
        li[i1] = id0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  buf_v[slice_base + tid] = lv[tid];
  buf_i[slice_base + tid] = li[tid];
  buf_v[slice_base + tid + kBitonicBlockThreads] = lv[tid + kBitonicBlockThreads];
  buf_i[slice_base + tid + kBitonicBlockThreads] = li[tid + kBitonicBlockThreads];
}

template <typename T>
kernel void bitonic_global_step_kernel(
    device T* buf_v [[buffer(0)]],
    device uint* buf_i [[buffer(1)]],
    constant uint& padded_size [[buffer(2)]],
    constant uint& num_slices [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& j [[buffer(5)]],
    constant uint& descending [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  const uint pairs_per_slice = padded_size >> 1u;
  const ulong total_pairs = ulong(num_slices) * ulong(pairs_per_slice);
  if (ulong(tid) >= total_pairs) {
    return;
  }
  const uint slice = uint(ulong(tid) / ulong(pairs_per_slice));
  const uint p = uint(ulong(tid) - ulong(slice) * ulong(pairs_per_slice));
  const uint low_mask = j - 1u;
  const uint i0 = ((p & ~low_mask) << 1u) | (p & low_mask);
  const uint i1 = i0 | j;
  const bool ascending = ((i0 & k) == 0u);
  const ulong slice_base = ulong(slice) * ulong(padded_size);
  const T v0 = buf_v[slice_base + i0];
  const uint id0 = buf_i[slice_base + i0];
  const T v1 = buf_v[slice_base + i1];
  const uint id1 = buf_i[slice_base + i1];
  const bool before = sort_before(v0, id0, v1, id1, descending != 0u);
  if (ascending ? !before : before) {
    buf_v[slice_base + i0] = v1;
    buf_i[slice_base + i0] = id1;
    buf_v[slice_base + i1] = v0;
    buf_i[slice_base + i1] = id0;
  }
}

template <typename T>
kernel void bitonic_local_merge_kernel(
    device T* buf_v [[buffer(0)]],
    device uint* buf_i [[buffer(1)]],
    constant uint& padded_size [[buffer(2)]],
    constant uint& k [[buffer(3)]],
    constant uint& descending [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup T lv[kBitonicBlockElems];
  threadgroup uint li[kBitonicBlockElems];

  const uint blocks_per_slice = padded_size / kBitonicBlockElems;
  const uint slice = tgid / blocks_per_slice;
  const uint local_block = tgid - slice * blocks_per_slice;
  const uint block_offset = local_block * kBitonicBlockElems;
  const ulong slice_base = ulong(slice) * ulong(padded_size) + ulong(block_offset);

  lv[tid] = buf_v[slice_base + tid];
  li[tid] = buf_i[slice_base + tid];
  lv[tid + kBitonicBlockThreads] = buf_v[slice_base + tid + kBitonicBlockThreads];
  li[tid + kBitonicBlockThreads] = buf_i[slice_base + tid + kBitonicBlockThreads];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool desc = descending != 0u;
  const bool ascending = ((block_offset & k) == 0u);
  for (uint j = kBitonicBlockThreads; j > 0u; j >>= 1u) {
    const uint low_mask = j - 1u;
    const uint i0 = ((tid & ~low_mask) << 1u) | (tid & low_mask);
    const uint i1 = i0 | j;
    const T v0 = lv[i0];
    const uint id0 = li[i0];
    const T v1 = lv[i1];
    const uint id1 = li[i1];
    const bool before = sort_before(v0, id0, v1, id1, desc);
    if (ascending ? !before : before) {
      lv[i0] = v1;
      li[i0] = id1;
      lv[i1] = v0;
      li[i1] = id0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  buf_v[slice_base + tid] = lv[tid];
  buf_i[slice_base + tid] = li[tid];
  buf_v[slice_base + tid + kBitonicBlockThreads] = lv[tid + kBitonicBlockThreads];
  buf_i[slice_base + tid + kBitonicBlockThreads] = li[tid + kBitonicBlockThreads];
}

template <typename T>
kernel void bitonic_extract_kernel(
    device const T* buf_v [[buffer(0)]],
    device const uint* buf_i [[buffer(1)]],
    device T* values [[buffer(2)]],
    device long* indices [[buffer(3)]],
    constant uint& sort_size [[buffer(4)]],
    constant uint& padded_size [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant uint& num_slices [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = ulong(num_slices) * ulong(sort_size);
  if (ulong(tid) >= total) {
    return;
  }
  const uint slice = uint(ulong(tid) / ulong(sort_size));
  const uint pos = uint(ulong(tid) - ulong(slice) * ulong(sort_size));
  const ulong src_off = ulong(slice) * ulong(padded_size) + ulong(pos);
  const ulong base =
      ulong(slice / inner) * ulong(sort_size) * ulong(inner) +
      ulong(slice % inner);
  const ulong dst_off = base + ulong(pos) * ulong(inner);
  values[dst_off] = buf_v[src_off];
  indices[dst_off] = static_cast<long>(buf_i[src_off]);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~ fast small-K topk ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Register-only top-K (1 <= K <= 8) without sorting the entire row.

template <typename T>
inline void topk_insert_reg(thread T (&tv)[8], thread uint (&ti)[8], uint k,
                            T v, uint idx, bool largest) {
  if (!sort_before(v, idx, tv[k - 1u], ti[k - 1u], largest)) {
    return;
  }
  uint pos = k - 1u;
  while (pos > 0u && sort_before(v, idx, tv[pos - 1u], ti[pos - 1u], largest)) {
    tv[pos] = tv[pos - 1u];
    ti[pos] = ti[pos - 1u];
    --pos;
  }
  tv[pos] = v;
  ti[pos] = idx;
}

// 1 thread per slice for short slices (dim_size <= 256, e.g. MoE top-2 routing).
template <typename T>
kernel void topk_small_k_1t_kernel(
    device const T* input [[buffer(0)]],
    device T* values [[buffer(1)]],
    device long* indices [[buffer(2)]],
    constant uint& dim_size [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    constant uint& num_slices [[buffer(5)]],
    constant uint& k [[buffer(6)]],
    constant uint& largest [[buffer(7)]],
    constant T& sentinel [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= num_slices) {
    return;
  }
  const bool desc = largest != 0u;
  const ulong outer_idx = ulong(tid / inner);
  const ulong inner_idx = ulong(tid % inner);
  const ulong in_base = outer_idx * ulong(dim_size) * ulong(inner) + inner_idx;
  const ulong out_base = outer_idx * ulong(k) * ulong(inner) + inner_idx;

  T tv[8];
  uint ti[8];
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    tv[r] = sentinel;
    ti[r] = 0xFFFFFFFFu;
  }
  for (uint i = 0u; i < dim_size; ++i) {
    const T v = input[in_base + ulong(i) * ulong(inner)];
    topk_insert_reg(tv, ti, k, v, i, desc);
  }
  for (uint r = 0u; r < k; ++r) {
    values[out_base + ulong(r) * ulong(inner)] = tv[r];
    indices[out_base + ulong(r) * ulong(inner)] = static_cast<long>(ti[r]);
  }
}

// 1 SIMD-group (32 threads) per slice for wide slices (dim_size > 256, k <= 8).
template <typename T>
kernel void topk_small_k_tg_kernel(
    device const T* input [[buffer(0)]],
    device T* values [[buffer(1)]],
    device long* indices [[buffer(2)]],
    constant uint& dim_size [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    constant uint& largest [[buffer(6)]],
    constant T& sentinel [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
  threadgroup T sh_v[32 * 8];
  threadgroup uint sh_i[32 * 8];

  const bool desc = largest != 0u;
  const ulong outer_idx = ulong(tgid / inner);
  const ulong inner_idx = ulong(tgid % inner);
  const ulong in_base = outer_idx * ulong(dim_size) * ulong(inner) + inner_idx;
  const ulong out_base = outer_idx * ulong(k) * ulong(inner) + inner_idx;

  T tv[8];
  uint ti[8];
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    tv[r] = sentinel;
    ti[r] = 0xFFFFFFFFu;
  }
  for (uint i = lane; i < dim_size; i += 32u) {
    const T v = input[in_base + ulong(i) * ulong(inner)];
    topk_insert_reg(tv, ti, k, v, i, desc);
  }
  for (uint r = 0u; r < k; ++r) {
    sh_v[lane * 8u + r] = tv[r];
    sh_i[lane * 8u + r] = ti[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = 16u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      const uint other = (lane + stride) * 8u;
      for (uint r = 0u; r < k; ++r) {
        const uint oid = sh_i[other + r];
        if (oid != 0xFFFFFFFFu) {
          topk_insert_reg(tv, ti, k, sh_v[other + r], oid, desc);
        }
      }
      for (uint r = 0u; r < k; ++r) {
        sh_v[lane * 8u + r] = tv[r];
        sh_i[lane * 8u + r] = ti[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0u) {
    for (uint r = 0u; r < k; ++r) {
      values[out_base + ulong(r) * ulong(inner)] = tv[r];
      indices[out_base + ulong(r) * ulong(inner)] = static_cast<long>(ti[r]);
    }
  }
}

#define REGISTER_CUM_OPS(DTYPE, ACC_DTYPE, PREFIX)                        \
  template [[host_name("cumsum_" #PREFIX)]] kernel void                 \
  cumsum_kernel<DTYPE, ACC_DTYPE>(                                        \
      device const DTYPE*, device DTYPE*, constant int&, constant int&, \
      uint2);                                                            \
  template [[host_name("cumprod_" #PREFIX)]] kernel void                 \
  cumprod_kernel<DTYPE, ACC_DTYPE>(                                       \
      device const DTYPE*, device DTYPE*, constant int&, constant int&,  \
      uint2);

REGISTER_CUM_OPS(float, float, float)
REGISTER_CUM_OPS(half, float, half)
REGISTER_CUM_OPS(bfloat, float, bfloat)
REGISTER_CUM_OPS(int, int, int)
REGISTER_CUM_OPS(long, long, long)
REGISTER_CUM_OPS(short, int, short)
REGISTER_CUM_OPS(char, int, char)
REGISTER_CUM_OPS(uchar, uint, uchar)
REGISTER_CUM_OPS(bool, int, bool)

#define REGISTER_SCAN_ROWS(DTYPE, ACC_DTYPE, PREFIX)                          \
  template [[host_name("scan_rows_sum_" #PREFIX)]] kernel void                \
  scan_rows_inner<DTYPE, ACC_DTYPE, false>(                                   \
      device const DTYPE*, device DTYPE*, constant ScanSizes&,                \
      threadgroup ACC_DTYPE*, uint, uint, uint, uint, uint);                  \
  template [[host_name("scan_rows_prod_" #PREFIX)]] kernel void               \
  scan_rows_inner<DTYPE, ACC_DTYPE, true>(                                    \
      device const DTYPE*, device DTYPE*, constant ScanSizes&,                \
      threadgroup ACC_DTYPE*, uint, uint, uint, uint, uint);

REGISTER_SCAN_ROWS(float, float, float)
REGISTER_SCAN_ROWS(half, float, half)
REGISTER_SCAN_ROWS(bfloat, float, bfloat)
REGISTER_SCAN_ROWS(int, int, int)
REGISTER_SCAN_ROWS(long, long, long)
REGISTER_SCAN_ROWS(short, int, short)
REGISTER_SCAN_ROWS(char, int, char)
REGISTER_SCAN_ROWS(uchar, uint, uchar)
REGISTER_SCAN_ROWS(bool, int, bool)

#define REGISTER_SORT_TPTG(DTYPE, TPTG)                                     \
  template [[host_name("sort_merge_" #DTYPE "_tptg" #TPTG)]] kernel void    \
  sort_merge_kernel<DTYPE, TPTG, 4>(                                        \
      device const DTYPE*, device DTYPE*, device long*, constant int&,      \
      constant int&, constant int&, constant DTYPE&, threadgroup DTYPE*,    \
      threadgroup uint*, uint, uint);

#define REGISTER_BITONIC_AND_TOPK(DTYPE)                                     \
  template [[host_name("bitonic_init_" #DTYPE)]] kernel void                 \
  bitonic_init_kernel<DTYPE>(                                                \
      device const DTYPE*, device DTYPE*, device uint*, constant uint&,      \
      constant uint&, constant uint&, constant uint&, constant DTYPE&,       \
      uint);                                                                 \
  template [[host_name("bitonic_local_init_" #DTYPE)]] kernel void           \
  bitonic_local_init_kernel<DTYPE>(                                          \
      device DTYPE*, device uint*, constant uint&, constant uint&, uint,     \
      uint);                                                                 \
  template [[host_name("bitonic_global_step_" #DTYPE)]] kernel void          \
  bitonic_global_step_kernel<DTYPE>(                                         \
      device DTYPE*, device uint*, constant uint&, constant uint&,           \
      constant uint&, constant uint&, constant uint&, uint);                 \
  template [[host_name("bitonic_local_merge_" #DTYPE)]] kernel void          \
  bitonic_local_merge_kernel<DTYPE>(                                         \
      device DTYPE*, device uint*, constant uint&, constant uint&,           \
      constant uint&, uint, uint);                                           \
  template [[host_name("bitonic_extract_" #DTYPE)]] kernel void              \
  bitonic_extract_kernel<DTYPE>(                                             \
      device const DTYPE*, device const uint*, device DTYPE*, device long*,  \
      constant uint&, constant uint&, constant uint&, constant uint&, uint); \
  template [[host_name("topk_small_k_1t_" #DTYPE)]] kernel void              \
  topk_small_k_1t_kernel<DTYPE>(                                             \
      device const DTYPE*, device DTYPE*, device long*, constant uint&,      \
      constant uint&, constant uint&, constant uint&, constant uint&,        \
      constant DTYPE&, uint);                                                \
  template [[host_name("topk_small_k_tg_" #DTYPE)]] kernel void              \
  topk_small_k_tg_kernel<DTYPE>(                                             \
      device const DTYPE*, device DTYPE*, device long*, constant uint&,      \
      constant uint&, constant uint&, constant uint&, constant DTYPE&, uint, \
      uint);

#define REGISTER_SORT(DTYPE)       \
  REGISTER_SORT_TPTG(DTYPE, 32)    \
  REGISTER_SORT_TPTG(DTYPE, 64)    \
  REGISTER_SORT_TPTG(DTYPE, 128)   \
  REGISTER_SORT_TPTG(DTYPE, 256)   \
  REGISTER_BITONIC_AND_TOPK(DTYPE)

REGISTER_SORT(float)
REGISTER_SORT(half)
REGISTER_SORT(bfloat)
REGISTER_SORT(int)
REGISTER_SORT(long)
REGISTER_SORT(short)
REGISTER_SORT(char)
REGISTER_SORT(uchar)

// ~~~~~~~~~~~~~~~~~~~~~~~ cummax / cummin / logcumsumexp ~~~~~~~~~~~~~~~~~~~~~

inline float scan_log1p_f(float x) {
  const float xp1 = 1.0f + x;
  if (xp1 == 1.0f) {
    return x;
  }
  float rc = ::metal::precise::log(xp1);
  if (x > -0.5f && x < 0.5f) {
    rc *= x / (xp1 - 1.0f);
  }
  return rc;
}

template <typename T>
kernel void cummax_kernel(device const T* input [[buffer(0)]],
                          device T* values [[buffer(1)]],
                          device long* indices [[buffer(2)]],
                          constant int& dim_size [[buffer(3)]],
                          constant int& inner [[buffer(4)]],
                          uint2 pos [[thread_position_in_grid]]) {
  const ulong base =
      static_cast<ulong>(pos.y) * static_cast<ulong>(dim_size) *
          static_cast<ulong>(inner) +
      static_cast<ulong>(pos.x);
  T best = input[base];
  long best_i = 0L;
  values[base] = best;
  indices[base] = 0L;
  for (int j = 1; j < dim_size; ++j) {
    const ulong off = base + static_cast<ulong>(j) * static_cast<ulong>(inner);
    const T cur = input[off];
    if (scan_is_nan(cur) || (!scan_is_nan(best) && (cur >= best))) {
      best = cur;
      best_i = static_cast<long>(j);
    }
    values[off] = best;
    indices[off] = best_i;
  }
}

template <typename T>
kernel void cummin_kernel(device const T* input [[buffer(0)]],
                          device T* values [[buffer(1)]],
                          device long* indices [[buffer(2)]],
                          constant int& dim_size [[buffer(3)]],
                          constant int& inner [[buffer(4)]],
                          uint2 pos [[thread_position_in_grid]]) {
  const ulong base =
      static_cast<ulong>(pos.y) * static_cast<ulong>(dim_size) *
          static_cast<ulong>(inner) +
      static_cast<ulong>(pos.x);
  T best = input[base];
  long best_i = 0L;
  values[base] = best;
  indices[base] = 0L;
  for (int j = 1; j < dim_size; ++j) {
    const ulong off = base + static_cast<ulong>(j) * static_cast<ulong>(inner);
    const T cur = input[off];
    if (scan_is_nan(cur) || (!scan_is_nan(best) && (cur <= best))) {
      best = cur;
      best_i = static_cast<long>(j);
    }
    values[off] = best;
    indices[off] = best_i;
  }
}

template <typename T>
kernel void logcumsumexp_kernel(device const T* input [[buffer(0)]],
                                device T* output [[buffer(1)]],
                                constant int& dim_size [[buffer(2)]],
                                constant int& inner [[buffer(3)]],
                                uint2 pos [[thread_position_in_grid]]) {
  const ulong base =
      static_cast<ulong>(pos.y) * static_cast<ulong>(dim_size) *
          static_cast<ulong>(inner) +
      static_cast<ulong>(pos.x);
  float acc = static_cast<float>(input[base]);
  output[base] = static_cast<T>(acc);
  for (int j = 1; j < dim_size; ++j) {
    const ulong off = base + static_cast<ulong>(j) * static_cast<ulong>(inner);
    const float x = static_cast<float>(input[off]);
    if (::metal::isnan(acc) || ::metal::isnan(x)) {
      acc = NAN;
    } else {
      const float m = ::metal::max(acc, x);
      if (::metal::isinf(m)) {
        acc = m;
      } else {
        acc = m + scan_log1p_f(::metal::precise::exp(-::metal::abs(acc - x)));
      }
    }
    output[off] = static_cast<T>(acc);
  }
}

// Median / nanmedian pickers over ascending sorted tensors (NaNs sorted last).
template <typename T>
inline T scan_nan_value() {
  return static_cast<T>(0);
}
template <>
inline float scan_nan_value<float>() {
  return NAN;
}
template <>
inline half scan_nan_value<half>() {
  return static_cast<half>(NAN);
}
template <>
inline bfloat scan_nan_value<bfloat>() {
  return static_cast<bfloat>(NAN);
}

template <typename T>
kernel void pick_median_1d_kernel(device const T* sorted [[buffer(0)]],
                                  device T* out [[buffer(1)]],
                                  constant uint& n [[buffer(2)]],
                                  constant uint& ignore_nan [[buffer(3)]],
                                  uint tid [[thread_position_in_grid]]) {
  if (tid != 0u || n == 0u) {
    return;
  }
  if (ignore_nan == 0u) {
    if (scan_is_nan(sorted[n - 1u])) {
      out[0] = scan_nan_value<T>();
    } else {
      out[0] = sorted[(n - 1u) / 2u];
    }
    return;
  }
  // Binary search for first NaN in sorted ascending array.
  uint lo = 0u;
  uint hi = n;
  while (lo < hi) {
    const uint mid = lo + ((hi - lo) >> 1u);
    if (scan_is_nan(sorted[mid])) {
      hi = mid;
    } else {
      lo = mid + 1u;
    }
  }
  if (lo == 0u) {
    out[0] = scan_nan_value<T>();
  } else {
    out[0] = sorted[(lo - 1u) / 2u];
  }
}

struct NanMedianDimParams {
  uint num_slices;
  uint dim_size;
  uint inner;
};

template <typename T>
kernel void pick_nanmedian_dim_kernel(device const T* sorted_val [[buffer(0)]],
                                      device const long* sorted_idx [[buffer(1)]],
                                      device T* out_val [[buffer(2)]],
                                      device long* out_idx [[buffer(3)]],
                                      constant NanMedianDimParams& p [[buffer(4)]],
                                      uint si [[thread_position_in_grid]]) {
  if (si >= p.num_slices) {
    return;
  }
  const ulong o = static_cast<ulong>(si) / static_cast<ulong>(p.inner);
  const ulong in2 = static_cast<ulong>(si) % static_cast<ulong>(p.inner);
  const ulong base =
      o * static_cast<ulong>(p.dim_size) * static_cast<ulong>(p.inner) + in2;
  uint lo = 0u;
  uint hi = p.dim_size;
  while (lo < hi) {
    const uint mid = lo + ((hi - lo) >> 1u);
    const ulong off =
        base + static_cast<ulong>(mid) * static_cast<ulong>(p.inner);
    if (scan_is_nan(sorted_val[off])) {
      hi = mid;
    } else {
      lo = mid + 1u;
    }
  }
  if (lo == 0u) {
    out_val[si] = scan_nan_value<T>();
    out_idx[si] = 0L;
  } else {
    const uint pick = (lo - 1u) / 2u;
    const ulong off =
        base + static_cast<ulong>(pick) * static_cast<ulong>(p.inner);
    out_val[si] = sorted_val[off];
    out_idx[si] = sorted_idx[off];
  }
}

#define REGISTER_CUMMINMAX(DTYPE)                                              \
  template [[host_name("cummax_" #DTYPE)]] kernel void                         \
  cummax_kernel<DTYPE>(device const DTYPE*, device DTYPE*, device long*,       \
                       constant int&, constant int&, uint2);                   \
  template [[host_name("cummin_" #DTYPE)]] kernel void                         \
  cummin_kernel<DTYPE>(device const DTYPE*, device DTYPE*, device long*,       \
                       constant int&, constant int&, uint2);

REGISTER_CUMMINMAX(float)
REGISTER_CUMMINMAX(half)
REGISTER_CUMMINMAX(bfloat)
REGISTER_CUMMINMAX(long)
REGISTER_CUMMINMAX(int)
REGISTER_CUMMINMAX(short)
REGISTER_CUMMINMAX(char)
REGISTER_CUMMINMAX(uchar)
REGISTER_CUMMINMAX(bool)

#define REGISTER_LOGCUMSUMEXP_AND_NANMED(DTYPE)                                \
  template [[host_name("logcumsumexp_" #DTYPE)]] kernel void                   \
  logcumsumexp_kernel<DTYPE>(device const DTYPE*, device DTYPE*,               \
                             constant int&, constant int&, uint2);             \
  template [[host_name("pick_nanmedian_dim_" #DTYPE)]] kernel void             \
  pick_nanmedian_dim_kernel<DTYPE>(                                            \
      device const DTYPE*, device const long*, device DTYPE*, device long*,    \
      constant NanMedianDimParams&, uint);

REGISTER_LOGCUMSUMEXP_AND_NANMED(float)
REGISTER_LOGCUMSUMEXP_AND_NANMED(half)
REGISTER_LOGCUMSUMEXP_AND_NANMED(bfloat)

#define REGISTER_PICK_MEDIAN_1D(DTYPE)                                         \
  template [[host_name("pick_median_1d_" #DTYPE)]] kernel void                 \
  pick_median_1d_kernel<DTYPE>(device const DTYPE*, device DTYPE*,             \
                               constant uint&, constant uint&, uint);

REGISTER_PICK_MEDIAN_1D(float)
REGISTER_PICK_MEDIAN_1D(half)
REGISTER_PICK_MEDIAN_1D(bfloat)
REGISTER_PICK_MEDIAN_1D(long)
REGISTER_PICK_MEDIAN_1D(int)
REGISTER_PICK_MEDIAN_1D(short)
REGISTER_PICK_MEDIAN_1D(char)
REGISTER_PICK_MEDIAN_1D(uchar)