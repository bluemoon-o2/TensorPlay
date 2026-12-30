#include <metal_stdlib>
#include <metal_simdgroup>
#include "common.h"
#include "atomic.h"

using namespace metal;
using namespace p10::metal;

// Dense index_select/gather/scatter/scatter_add kernels.
//
// All kernels operate on contiguous storage laid out as [outer, dim, inner],
// where `dim` is the indexed dimension. The grid carries the three coordinates
// directly -- x walks `inner`, y the indexed dimension, z the leading dims --
// so no thread has to decompose a flat index.
//
// Each access kernel reports an out-of-range index entry into the stream's
// error buffer as it reads the entry; the wait that drains the work raises it.
// Until it does, the kernels clamp their index so the entry cannot address
// outside the storage. A standalone bounds-check kernel covers the paths where
// no access runs because the result has no elements.

// Wraps a negative entry and clamps anything still outside the dimension, so a
// reported entry cannot make the access kernels read or write out of bounds.
static inline ulong wrapped_index(long raw, long dim) {
  long idx = raw < 0 ? raw + dim : raw;
  const long top = dim > 0 ? dim - 1 : 0;
  idx = idx < 0 ? 0 : (idx >= dim ? top : idx);
  return static_cast<ulong>(idx);
}

// Reports an index that cannot address the indexed dimension into the stream's
// error buffer. `out[0]` becomes nonzero, `out[1]` holds the offending value
// and `out[2]` the dimension size; the report is raised by the next wait that
// drains the work. Any offending entry is representative, so the stores need
// no ordering between threads. Reporting from inside the access kernel keeps
// the index read to the one the access itself performs.
static inline void report_bad_index(long raw, long dim, device long* out) {
  if (raw < -dim || raw >= dim) {
    out[1] = raw;
    out[2] = dim;
    out[0] = 1;
  }
}

// index_select: output[o, j, i] = input[o, index[j], i]
template <typename T, typename IT>
kernel void index_select_dense(
    device T* output [[buffer(0)]],
    const device T* input [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& in_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, in_dim, err);
  const ulong j = wrapped_index(raw, in_dim);
  const ulong o = tid.z;
  const ulong out_off = (o * n_idx + tid.y) * inner + x;
  const ulong in_off = (o * in_dim + j) * inner + x;
  output[out_off] = input[in_off];
}

// Byte-wise form of index_select: one thread moves a unit of 16, 8 or 4 bytes
// through the storage, so a row takes a fraction of the threads the element
// form needs. The host picks the widest unit that divides the row span and
// both base addresses.
template <typename IT, typename Unit>
kernel void index_select_dense_vec(
    device uchar* output [[buffer(0)]],
    const device uchar* input [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner_units [[buffer(3)]],
    constant long& in_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, in_dim, err);
  const ulong j = wrapped_index(raw, in_dim);
  const ulong o = tid.z;
  const ulong out_off = (o * n_idx + tid.y) * inner_units + x;
  const ulong in_off = (o * in_dim + j) * inner_units + x;
  reinterpret_cast<device Unit*>(output)[out_off] =
      reinterpret_cast<const device Unit*>(input)[in_off];
}

// index_copy: output[o, index[j], i] = src[o, j, i]
template <typename T, typename IT>
kernel void index_copy_dense(
    device T* output [[buffer(0)]],
    const device T* src [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, out_dim, err);
  const ulong j = wrapped_index(raw, out_dim);
  const ulong o = tid.z;
  const ulong src_off = (o * n_idx + tid.y) * inner + x;
  const ulong out_off = (o * out_dim + j) * inner + x;
  output[out_off] = src[src_off];
}

// Byte-wise vectorized index_copy (16/8/4-byte units per thread).
template <typename IT, typename Unit>
kernel void index_copy_dense_vec(
    device uchar* output [[buffer(0)]],
    const device uchar* src [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner_units [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, out_dim, err);
  const ulong j = wrapped_index(raw, out_dim);
  const ulong o = tid.z;
  const ulong src_off = (o * n_idx + tid.y) * inner_units + x;
  const ulong out_off = (o * out_dim + j) * inner_units + x;
  reinterpret_cast<device Unit*>(output)[out_off] =
      reinterpret_cast<const device Unit*>(src)[src_off];
}

// gather: output[o, c, i] = input[o, index[o, c, i], i]
template <typename T, typename IT>
kernel void gather_dense(
    device T* output [[buffer(0)]],
    const device T* input [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& in_dim [[buffer(4)]],
    constant long& idx_dim [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const ulong pos = (ulong(tid.z) * idx_dim + tid.y) * inner + x;
  const long raw = static_cast<long>(index[pos]);
  report_bad_index(raw, in_dim, err);
  const ulong idx = wrapped_index(raw, in_dim);
  const ulong in_off = (ulong(tid.z) * in_dim + idx) * inner + x;
  output[pos] = input[in_off];
}

// scatter (assign): output[o, index[o, c, i], i] = src[o, c, i]
template <typename T, typename IT>
kernel void scatter_set_dense(
    device T* output [[buffer(0)]],
    const device T* src [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& idx_dim [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const ulong pos = (ulong(tid.z) * idx_dim + tid.y) * inner + x;
  const long raw = static_cast<long>(index[pos]);
  report_bad_index(raw, out_dim, err);
  const ulong idx = wrapped_index(raw, out_dim);
  const ulong out_off = (ulong(tid.z) * out_dim + idx) * inner + x;
  output[out_off] = src[pos];
}

// scatter (assign) from a scalar: output[o, index[o, c, i], i] = value
template <typename T, typename IT>
kernel void scatter_set_dense_value(
    device T* output [[buffer(0)]],
    constant T& value [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& idx_dim [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const ulong pos = (ulong(tid.z) * idx_dim + tid.y) * inner + x;
  const long raw = static_cast<long>(index[pos]);
  report_bad_index(raw, out_dim, err);
  const ulong idx = wrapped_index(raw, out_dim);
  const ulong out_off = (ulong(tid.z) * out_dim + idx) * inner + x;
  output[out_off] = value;
}

// 1D-index scalar fill: output[o, index[j], i] = value (zero index expansion).
template <typename T, typename IT>
kernel void index_set_dense_value(
    device T* output [[buffer(0)]],
    constant T& value [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, out_dim, err);
  const ulong j = wrapped_index(raw, out_dim);
  const ulong out_off = (ulong(tid.z) * out_dim + j) * inner + x;
  output[out_off] = value;
}

// scatter_add: output[o, index[o, c, i], i] += src[o, c, i]
template <typename T, typename IT>
kernel void scatter_add_dense(
    device T* output [[buffer(0)]],
    const device T* src [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& idx_dim [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const ulong pos = (ulong(tid.z) * idx_dim + tid.y) * inner + x;
  const long raw = static_cast<long>(index[pos]);
  report_bad_index(raw, out_dim, err);
  const ulong idx = wrapped_index(raw, out_dim);
  const ulong out_off = (ulong(tid.z) * out_dim + idx) * inner + x;
  AtomicType<T>::atomic_add(
      reinterpret_cast<device AtomicType_t<T>*>(output), out_off, src[pos]);
}

// index_add: output[o, index[j], i] += src[o, j, i]
template <typename T, typename IT>
kernel void index_add_dense(
    device T* output [[buffer(0)]],
    const device T* src [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, out_dim, err);
  const ulong j = wrapped_index(raw, out_dim);
  const ulong o = tid.z;
  const ulong src_off = (o * n_idx + tid.y) * inner + x;
  const ulong out_off = (o * out_dim + j) * inner + x;
  AtomicType<T>::atomic_add(
      reinterpret_cast<device AtomicType_t<T>*>(output), out_off, src[src_off]);
}

// Paired 16-bit index_add: updates two adjacent half/bfloat elements sharing
// a 32-bit aligned word in a single CAS loop, eliminating adjacent-column
// atomic contention when inner is even and base pointers are 4-byte aligned.
template <typename T, typename IT>
kernel void index_add_dense_pair16(
    device uint* output_words [[buffer(0)]],
    const device uint* src_words [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner_pairs [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, out_dim, err);
  const ulong j = wrapped_index(raw, out_dim);
  const ulong o = tid.z;
  const ulong src_off = (o * n_idx + tid.y) * inner_pairs + x;
  const ulong out_off = (o * out_dim + j) * inner_pairs + x;

  union WordPair {
    uint u;
    T v[2];
  };
  WordPair add_pair;
  add_pair.u = src_words[src_off];
  const float a0 = float(add_pair.v[0]);
  const float a1 = float(add_pair.v[1]);

  auto ptr = reinterpret_cast<device ::metal::atomic<uint>*>(output_words) + out_off;
  uint old_u = ::metal::atomic_load_explicit(ptr, ::metal::memory_order_relaxed);
  while (true) {
    WordPair cur;
    cur.u = old_u;
    cur.v[0] = T(float(cur.v[0]) + a0);
    cur.v[1] = T(float(cur.v[1]) + a1);
    if (::metal::atomic_compare_exchange_weak_explicit(
            ptr, &old_u, cur.u, ::metal::memory_order_relaxed,
            ::metal::memory_order_relaxed)) {
      return;
    }
  }
}

// scatter_reduce atomic helpers (amax = 0, amin = 1, prod = 2).
// Written with compile-time op tags so no function pointers are required.
template <typename T, int Op>
inline T sr_combine(T a, T b) {
  if IF_CONSTEXPR (Op == 0) {
    if IF_CONSTEXPR (metal::is_floating_point_v<T>) {
      if (a != a) return a;
      if (b != b) return b;
    }
    return a > b ? a : b;
  } else if IF_CONSTEXPR (Op == 1) {
    if IF_CONSTEXPR (metal::is_floating_point_v<T>) {
      if (a != a) return a;
      if (b != b) return b;
    }
    return a < b ? a : b;
  } else {
    return static_cast<T>(a * b);
  }
}

template <int Op>
inline bool sr_combine_bool(bool a, bool b) {
  if IF_CONSTEXPR (Op == 0) {
    return a || b;
  } else {
    return a && b;
  }
}

template <int Op, typename T>
inline void sr_atomic_dispatch(device T* output, ulong offset, T value) {
  auto data = reinterpret_cast<device ::metal::atomic<uint>*>(output);
  const ulong addr = reinterpret_cast<ulong>(data);
  const ulong misalign = (addr % alignof(::metal::atomic<uint>)) / sizeof(T);
  data = reinterpret_cast<device ::metal::atomic<uint>*>(
      reinterpret_cast<device char*>(data) - misalign * sizeof(T));
  const ulong adj = offset + misalign;
  constexpr ulong elems_per_word = sizeof(uint) / sizeof(T);
  auto ptr = data + (adj / elems_per_word);
  const ulong lane = adj & (elems_per_word - 1);
  uint old = ::metal::atomic_load_explicit(ptr, ::metal::memory_order_relaxed);
  union {
    uint i;
    T t[elems_per_word];
  } val;
  while (true) {
    val.i = old;
    const T cur = val.t[lane];
    const T nxt = sr_combine<T, Op>(cur, value);
    val.t[lane] = nxt;
    if (val.i == old) {
      return;
    }
    if (::metal::atomic_compare_exchange_weak_explicit(
            ptr, &old, val.i, ::metal::memory_order_relaxed,
            ::metal::memory_order_relaxed)) {
      return;
    }
  }
}

template <int Op>
inline void sr_atomic_dispatch(device float* output, ulong offset, float value) {
  auto ptr = reinterpret_cast<device ::metal::atomic<uint>*>(output) + offset;
  uint old_bits = ::metal::atomic_load_explicit(ptr, ::metal::memory_order_relaxed);
  while (true) {
    const float cur = as_type<float>(old_bits);
    const float nxt = sr_combine<float, Op>(cur, value);
    const uint new_bits = as_type<uint>(nxt);
    if (new_bits == old_bits) {
      return;
    }
    if (::metal::atomic_compare_exchange_weak_explicit(
            ptr, &old_bits, new_bits, ::metal::memory_order_relaxed,
            ::metal::memory_order_relaxed)) {
      return;
    }
  }
}

template <int Op>
inline void sr_atomic_dispatch(device int* output, ulong offset, int value) {
  auto ptr = reinterpret_cast<device ::metal::atomic<int>*>(output) + offset;
  int old = ::metal::atomic_load_explicit(ptr, ::metal::memory_order_relaxed);
  while (true) {
    const int nxt = sr_combine<int, Op>(old, value);
    if (nxt == old) {
      return;
    }
    if (::metal::atomic_compare_exchange_weak_explicit(
            ptr, &old, nxt, ::metal::memory_order_relaxed,
            ::metal::memory_order_relaxed)) {
      return;
    }
  }
}

template <int Op>
inline void sr_atomic_dispatch(device bool* output, ulong offset, bool value) {
  auto data = reinterpret_cast<device ::metal::atomic<uint>*>(output);
  const ulong addr = reinterpret_cast<ulong>(data);
  const ulong misalign = addr % alignof(::metal::atomic<uint>);
  data = reinterpret_cast<device ::metal::atomic<uint>*>(
      reinterpret_cast<device char*>(data) - misalign);
  const ulong adj = offset + misalign;
  auto ptr = data + (adj >> 2);
  const ulong lane = adj & 3ul;
  uint old = ::metal::atomic_load_explicit(ptr, ::metal::memory_order_relaxed);
  union {
    uint i;
    bool t[4];
  } val;
  while (true) {
    val.i = old;
    const bool nxt = sr_combine_bool<Op>(val.t[lane], value);
    val.t[lane] = nxt;
    if (val.i == old) {
      return;
    }
    if (::metal::atomic_compare_exchange_weak_explicit(
            ptr, &old, val.i, ::metal::memory_order_relaxed,
            ::metal::memory_order_relaxed)) {
      return;
    }
  }
}

template <typename T, typename IT, int Op>
kernel void scatter_reduce_dense(
    device T* output [[buffer(0)]],
    const device T* src [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& idx_dim [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const ulong pos = (ulong(tid.z) * idx_dim + tid.y) * inner + x;
  const long raw = static_cast<long>(index[pos]);
  report_bad_index(raw, out_dim, err);
  const ulong idx = wrapped_index(raw, out_dim);
  const ulong out_off = (ulong(tid.z) * out_dim + idx) * inner + x;
  sr_atomic_dispatch<Op>(output, out_off, src[pos]);
}

// 1D-index atomic reduction: output[o, index[j], i] op= src[o, j, i]
// Eliminates expanded index buffers when index broadcasts across inner dims.
template <typename T, typename IT, int Op>
kernel void index_reduce_dense(
    device T* output [[buffer(0)]],
    const device T* src [[buffer(1)]],
    const device IT* index [[buffer(2)]],
    constant long& inner [[buffer(3)]],
    constant long& out_dim [[buffer(4)]],
    constant long& n_idx [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const ulong x = tid.x;
  const long raw = static_cast<long>(index[tid.y]);
  report_bad_index(raw, out_dim, err);
  const ulong j = wrapped_index(raw, out_dim);
  const ulong o = tid.z;
  const ulong src_off = (o * n_idx + tid.y) * inner + x;
  const ulong out_off = (o * out_dim + j) * inner + x;
  sr_atomic_dispatch<Op>(output, out_off, src[src_off]);
}

// masked_select gather: writes elements where mask[tid] is true into
// output[prefix[tid] - 1].
template <typename T>
kernel void masked_select_gather(
    device T* output [[buffer(0)]],
    const device T* input [[buffer(1)]],
    const device bool* mask [[buffer(2)]],
    const device uint* prefix [[buffer(3)]],
    constant uint& numel [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid < numel && mask[tid]) {
    output[prefix[tid] - 1u] = input[tid];
  }
}

// masked_scatter write: for each element, if mask[tid] is true copies
// src[prefix[tid] - 1], else copies self_in[tid].
template <typename T>
kernel void masked_scatter_write(
    device T* output [[buffer(0)]],
    const device T* self_in [[buffer(1)]],
    const device bool* mask [[buffer(2)]],
    const device uint* prefix [[buffer(3)]],
    const device T* src [[buffer(4)]],
    constant uint& numel [[buffer(5)]],
    constant uint& src_numel [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= numel) {
    return;
  }
  if (mask[tid]) {
    const uint p = prefix[tid] - 1u;
    output[tid] = (p < src_numel) ? src[p] : self_in[tid];
  } else {
    output[tid] = self_in[tid];
  }
}

// General N-D flip along any subset of axes encoded in `flip_mask`.
template <typename T>
kernel void flip_nd(
    device T* output [[buffer(0)]],
    const device T* input [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    constant uint& ndim [[buffer(3)]],
    constant uint* sizes [[buffer(4)]],
    constant uint& flip_mask [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= numel) {
    return;
  }
  uint rem = tid;
  ulong src_idx = 0;
  ulong stride = 1;
  for (int d = int(ndim) - 1; d >= 0; --d) {
    const uint s = sizes[d];
    const uint coord = rem % s;
    rem /= s;
    const uint mapped = ((flip_mask >> uint(d)) & 1u) != 0u ? (s - 1u - coord) : coord;
    src_idx += ulong(mapped) * stride;
    stride *= ulong(s);
  }
  output[tid] = input[src_idx];
}

// masked_fill: out[i] = mask[i] ? value : input[i]. The mask has the input's
// shape, so one thread handles one element.
template <typename T>
kernel void masked_fill_scalar(
    device T* out [[buffer(0)]],
    const device bool* mask [[buffer(1)]],
    const device T* input [[buffer(2)]],
    constant T& value [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  out[tid] = mask[tid] ? value : input[tid];
}

// Reports an index that cannot address the indexed dimension. `out[0]` becomes
// nonzero, `out[1]` holds the offending value and `out[2]` the dimension size;
// the report is raised by the next wait that drains the work. Any offending
// entry is representative, so the stores need no ordering between threads.
template <typename IT>
kernel void index_bounds_check(
    const device IT* index [[buffer(0)]],
    constant long& dim_size [[buffer(1)]],
    device long* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  report_bad_index(static_cast<long>(index[tid]), dim_size, out);
}

#define REGISTER_INDEX_SELECT_DTYPE(DTYPE)                                   \
  template [[host_name("index_select_dense_" #DTYPE "_long")]] kernel void   \
  index_select_dense<DTYPE, long>(                                           \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * input [[buffer(1)]],                              \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & in_dim [[buffer(4)]],                                  \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

#define REGISTER_GATHER_DTYPE(DTYPE)                                         \
  template [[host_name("gather_dense_" #DTYPE "_long")]] kernel void         \
  gather_dense<DTYPE, long>(                                                 \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * input [[buffer(1)]],                              \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & in_dim [[buffer(4)]],                                  \
      constant long & idx_dim [[buffer(5)]],                                 \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

#define REGISTER_SCATTER_SET_DTYPE(DTYPE)                                    \
  template [[host_name("scatter_set_dense_" #DTYPE "_long")]] kernel void    \
  scatter_set_dense<DTYPE, long>(                                            \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & idx_dim [[buffer(5)]],                                 \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);                                \
  template [[host_name("scatter_set_dense_value_" #DTYPE "_long")]]          \
  kernel void scatter_set_dense_value<DTYPE, long>(                          \
      device DTYPE * output [[buffer(0)]],                                   \
      constant DTYPE & value [[buffer(1)]],                                  \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & idx_dim [[buffer(5)]],                                 \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);                                \
  template [[host_name("index_set_dense_value_" #DTYPE "_long")]]            \
  kernel void index_set_dense_value<DTYPE, long>(                            \
      device DTYPE * output [[buffer(0)]],                                   \
      constant DTYPE & value [[buffer(1)]],                                  \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

#define REGISTER_SCATTER_ADD_DTYPE(DTYPE)                                    \
  template [[host_name("scatter_add_dense_" #DTYPE "_long")]] kernel void    \
  scatter_add_dense<DTYPE, long>(                                            \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & idx_dim [[buffer(5)]],                                 \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

#define REGISTER_MASKED_FILL_DTYPE(DTYPE)                                    \
  template [[host_name("masked_fill_scalar_" #DTYPE)]] kernel void           \
  masked_fill_scalar<DTYPE>(                                                 \
      device DTYPE * out [[buffer(0)]],                                      \
      const device bool * mask [[buffer(1)]],                                \
      const device DTYPE * input [[buffer(2)]],                              \
      constant DTYPE & value [[buffer(3)]],                                  \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_INDEX_COPY_DTYPE(DTYPE)                                     \
  template [[host_name("index_copy_dense_" #DTYPE "_long")]] kernel void     \
  index_copy_dense<DTYPE, long>(                                             \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

#define REGISTER_INDEX_ADD_DTYPE(DTYPE)                                      \
  template [[host_name("index_add_dense_" #DTYPE "_long")]] kernel void      \
  index_add_dense<DTYPE, long>(                                              \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

#define REGISTER_SCATTER_REDUCE_DTYPE(DTYPE)                                 \
  template [[host_name("scatter_reduce_amax_dense_" #DTYPE "_long")]]        \
  kernel void scatter_reduce_dense<DTYPE, long, 0>(                          \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & idx_dim [[buffer(5)]],                                 \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);                                \
  template [[host_name("scatter_reduce_amin_dense_" #DTYPE "_long")]]        \
  kernel void scatter_reduce_dense<DTYPE, long, 1>(                          \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & idx_dim [[buffer(5)]],                                 \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);                                \
  template [[host_name("scatter_reduce_prod_dense_" #DTYPE "_long")]]        \
  kernel void scatter_reduce_dense<DTYPE, long, 2>(                          \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & idx_dim [[buffer(5)]],                                 \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);                                \
  template [[host_name("index_reduce_amax_dense_" #DTYPE "_long")]]          \
  kernel void index_reduce_dense<DTYPE, long, 0>(                            \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);                                \
  template [[host_name("index_reduce_amin_dense_" #DTYPE "_long")]]          \
  kernel void index_reduce_dense<DTYPE, long, 1>(                            \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);                                \
  template [[host_name("index_reduce_prod_dense_" #DTYPE "_long")]]          \
  kernel void index_reduce_dense<DTYPE, long, 2>(                            \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner [[buffer(3)]],                                   \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

#define REGISTER_MASKED_AND_FLIP_DTYPE(DTYPE)                                \
  template [[host_name("masked_select_gather_" #DTYPE)]] kernel void         \
  masked_select_gather<DTYPE>(                                               \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * input [[buffer(1)]],                              \
      const device bool * mask [[buffer(2)]],                                \
      const device uint * prefix [[buffer(3)]],                              \
      constant uint & numel [[buffer(4)]],                                   \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("masked_scatter_write_" #DTYPE)]] kernel void         \
  masked_scatter_write<DTYPE>(                                               \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * self_in [[buffer(1)]],                            \
      const device bool * mask [[buffer(2)]],                                \
      const device uint * prefix [[buffer(3)]],                              \
      const device DTYPE * src [[buffer(4)]],                                \
      constant uint & numel [[buffer(5)]],                                   \
      constant uint & src_numel [[buffer(6)]],                               \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("flip_nd_" #DTYPE)]] kernel void                      \
  flip_nd<DTYPE>(                                                            \
      device DTYPE * output [[buffer(0)]],                                   \
      const device DTYPE * input [[buffer(1)]],                              \
      constant uint & numel [[buffer(2)]],                                   \
      constant uint & ndim [[buffer(3)]],                                    \
      constant uint * sizes [[buffer(4)]],                                   \
      constant uint & flip_mask [[buffer(5)]],                               \
      uint tid [[thread_position_in_grid]]);

#define REGISTER_INDEXING_DTYPE(DTYPE)    \
  REGISTER_INDEX_SELECT_DTYPE(DTYPE)      \
  REGISTER_INDEX_COPY_DTYPE(DTYPE)        \
  REGISTER_INDEX_ADD_DTYPE(DTYPE)         \
  REGISTER_GATHER_DTYPE(DTYPE)            \
  REGISTER_SCATTER_SET_DTYPE(DTYPE)       \
  REGISTER_SCATTER_ADD_DTYPE(DTYPE)       \
  REGISTER_MASKED_FILL_DTYPE(DTYPE)       \
  REGISTER_MASKED_AND_FLIP_DTYPE(DTYPE);

REGISTER_SCATTER_REDUCE_DTYPE(float)
REGISTER_SCATTER_REDUCE_DTYPE(half)
REGISTER_SCATTER_REDUCE_DTYPE(bfloat)
REGISTER_SCATTER_REDUCE_DTYPE(int)
REGISTER_SCATTER_REDUCE_DTYPE(short)
REGISTER_SCATTER_REDUCE_DTYPE(char)
REGISTER_SCATTER_REDUCE_DTYPE(uchar)
REGISTER_SCATTER_REDUCE_DTYPE(bool)

#define REGISTER_INDEX_BOUNDS_CHECK(IT)                          \
  template [[host_name("index_bounds_check_" #IT)]] kernel void  \
  index_bounds_check<IT>(                                        \
      const device IT * index [[buffer(0)]],                     \
      constant long & dim_size [[buffer(1)]],                    \
      device long * out [[buffer(2)]],                           \
      uint tid [[thread_position_in_grid]]);

REGISTER_INDEX_BOUNDS_CHECK(long)

#define REGISTER_INDEX_SELECT_VEC(NAME, UNIT)                                \
  template [[host_name("index_select_vec" #NAME "_long")]] kernel void       \
  index_select_dense_vec<long, UNIT>(                                        \
      device uchar * output [[buffer(0)]],                                   \
      const device uchar * input [[buffer(1)]],                              \
      const device long * index [[buffer(2)]],                               \
      constant long & inner_units [[buffer(3)]],                             \
      constant long & in_dim [[buffer(4)]],                                  \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

REGISTER_INDEX_SELECT_VEC(16, uint4)
REGISTER_INDEX_SELECT_VEC(8, uint2)
REGISTER_INDEX_SELECT_VEC(4, uint)

#define REGISTER_INDEX_COPY_VEC(NAME, UNIT)                                  \
  template [[host_name("index_copy_vec" #NAME "_long")]] kernel void         \
  index_copy_dense_vec<long, UNIT>(                                          \
      device uchar * output [[buffer(0)]],                                   \
      const device uchar * src [[buffer(1)]],                                \
      const device long * index [[buffer(2)]],                               \
      constant long & inner_units [[buffer(3)]],                             \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

REGISTER_INDEX_COPY_VEC(16, uint4)
REGISTER_INDEX_COPY_VEC(8, uint2)
REGISTER_INDEX_COPY_VEC(4, uint)

REGISTER_INDEXING_DTYPE(float)
REGISTER_INDEXING_DTYPE(half)
REGISTER_INDEXING_DTYPE(bfloat)
REGISTER_INDEXING_DTYPE(long)
REGISTER_INDEXING_DTYPE(int)
REGISTER_INDEXING_DTYPE(short)
REGISTER_INDEXING_DTYPE(char)
REGISTER_INDEXING_DTYPE(uchar)
REGISTER_INDEXING_DTYPE(bool)

// ---------------------------------------------------------------------------
// repeat_interleave.Tensor: expands each repeat count `i` into its run
// `[cumsum[i] - repeats[i], cumsum[i])` using one 32-lane simdgroup per entry.
// ---------------------------------------------------------------------------
template <typename T>
kernel void repeat_interleave_fill(
    const device T* repeat_ptr [[buffer(0)]],
    const device long* cumsum_ptr [[buffer(1)]],
    device T* result [[buffer(2)]],
    constant ulong& size [[buffer(3)]],
    constant ulong& result_size [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]) {
  const ulong warp_id = static_cast<ulong>(gid >> 5u);
  const ulong lane = static_cast<ulong>(gid & 31u);
  const ulong warp_count = static_cast<ulong>(max(1u, grid_size >> 5u));
  for (ulong i = warp_id; i < size; i += warp_count) {
    const long end = cumsum_ptr[i];
    const long rep = static_cast<long>(repeat_ptr[i]);
    const long start = end - rep;
    const long clamped_start = max(start, 0L);
    const long clamped_end = min(end, static_cast<long>(result_size));
    for (long j = clamped_start + static_cast<long>(lane); j < clamped_end;
         j += 32L) {
      result[j] = static_cast<T>(i);
    }
  }
}

#define REGISTER_REPEAT_INTERLEAVE_FILL(DTYPE)                               \
  template [[host_name("repeat_interleave_fill_" #DTYPE)]] kernel void       \
  repeat_interleave_fill<DTYPE>(                                             \
      const device DTYPE * repeat_ptr [[buffer(0)]],                         \
      const device long * cumsum_ptr [[buffer(1)]],                          \
      device DTYPE * result [[buffer(2)]],                                   \
      constant ulong & size [[buffer(3)]],                                   \
      constant ulong & result_size [[buffer(4)]],                            \
      uint gid [[thread_position_in_grid]],                                  \
      uint grid_size [[threads_per_grid]]);

REGISTER_REPEAT_INTERLEAVE_FILL(int)
REGISTER_REPEAT_INTERLEAVE_FILL(long)

// ---------------------------------------------------------------------------
// one_hot: single-pass 2D write `out[row, col] = (input[row] == col ? 1 : 0)`.
// ---------------------------------------------------------------------------
kernel void one_hot_i64(
    const device long* input [[buffer(0)]],
    device long* output [[buffer(1)]],
    constant ulong& num_elems [[buffer(2)]],
    constant ulong& num_classes [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
  const ulong row = static_cast<ulong>(tid.y);
  const ulong col = static_cast<ulong>(tid.x);
  if (row >= num_elems || col >= num_classes) {
    return;
  }
  output[row * num_classes + col] =
      (input[row] == static_cast<long>(col)) ? 1L : 0L;
}

// ---------------------------------------------------------------------------
// kthvalue extraction from stably ascending-sorted (values, indices).
// Because MPS ascending sort orders NaNs last and breaks ties by original
// index, binary searching the start of the k-th value's equal run returns the
// smallest original index holding that value (or the smallest index of any NaN
// when k lands in the trailing NaN run).
// ---------------------------------------------------------------------------
template <typename T>
inline bool kth_same_value(T a, T b) {
  if IF_CONSTEXPR (metal::is_floating_point_v<T>) {
    return (a == b) || ((a != a) && (b != b));
  }
  return a == b;
}

template <typename T>
kernel void kthvalue_from_sorted(
    const device T* sorted [[buffer(0)]],
    const device long* sorted_indices [[buffer(1)]],
    device T* values_out [[buffer(2)]],
    device long* indices_out [[buffer(3)]],
    constant ulong& n_slices [[buffer(4)]],
    constant ulong& d_size [[buffer(5)]],
    constant ulong& inner [[buffer(6)]],
    constant ulong& k [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong si = static_cast<ulong>(tid);
  if (si >= n_slices) {
    return;
  }
  const ulong outer_idx = si / inner;
  const ulong inner_idx = si - outer_idx * inner;
  const ulong base = outer_idx * d_size * inner + inner_idx;
  const ulong target = k - 1ul;
  const T val = sorted[base + target * inner];
  ulong lo = 0ul;
  ulong hi = target;
  while (lo < hi) {
    const ulong mid = lo + ((hi - lo) >> 1ul);
    if (kth_same_value(sorted[base + mid * inner], val)) {
      hi = mid;
    } else {
      lo = mid + 1ul;
    }
  }
  values_out[si] = val;
  indices_out[si] = sorted_indices[base + lo * inner];
}

#define REGISTER_KTHVALUE_FROM_SORTED(DTYPE)                                 \
  template [[host_name("kthvalue_from_sorted_" #DTYPE)]] kernel void         \
  kthvalue_from_sorted<DTYPE>(                                               \
      const device DTYPE * sorted [[buffer(0)]],                             \
      const device long * sorted_indices [[buffer(1)]],                      \
      device DTYPE * values_out [[buffer(2)]],                               \
      device long * indices_out [[buffer(3)]],                               \
      constant ulong & n_slices [[buffer(4)]],                               \
      constant ulong & d_size [[buffer(5)]],                                 \
      constant ulong & inner [[buffer(6)]],                                  \
      constant ulong & k [[buffer(7)]],                                      \
      uint tid [[thread_position_in_grid]]);

REGISTER_KTHVALUE_FROM_SORTED(float)
REGISTER_KTHVALUE_FROM_SORTED(half)
REGISTER_KTHVALUE_FROM_SORTED(bfloat)
REGISTER_KTHVALUE_FROM_SORTED(long)
REGISTER_KTHVALUE_FROM_SORTED(int)
REGISTER_KTHVALUE_FROM_SORTED(short)
REGISTER_KTHVALUE_FROM_SORTED(char)
REGISTER_KTHVALUE_FROM_SORTED(uchar)

// ---------------------------------------------------------------------------
// Jagged <-> Padded Dense conversion kernels.
// ---------------------------------------------------------------------------
template <typename T>
kernel void jagged_to_padded_dense(
    const device T* values [[buffer(0)]],
    const device long* offsets [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant T& pad_val [[buffer(3)]],
    constant ulong& total [[buffer(4)]],
    constant ulong& max_len [[buffer(5)]],
    constant ulong& inner [[buffer(6)]],
    constant ulong& total_values_rows [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= total) {
    return;
  }
  const ulong row_elems = max_len * inner;
  const ulong b = idx / row_elems;
  const ulong rem = idx - b * row_elems;
  const ulong l = rem / inner;
  const ulong d = rem - l * inner;
  const long start = offsets[b];
  const long end = offsets[b + 1ul];
  const long seq_len = end - start;
  if (static_cast<long>(l) < seq_len && start >= 0L &&
      static_cast<ulong>(start + static_cast<long>(l)) < total_values_rows) {
    out[idx] = values[static_cast<ulong>(start + static_cast<long>(l)) * inner + d];
  } else {
    out[idx] = pad_val;
  }
}

template <typename T>
kernel void padded_dense_to_jagged(
    const device T* padded [[buffer(0)]],
    const device long* offsets [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant T& zero_val [[buffer(3)]],
    constant ulong& total [[buffer(4)]],
    constant ulong& batch [[buffer(5)]],
    constant ulong& max_len [[buffer(6)]],
    constant ulong& inner [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = static_cast<ulong>(tid);
  if (idx >= total) {
    return;
  }
  const long row = static_cast<long>(idx / inner);
  const ulong d = idx - static_cast<ulong>(row) * inner;
  ulong lo = 1ul;
  ulong hi = batch;
  while (lo < hi) {
    const ulong mid = lo + ((hi - lo) >> 1ul);
    if (offsets[mid] <= row) {
      lo = mid + 1ul;
    } else {
      hi = mid;
    }
  }
  if (batch > 0ul && offsets[lo] > row) {
    const ulong b = lo - 1ul;
    const long start = offsets[b];
    const long l = row - start;
    if (l >= 0L && static_cast<ulong>(l) < max_len) {
      out[idx] = padded[(b * max_len + static_cast<ulong>(l)) * inner + d];
    } else {
      out[idx] = zero_val;
    }
  } else {
    out[idx] = zero_val;
  }
}

#define REGISTER_JAGGED_DTYPE(DTYPE)                                         \
  template [[host_name("jagged_to_padded_dense_" #DTYPE)]] kernel void       \
  jagged_to_padded_dense<DTYPE>(                                             \
      const device DTYPE * values [[buffer(0)]],                             \
      const device long * offsets [[buffer(1)]],                             \
      device DTYPE * out [[buffer(2)]],                                      \
      constant DTYPE & pad_val [[buffer(3)]],                                \
      constant ulong & total [[buffer(4)]],                                  \
      constant ulong & max_len [[buffer(5)]],                                \
      constant ulong & inner [[buffer(6)]],                                  \
      constant ulong & total_values_rows [[buffer(7)]],                      \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("padded_dense_to_jagged_" #DTYPE)]] kernel void       \
  padded_dense_to_jagged<DTYPE>(                                             \
      const device DTYPE * padded [[buffer(0)]],                             \
      const device long * offsets [[buffer(1)]],                             \
      device DTYPE * out [[buffer(2)]],                                      \
      constant DTYPE & zero_val [[buffer(3)]],                               \
      constant ulong & total [[buffer(4)]],                                  \
      constant ulong & batch [[buffer(5)]],                                  \
      constant ulong & max_len [[buffer(6)]],                                \
      constant ulong & inner [[buffer(7)]],                                  \
      uint tid [[thread_position_in_grid]]);

REGISTER_JAGGED_DTYPE(float)
REGISTER_JAGGED_DTYPE(half)
REGISTER_JAGGED_DTYPE(bfloat)
REGISTER_JAGGED_DTYPE(long)
REGISTER_JAGGED_DTYPE(int)
REGISTER_JAGGED_DTYPE(short)
REGISTER_JAGGED_DTYPE(char)
REGISTER_JAGGED_DTYPE(uchar)
REGISTER_JAGGED_DTYPE(bool)

#define REGISTER_INDEX_ADD_PAIR16(DTYPE)                                     \
  template [[host_name("index_add_pair16_" #DTYPE "_long")]] kernel void     \
  index_add_dense_pair16<DTYPE, long>(                                       \
      device uint * output_words [[buffer(0)]],                              \
      const device uint * src_words [[buffer(1)]],                           \
      const device long * index [[buffer(2)]],                               \
      constant long & inner_pairs [[buffer(3)]],                             \
      constant long & out_dim [[buffer(4)]],                                 \
      constant long & n_idx [[buffer(5)]],                                   \
      device long * err [[buffer(6)]],                                       \
      uint3 tid [[thread_position_in_grid]]);

REGISTER_INDEX_ADD_PAIR16(half)
REGISTER_INDEX_ADD_PAIR16(bfloat)

// ---------------------------------------------------------------------------
// Fused Native Metal MoE Routing, Counting/Scatter, Permute & Unpermute
// (Zero host sync, zero global atomics, 128-bit coalesced vector memory ops)
// ---------------------------------------------------------------------------

struct MoeCountScatterParams {
  uint32_t total_assign; // M = num_tokens * top_k
  uint32_t num_experts;  // E <= 256
  uint32_t write_counts; // 1 -> populate counts_out[E]
  uint32_t pad0;
};

// Single-threadgroup stable counting sort + exclusive/inclusive expert prefix
// sums for E <= 256. Uses warp-ballot match groups (zero atomics) to produce
// `offs[E]`, `dst_slots[M]`, `row_id_map[M]`, and optional `counts[E]` in one
// launch.
template <typename IT>
[[kernel, max_total_threads_per_threadgroup(256)]]
void moe_count_and_scatter_idx(
    const device IT* expert_ids [[buffer(0)]],
    device int32_t* offs_out [[buffer(1)]],
    device int32_t* dst_slots_out [[buffer(2)]],
    device long* row_id_map_out [[buffer(3)]],
    device int32_t* counts_out [[buffer(4)]],
    constant MoeCountScatterParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t M = p.total_assign;
  const uint32_t E = p.num_experts;

  threadgroup uint32_t tg_sg_cnt[8][256];
  threadgroup uint32_t tg_warp_sums[8];

  for (uint32_t e = tid; e < E; e += 256u) {
    for (uint32_t s = 0u; s < 8u; ++s) {
      tg_sg_cnt[s][e] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Partition [0, M) into 8 contiguous chunks (one per simdgroup) for exact
  // stability. Cache expert IDs in registers when chunk <= 512 (M <= 4096).
  const uint32_t chunk = (M + 7u) >> 3u;
  const uint32_t sg_start = min(sg * chunk, M);
  const uint32_t sg_end = min((sg + 1u) * chunk, M);
  const bool use_cache = (sg_end - sg_start) <= 512u;
  uint8_t e_cache[16];

  uint32_t step_idx = 0u;
  for (uint32_t base = sg_start; base < sg_end; base += 32u, ++step_idx) {
    const uint32_t idx = base + lane;
    const bool valid = (idx < sg_end);
    uint32_t e_val = 0u;
    if (valid) {
      const long raw = static_cast<long>(expert_ids[idx]);
      e_val = (raw >= 0L && raw < static_cast<long>(E)) ? uint32_t(raw) : 0u;
      if (use_cache) {
        e_cache[step_idx] = uint8_t(e_val);
      }
    }
    uint32_t pending =
        uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
    while (pending != 0u) {
      const ushort lead = ushort(metal::ctz(pending));
      const uint32_t cur_e = simd_broadcast(e_val, lead);
      const uint32_t match = uint32_t(
          static_cast<simd_vote::vote_t>(simd_ballot(valid && e_val == cur_e)));
      if (lane == lead) {
        tg_sg_cnt[sg][cur_e] += metal::popcount(match);
      }
      pending &= ~match;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Per-expert cumulative counts across the 8 simdgroups, then 2-level
  // threadgroup exclusive prefix sum across all E experts.
  uint32_t my_total = 0u;
  if (tid < E) {
    uint32_t running = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
      const uint32_t c = tg_sg_cnt[s][tid];
      tg_sg_cnt[s][tid] = running;
      running += c;
    }
    my_total = running;
  }

  const uint32_t warp_excl = simd_prefix_exclusive_sum(my_total);
  const uint32_t warp_incl = warp_excl + my_total;
  if (lane == 31u) {
    tg_warp_sums[sg] = warp_incl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint32_t wv = (lane < 8u) ? tg_warp_sums[lane] : 0u;
    const uint32_t w_excl = simd_prefix_exclusive_sum(wv);
    if (lane < 8u) {
      tg_warp_sums[lane] = w_excl;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < E) {
    const uint32_t exp_start = tg_warp_sums[sg] + warp_excl;
    const uint32_t exp_end = exp_start + my_total;
    offs_out[tid] = static_cast<int32_t>(exp_end);
    if (p.write_counts != 0u) {
      counts_out[tid] = static_cast<int32_t>(my_total);
    }
    for (uint32_t s = 0u; s < 8u; ++s) {
      tg_sg_cnt[s][tid] += exp_start;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stable scatter: emit both forward destination slots and inverse row_id_map.
  const uint32_t lane_mask = (1u << lane) - 1u;
  step_idx = 0u;
  for (uint32_t base = sg_start; base < sg_end; base += 32u, ++step_idx) {
    const uint32_t idx = base + lane;
    const bool valid = (idx < sg_end);
    uint32_t e_val = 0u;
    if (valid) {
      if (use_cache) {
        e_val = uint32_t(e_cache[step_idx]);
      } else {
        const long raw = static_cast<long>(expert_ids[idx]);
        e_val = (raw >= 0L && raw < static_cast<long>(E)) ? uint32_t(raw) : 0u;
      }
    }
    uint32_t my_slot = 0u;
    uint32_t pending =
        uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
    while (pending != 0u) {
      const ushort lead = ushort(metal::ctz(pending));
      const uint32_t cur_e = simd_broadcast(e_val, lead);
      const uint32_t match = uint32_t(
          static_cast<simd_vote::vote_t>(simd_ballot(valid && e_val == cur_e)));
      uint32_t base_slot = 0u;
      if (lane == lead) {
        base_slot = tg_sg_cnt[sg][cur_e];
        tg_sg_cnt[sg][cur_e] = base_slot + metal::popcount(match);
      }
      base_slot = simd_broadcast(base_slot, lead);
      if (valid && e_val == cur_e) {
        my_slot = base_slot + metal::popcount(match & lane_mask);
      }
      pending &= ~match;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      dst_slots_out[idx] = static_cast<int32_t>(my_slot);
      row_id_map_out[my_slot] = static_cast<long>(idx);
    }
  }
}

template [[host_name("moe_count_and_scatter_idx_long")]]
kernel void moe_count_and_scatter_idx<long>(
    const device long* expert_ids [[buffer(0)]],
    device int32_t* offs_out [[buffer(1)]],
    device int32_t* dst_slots_out [[buffer(2)]],
    device long* row_id_map_out [[buffer(3)]],
    device int32_t* counts_out [[buffer(4)]],
    constant MoeCountScatterParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]);

template [[host_name("moe_count_and_scatter_idx_int")]]
kernel void moe_count_and_scatter_idx<int>(
    const device int* expert_ids [[buffer(0)]],
    device int32_t* offs_out [[buffer(1)]],
    device int32_t* dst_slots_out [[buffer(2)]],
    device long* row_id_map_out [[buffer(3)]],
    device int32_t* counts_out [[buffer(4)]],
    constant MoeCountScatterParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]);

// Inverts row_id_map[slot] = src_assign -> dst_slots[src_assign] = slot.
kernel void moe_invert_perm(
    const device long* row_id_map [[buffer(0)]],
    device int32_t* dst_slots [[buffer(1)]],
    constant uint32_t& total_assign [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid < total_assign) {
    const long src = row_id_map[tid];
    if (src >= 0L && src < static_cast<long>(total_assign)) {
      dst_slots[static_cast<uint32_t>(src)] = static_cast<int32_t>(tid);
    }
  }
}

struct MoeGatherParams {
  uint32_t total_rows;   // M = num_tokens * top_k
  uint32_t inner_units;  // hidden_size (scalar) or row_bytes / sizeof(Unit)
  uint32_t top_k;
  uint32_t top_k_shift;  // ctz(top_k) if power-of-2 else 0xFFFFFFFFu
};

// Vectorized byte-wise token gather: out[slot, u] = in[row_id_map[slot] / top_k, u].
template <typename Unit>
kernel void moe_gather_permute_vec(
    const device uchar* input [[buffer(0)]],
    const device long* row_id_map [[buffer(1)]],
    device uchar* output [[buffer(2)]],
    constant MoeGatherParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint32_t u = tid.x;
  const uint32_t slot = tid.y;
  if (u >= p.inner_units || slot >= p.total_rows) {
    return;
  }
  const uint32_t assign = static_cast<uint32_t>(row_id_map[slot]);
  const uint32_t tok = (p.top_k_shift != 0xFFFFFFFFu)
      ? (assign >> p.top_k_shift)
      : (assign / p.top_k);
  const ulong in_off = ulong(tok) * ulong(p.inner_units) + ulong(u);
  const ulong out_off = ulong(slot) * ulong(p.inner_units) + ulong(u);
  reinterpret_cast<device Unit*>(output)[out_off] =
      reinterpret_cast<const device Unit*>(input)[in_off];
}

template <typename T>
kernel void moe_gather_permute_scalar(
    const device T* input [[buffer(0)]],
    const device long* row_id_map [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant MoeGatherParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint32_t d = tid.x;
  const uint32_t slot = tid.y;
  if (d >= p.inner_units || slot >= p.total_rows) {
    return;
  }
  const uint32_t assign = static_cast<uint32_t>(row_id_map[slot]);
  const uint32_t tok = (p.top_k_shift != 0xFFFFFFFFu)
      ? (assign >> p.top_k_shift)
      : (assign / p.top_k);
  output[ulong(slot) * ulong(p.inner_units) + ulong(d)] =
      input[ulong(tok) * ulong(p.inner_units) + ulong(d)];
}

template [[host_name("moe_gather_permute_vec16")]]
kernel void moe_gather_permute_vec<uint4>(
    const device uchar* input [[buffer(0)]],
    const device long* row_id_map [[buffer(1)]],
    device uchar* output [[buffer(2)]],
    constant MoeGatherParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]);

template [[host_name("moe_gather_permute_vec8")]]
kernel void moe_gather_permute_vec<uint2>(
    const device uchar* input [[buffer(0)]],
    const device long* row_id_map [[buffer(1)]],
    device uchar* output [[buffer(2)]],
    constant MoeGatherParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]);

template [[host_name("moe_gather_permute_vec4")]]
kernel void moe_gather_permute_vec<uint>(
    const device uchar* input [[buffer(0)]],
    const device long* row_id_map [[buffer(1)]],
    device uchar* output [[buffer(2)]],
    constant MoeGatherParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]);

#define REGISTER_MOE_GATHER_SCALAR(DTYPE)                                    \
  template [[host_name("moe_gather_permute_" #DTYPE)]] kernel void           \
  moe_gather_permute_scalar<DTYPE>(                                          \
      const device DTYPE * input [[buffer(0)]],                              \
      const device long * row_id_map [[buffer(1)]],                          \
      device DTYPE * output [[buffer(2)]],                                   \
      constant MoeGatherParams & p [[buffer(3)]],                            \
      uint2 tid [[thread_position_in_grid]]);

REGISTER_MOE_GATHER_SCALAR(float)
REGISTER_MOE_GATHER_SCALAR(half)
REGISTER_MOE_GATHER_SCALAR(bfloat)

// 128-bit load/store helpers for float/half/bfloat MoE unpermute/backward.
template <typename T, int N>
struct alignas(sizeof(T) * N) MoeVec {
  T v[N];
};

struct MoeUnpermuteParams {
  uint32_t num_tokens;
  uint32_t hidden_size;
  uint32_t top_k;
  uint32_t weight_mode; // 0 = same dtype T, 1 = float32, 2 = unweighted (1.0)
};

// Zero-atomic fused unpermute (also serves as moe_gather_permute backward with
// weight_mode == 2): out[tok, d] = sum_{k=0..top_k-1} w[tok, k] * y[dst_slots[tok*K+k], d].
template <typename T>
kernel void moe_unpermute_weighted_fwd_vec(
    const device T* permuted [[buffer(0)]],
    const device int32_t* dst_slots [[buffer(1)]],
    const device uchar* weights_raw [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant MoeUnpermuteParams& p [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  constexpr int VEC = 16 / int(sizeof(T));
  const uint32_t d_vec = tid.x;
  const uint32_t tok = tid.y;
  const uint32_t vec_cols = p.hidden_size / uint32_t(VEC);
  if (d_vec >= vec_cols || tok >= p.num_tokens) {
    return;
  }

  float acc[VEC];
  #pragma unroll
  for (int i = 0; i < VEC; ++i) {
    acc[i] = 0.0f;
  }

  const uint32_t base_assign = tok * p.top_k;
  const ulong col_off = ulong(d_vec) * ulong(VEC);
  const ulong row_stride = ulong(p.hidden_size);

  for (uint32_t k = 0u; k < p.top_k; ++k) {
    const uint32_t a = base_assign + k;
    const uint32_t slot = static_cast<uint32_t>(dst_slots[a]);
    float w = 1.0f;
    if (p.weight_mode == 0u) {
      w = float(reinterpret_cast<const device T*>(weights_raw)[a]);
    } else if (p.weight_mode == 1u) {
      w = reinterpret_cast<const device float*>(weights_raw)[a];
    }
    const MoeVec<T, VEC> yv = *reinterpret_cast<const device MoeVec<T, VEC>*>(
        permuted + ulong(slot) * row_stride + col_off);
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc[i] = fma(w, float(yv.v[i]), acc[i]);
    }
  }

  MoeVec<T, VEC> ov;
  #pragma unroll
  for (int i = 0; i < VEC; ++i) {
    ov.v[i] = T(acc[i]);
  }
  *reinterpret_cast<device MoeVec<T, VEC>*>(
      out + ulong(tok) * row_stride + col_off) = ov;
}

template <typename T>
kernel void moe_unpermute_weighted_fwd_scalar(
    const device T* permuted [[buffer(0)]],
    const device int32_t* dst_slots [[buffer(1)]],
    const device uchar* weights_raw [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant MoeUnpermuteParams& p [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint32_t d = tid.x;
  const uint32_t tok = tid.y;
  if (d >= p.hidden_size || tok >= p.num_tokens) {
    return;
  }
  float acc = 0.0f;
  const uint32_t base_assign = tok * p.top_k;
  const ulong row_stride = ulong(p.hidden_size);
  for (uint32_t k = 0u; k < p.top_k; ++k) {
    const uint32_t a = base_assign + k;
    const uint32_t slot = static_cast<uint32_t>(dst_slots[a]);
    float w = 1.0f;
    if (p.weight_mode == 0u) {
      w = float(reinterpret_cast<const device T*>(weights_raw)[a]);
    } else if (p.weight_mode == 1u) {
      w = reinterpret_cast<const device float*>(weights_raw)[a];
    }
    acc = fma(w, float(permuted[ulong(slot) * row_stride + ulong(d)]), acc);
  }
  out[ulong(tok) * row_stride + ulong(d)] = T(acc);
}

struct MoeUnpermuteBwdParams {
  uint32_t num_tokens;
  uint32_t hidden_size;
  uint32_t top_k;
  uint32_t top_k_shift;       // ctz(top_k) if power-of-2 else 0xFFFFFFFFu
  uint32_t weight_mode;       // 0 = same dtype T, 1 = float32, 2 = unweighted
  uint32_t need_grad_perm;
  uint32_t need_grad_weights;
  uint32_t aligned_vec;       // 1 if D % VEC == 0 and 16B aligned
};

// Single fused backward kernel for weighted/unweighted unpermute:
// 1 simdgroup (32 lanes) per (tok, k) assignment, 4 simdgroups per TG.
// Computes grad_permuted[slot, :] = grad_out[tok, :] * w[tok, k] and
// grad_weights[tok, k] = dot(grad_out[tok, :], permuted[slot, :]) in one pass.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]]
void moe_unpermute_weighted_bwd(
    const device T* grad_out [[buffer(0)]],
    const device T* permuted [[buffer(1)]],
    const device int32_t* dst_slots [[buffer(2)]],
    const device uchar* weights_raw [[buffer(3)]],
    device T* grad_permuted [[buffer(4)]],
    device uchar* grad_weights_raw [[buffer(5)]],
    constant MoeUnpermuteBwdParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int VEC = 16 / int(sizeof(T));
  const uint32_t total_assign = p.num_tokens * p.top_k;
  const uint32_t assign = tgid * 4u + sgid;
  if (assign >= total_assign) {
    return;
  }

  const uint32_t tok = (p.top_k_shift != 0xFFFFFFFFu)
      ? (assign >> p.top_k_shift)
      : (assign / p.top_k);
  const uint32_t slot = static_cast<uint32_t>(dst_slots[assign]);
  float w = 1.0f;
  if (p.weight_mode == 0u) {
    w = float(reinterpret_cast<const device T*>(weights_raw)[assign]);
  } else if (p.weight_mode == 1u) {
    w = reinterpret_cast<const device float*>(weights_raw)[assign];
  }

  const uint32_t D = p.hidden_size;
  const device T* go_row = grad_out + ulong(tok) * ulong(D);
  const device T* y_row = permuted + ulong(slot) * ulong(D);
  device T* gp_row = grad_permuted + ulong(slot) * ulong(D);

  float dot = 0.0f;
  if (p.aligned_vec != 0u) {
    const uint32_t d_stride = 32u * uint32_t(VEC);
    for (uint32_t d = lane * uint32_t(VEC); d < D; d += d_stride) {
      const MoeVec<T, VEC> go_v =
          *reinterpret_cast<const device MoeVec<T, VEC>*>(go_row + d);
      if (p.need_grad_perm != 0u) {
        MoeVec<T, VEC> gp_v;
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
          gp_v.v[i] = T(float(go_v.v[i]) * w);
        }
        *reinterpret_cast<device MoeVec<T, VEC>*>(gp_row + d) = gp_v;
      }
      if (p.need_grad_weights != 0u) {
        const MoeVec<T, VEC> y_v =
            *reinterpret_cast<const device MoeVec<T, VEC>*>(y_row + d);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
          dot = fma(float(go_v.v[i]), float(y_v.v[i]), dot);
        }
      }
    }
  } else {
    for (uint32_t d = lane; d < D; d += 32u) {
      const float go_val = float(go_row[d]);
      if (p.need_grad_perm != 0u) {
        gp_row[d] = T(go_val * w);
      }
      if (p.need_grad_weights != 0u) {
        dot = fma(go_val, float(y_row[d]), dot);
      }
    }
  }

  if (p.need_grad_weights != 0u) {
    const float sum_dot = simd_sum(dot);
    if (lane == 0u) {
      if (p.weight_mode == 1u) {
        reinterpret_cast<device float*>(grad_weights_raw)[assign] = sum_dot;
      } else {
        reinterpret_cast<device T*>(grad_weights_raw)[assign] = T(sum_dot);
      }
    }
  }
}

#define REGISTER_MOE_UNPERMUTE(DTYPE)                                        \
  template [[host_name("moe_unpermute_weighted_fwd_vec_" #DTYPE)]]           \
  kernel void moe_unpermute_weighted_fwd_vec<DTYPE>(                         \
      const device DTYPE * permuted [[buffer(0)]],                           \
      const device int32_t * dst_slots [[buffer(1)]],                        \
      const device uchar * weights_raw [[buffer(2)]],                        \
      device DTYPE * out [[buffer(3)]],                                      \
      constant MoeUnpermuteParams & p [[buffer(4)]],                         \
      uint2 tid [[thread_position_in_grid]]);                                \
  template [[host_name("moe_unpermute_weighted_fwd_" #DTYPE)]]               \
  kernel void moe_unpermute_weighted_fwd_scalar<DTYPE>(                      \
      const device DTYPE * permuted [[buffer(0)]],                           \
      const device int32_t * dst_slots [[buffer(1)]],                        \
      const device uchar * weights_raw [[buffer(2)]],                        \
      device DTYPE * out [[buffer(3)]],                                      \
      constant MoeUnpermuteParams & p [[buffer(4)]],                         \
      uint2 tid [[thread_position_in_grid]]);                                \
  template [[host_name("moe_unpermute_weighted_bwd_" #DTYPE)]]               \
  kernel void moe_unpermute_weighted_bwd<DTYPE>(                             \
      const device DTYPE * grad_out [[buffer(0)]],                           \
      const device DTYPE * permuted [[buffer(1)]],                           \
      const device int32_t * dst_slots [[buffer(2)]],                        \
      const device uchar * weights_raw [[buffer(3)]],                        \
      device DTYPE * grad_permuted [[buffer(4)]],                            \
      device uchar * grad_weights_raw [[buffer(5)]],                         \
      constant MoeUnpermuteBwdParams & p [[buffer(6)]],                      \
      uint tgid [[threadgroup_position_in_grid]],                            \
      uint sgid [[simdgroup_index_in_threadgroup]],                          \
      uint lane [[thread_index_in_simdgroup]]);

REGISTER_MOE_UNPERMUTE(float)
REGISTER_MOE_UNPERMUTE(half)
REGISTER_MOE_UNPERMUTE(bfloat)

// ---------------------------------------------------------------------------
// Fused MoE Router Softmax + Top-K + Normalization + Aux/Z Loss (+ Backward)
// Supports E <= 256, top_k <= 16 with exact FP32 softmax & tie-breaking.
// ---------------------------------------------------------------------------

struct MoeRouterFwdParams {
  uint32_t num_tokens;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t norm_mode;        // 0 = none, 1 = clamp(min=eps), 2 = + eps
  uint32_t save_train_aux;   // 1 -> write probs_f32[N, E] & lse_f32[N]
  uint32_t out_weights_fp32; // 1 -> float32 topk_weights, 0 -> dtype T
  float eps;
  uint32_t pad0;
};

template <typename T>
kernel void moe_router_topk_softmax_fwd(
    const device T* logits [[buffer(0)]],
    device uchar* topk_weights_raw [[buffer(1)]],
    device long* topk_indices [[buffer(2)]],
    device float* probs_out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant MoeRouterFwdParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const uint32_t tok = tid;
  if (tok >= p.num_tokens) {
    return;
  }
  const uint32_t E = p.num_experts;
  const uint32_t K = p.top_k;
  const device T* row = logits + ulong(tok) * ulong(E);

  float max_v = -INFINITY;
  for (uint32_t e = 0u; e < E; ++e) {
    const float v = float(row[e]);
    max_v = (v > max_v) ? v : max_v;
  }

  float sum_exp = 0.0f;
  float top_v[16];
  uint32_t top_i[16];
  for (uint32_t j = 0u; j < K; ++j) {
    top_v[j] = -INFINITY;
    top_i[j] = 0u;
  }

  if (E <= 32u) {
    float exps[32];
    for (uint32_t e = 0u; e < E; ++e) {
      const float ev = metal::exp(float(row[e]) - max_v);
      exps[e] = ev;
      sum_exp += ev;
    }
    const float inv_s = 1.0f / sum_exp;
    const float lse = max_v + metal::log(sum_exp);
    if (p.save_train_aux != 0u) {
      lse_out[tok] = lse;
    }
    device float* prow = probs_out + ulong(tok) * ulong(E);
    for (uint32_t e = 0u; e < E; ++e) {
      const float pr = exps[e] * inv_s;
      if (p.save_train_aux != 0u) {
        prow[e] = pr;
      }
      if (pr > top_v[K - 1u]) {
        uint32_t pos = K - 1u;
        while (pos > 0u && pr > top_v[pos - 1u]) {
          top_v[pos] = top_v[pos - 1u];
          top_i[pos] = top_i[pos - 1u];
          --pos;
        }
        top_v[pos] = pr;
        top_i[pos] = e;
      }
    }
  } else {
    for (uint32_t e = 0u; e < E; ++e) {
      sum_exp += metal::exp(float(row[e]) - max_v);
    }
    const float inv_s = 1.0f / sum_exp;
    const float lse = max_v + metal::log(sum_exp);
    if (p.save_train_aux != 0u) {
      lse_out[tok] = lse;
    }
    device float* prow = probs_out + ulong(tok) * ulong(E);
    for (uint32_t e = 0u; e < E; ++e) {
      const float pr = metal::exp(float(row[e]) - max_v) * inv_s;
      if (p.save_train_aux != 0u) {
        prow[e] = pr;
      }
      if (pr > top_v[K - 1u]) {
        uint32_t pos = K - 1u;
        while (pos > 0u && pr > top_v[pos - 1u]) {
          top_v[pos] = top_v[pos - 1u];
          top_i[pos] = top_i[pos - 1u];
          --pos;
        }
        top_v[pos] = pr;
        top_i[pos] = e;
      }
    }
  }

  float inv_denom = 1.0f;
  if (p.norm_mode != 0u) {
    float s = 0.0f;
    for (uint32_t j = 0u; j < K; ++j) {
      s += top_v[j];
    }
    const float denom = (p.norm_mode == 1u) ? max(s, p.eps) : (s + p.eps);
    inv_denom = 1.0f / denom;
  }

  const ulong out_base = ulong(tok) * ulong(K);
  for (uint32_t j = 0u; j < K; ++j) {
    const float w = top_v[j] * inv_denom;
    topk_indices[out_base + ulong(j)] = static_cast<long>(top_i[j]);
    if (p.out_weights_fp32 != 0u) {
      reinterpret_cast<device float*>(topk_weights_raw)[out_base + ulong(j)] = w;
    } else {
      reinterpret_cast<device T*>(topk_weights_raw)[out_base + ulong(j)] = T(w);
    }
  }
}

struct MoeRouterLossReduceParams {
  uint32_t num_tokens;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t pad0;
  float aux_coef;
  float z_coef;
};

// Single-threadgroup reduction producing scalar aux_loss and z_loss.
[[kernel, max_total_threads_per_threadgroup(256)]]
void moe_router_loss_reduce(
    const device float* probs_f32 [[buffer(0)]],
    const device float* lse_f32 [[buffer(1)]],
    const device int32_t* counts_i32 [[buffer(2)]],
    device float* aux_loss_out [[buffer(3)]],
    device float* z_loss_out [[buffer(4)]],
    constant MoeRouterLossReduceParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t N = p.num_tokens;
  const uint32_t E = p.num_experts;

  // Reduce z_loss = mean(lse^2) * z_coef and weighted prob sum
  // aux_sum = sum_{n, e} counts[e] * probs[n, e] simultaneously.
  threadgroup float tg_counts[256];
  for (uint32_t e = tid; e < E; e += 256u) {
    tg_counts[e] = float(counts_i32[e]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_z = 0.0f;
  float local_aux = 0.0f;
  for (uint32_t n = tid; n < N; n += 256u) {
    const float l = lse_f32[n];
    local_z = fma(l, l, local_z);
    const device float* prow = probs_f32 + ulong(n) * ulong(E);
    float row_dot = 0.0f;
    for (uint32_t e = 0u; e < E; ++e) {
      row_dot = fma(tg_counts[e], prow[e], row_dot);
    }
    local_aux += row_dot;
  }

  local_z = simd_sum(local_z);
  local_aux = simd_sum(local_aux);

  threadgroup float tg_z[8];
  threadgroup float tg_a[8];
  if (lane == 0u) {
    tg_z[sg] = local_z;
    tg_a[sg] = local_aux;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float vz = (lane < 8u) ? tg_z[lane] : 0.0f;
    const float va = (lane < 8u) ? tg_a[lane] : 0.0f;
    const float tot_z = simd_sum(vz);
    const float tot_a = simd_sum(va);
    if (lane == 0u) {
      const float inv_n = (N > 0u) ? (1.0f / float(N)) : 0.0f;
      const float inv_nk = (N > 0u && p.top_k > 0u)
          ? (1.0f / (float(N) * float(p.top_k)))
          : 0.0f;
      z_loss_out[0] = (tot_z * inv_n) * p.z_coef;
      aux_loss_out[0] = (tot_a * inv_n * inv_nk) * (p.aux_coef * float(E));
    }
  }
}

struct MoeRouterBwdParams {
  uint32_t num_tokens;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t norm_mode;
  uint32_t has_grad_w;
  uint32_t has_grad_aux;
  uint32_t has_grad_z;
  uint32_t grad_w_fp32;
  float eps;
  float aux_coef;
  float z_coef;
  uint32_t pad0;
};

template <typename T>
kernel void moe_router_topk_softmax_bwd(
    const device uchar* grad_w_raw [[buffer(0)]],
    const device float* grad_aux [[buffer(1)]],
    const device float* grad_z [[buffer(2)]],
    const device float* probs_f32 [[buffer(3)]],
    const device float* lse_f32 [[buffer(4)]],
    const device long* topk_indices [[buffer(5)]],
    const device int32_t* counts_i32 [[buffer(6)]],
    device T* grad_logits [[buffer(7)]],
    constant MoeRouterBwdParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  const uint32_t tok = tid;
  if (tok >= p.num_tokens) {
    return;
  }
  const uint32_t N = p.num_tokens;
  const uint32_t E = p.num_experts;
  const uint32_t K = p.top_k;
  const device float* prow = probs_f32 + ulong(tok) * ulong(E);
  const ulong k_base = ulong(tok) * ulong(K);

  uint32_t idx[16];
  float g_top[16];
  float p_top[16];
  float w_sum = 0.0f;
  for (uint32_t j = 0u; j < K; ++j) {
    const uint32_t ej = static_cast<uint32_t>(topk_indices[k_base + ulong(j)]);
    idx[j] = ej;
    const float pj = prow[ej];
    p_top[j] = pj;
    w_sum += pj;
    g_top[j] = 0.0f;
  }

  if (p.has_grad_w != 0u) {
    float gw[16];
    for (uint32_t j = 0u; j < K; ++j) {
      gw[j] = (p.grad_w_fp32 != 0u)
          ? reinterpret_cast<const device float*>(grad_w_raw)[k_base + ulong(j)]
          : float(reinterpret_cast<const device T*>(grad_w_raw)[k_base + ulong(j)]);
    }
    if (p.norm_mode == 0u) {
      for (uint32_t j = 0u; j < K; ++j) {
        g_top[j] = gw[j];
      }
    } else if (p.norm_mode == 1u) {
      if (w_sum > p.eps) {
        const float inv_d = 1.0f / w_sum;
        float dot_gw = 0.0f;
        for (uint32_t j = 0u; j < K; ++j) {
          dot_gw = fma(gw[j], p_top[j] * inv_d, dot_gw);
        }
        for (uint32_t j = 0u; j < K; ++j) {
          g_top[j] = (gw[j] - dot_gw) * inv_d;
        }
      } else {
        const float inv_eps = 1.0f / p.eps;
        for (uint32_t j = 0u; j < K; ++j) {
          g_top[j] = gw[j] * inv_eps;
        }
      }
    } else {
      const float inv_d = 1.0f / (w_sum + p.eps);
      float dot_gw = 0.0f;
      for (uint32_t j = 0u; j < K; ++j) {
        dot_gw = fma(gw[j], p_top[j] * inv_d, dot_gw);
      }
      for (uint32_t j = 0u; j < K; ++j) {
        g_top[j] = (gw[j] - dot_gw) * inv_d;
      }
    }
  }

  const float aux_scale = (p.has_grad_aux != 0u)
      ? (grad_aux[0] * p.aux_coef * float(E) /
         (float(N) * float(K) * float(N)))
      : 0.0f;
  const float z_term = (p.has_grad_z != 0u)
      ? (grad_z[0] * (2.0f * p.z_coef / float(N)) * lse_f32[tok])
      : 0.0f;

  float dot_p = 0.0f;
  for (uint32_t j = 0u; j < K; ++j) {
    dot_p = fma(g_top[j], p_top[j], dot_p);
  }
  if (aux_scale != 0.0f) {
    for (uint32_t e = 0u; e < E; ++e) {
      dot_p = fma(aux_scale * float(counts_i32[e]), prow[e], dot_p);
    }
  }

  device T* gl_row = grad_logits + ulong(tok) * ulong(E);
  for (uint32_t e = 0u; e < E; ++e) {
    float gp = aux_scale * float(counts_i32[e]);
    for (uint32_t j = 0u; j < K; ++j) {
      if (idx[j] == e) {
        gp += g_top[j];
      }
    }
    const float pe = prow[e];
    gl_row[e] = T(pe * (gp - dot_p + z_term));
  }
}

#define REGISTER_MOE_ROUTER(DTYPE)                                           \
  template [[host_name("moe_router_topk_softmax_fwd_" #DTYPE)]] kernel void  \
  moe_router_topk_softmax_fwd<DTYPE>(                                        \
      const device DTYPE * logits [[buffer(0)]],                             \
      device uchar * topk_weights_raw [[buffer(1)]],                         \
      device long * topk_indices [[buffer(2)]],                              \
      device float * probs_out [[buffer(3)]],                                \
      device float * lse_out [[buffer(4)]],                                  \
      constant MoeRouterFwdParams & p [[buffer(5)]],                         \
      uint tid [[thread_position_in_grid]]);                                 \
  template [[host_name("moe_router_topk_softmax_bwd_" #DTYPE)]] kernel void  \
  moe_router_topk_softmax_bwd<DTYPE>(                                        \
      const device uchar * grad_w_raw [[buffer(0)]],                         \
      const device float * grad_aux [[buffer(1)]],                           \
      const device float * grad_z [[buffer(2)]],                             \
      const device float * probs_f32 [[buffer(3)]],                          \
      const device float * lse_f32 [[buffer(4)]],                            \
      const device long * topk_indices [[buffer(5)]],                        \
      const device int32_t * counts_i32 [[buffer(6)]],                       \
      device DTYPE * grad_logits [[buffer(7)]],                              \
      constant MoeRouterBwdParams & p [[buffer(8)]],                         \
      uint tid [[thread_position_in_grid]]);

REGISTER_MOE_ROUTER(float)
REGISTER_MOE_ROUTER(half)
REGISTER_MOE_ROUTER(bfloat)

// Single-threadgroup fused MoE Router Softmax + Top-K + Counting/Scatter +
// Optional Aux/Z Loss Reduction (E <= 256, top_k <= 16, zero global atomics).
// Collapses router forward + count/scatter + loss reduction into 1 launch.
struct MoeRouterCountScatterParams {
  uint32_t num_tokens;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t norm_mode;        // 0 = none, 1 = clamp(min=eps), 2 = + eps
  uint32_t save_train_aux;   // 1 -> write probs_out & lse_out
  uint32_t compute_losses;   // 1 -> write aux_loss_out & z_loss_out
  uint32_t write_counts;     // 1 -> write counts_out
  uint32_t out_weights_fp32; // 1 -> float32 topk_weights, 0 -> dtype T
  float eps;
  float aux_coef;
  float z_coef;
  uint32_t pad0;
};

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]]
void moe_router_count_scatter_fwd(
    const device T* logits [[buffer(0)]],
    device uchar* topk_weights_raw [[buffer(1)]],
    device long* topk_indices [[buffer(2)]],
    device int32_t* offs_out [[buffer(3)]],
    device int32_t* dst_slots_out [[buffer(4)]],
    device long* row_id_map_out [[buffer(5)]],
    device int32_t* counts_out [[buffer(6)]],
    device float* probs_out [[buffer(7)]],
    device float* lse_out [[buffer(8)]],
    device float* aux_loss_out [[buffer(9)]],
    device float* z_loss_out [[buffer(10)]],
    constant MoeRouterCountScatterParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t N = p.num_tokens;
  const uint32_t E = p.num_experts;
  const uint32_t K = p.top_k;
  if (E == 0u || E > 256u || K == 0u || K > 16u) {
    return;
  }

  threadgroup uint32_t tg_sg_cnt[8][256];
  threadgroup uint32_t tg_warp_sums[8];
  threadgroup float tg_counts[256];
  threadgroup float tg_z[8];
  threadgroup float tg_a[8];

  for (uint32_t i = tid; i < 8u * E; i += 256u) {
    tg_sg_cnt[i / E][i % E] = 0u;
  }

  const bool write_probs = (p.save_train_aux != 0u || p.compute_losses != 0u);
  float local_z = 0.0f;

  // Pass 1: per-token FP32 softmax, top-k selection, normalization, and z-loss.
  for (uint32_t tok = tid; tok < N; tok += 256u) {
    const device T* row = logits + ulong(tok) * ulong(E);
    float max_v = -INFINITY;
    for (uint32_t e = 0u; e < E; ++e) {
      const float v = float(row[e]);
      max_v = (v > max_v) ? v : max_v;
    }

    float sum_exp = 0.0f;
    float top_v[16];
    uint32_t top_i[16];
    for (uint32_t j = 0u; j < K; ++j) {
      top_v[j] = -INFINITY;
      top_i[j] = 0u;
    }

    if (E <= 32u) {
      float exps[32];
      for (uint32_t e = 0u; e < E; ++e) {
        const float ev = metal::exp(float(row[e]) - max_v);
        exps[e] = ev;
        sum_exp += ev;
      }
      const float inv_s = 1.0f / sum_exp;
      if (p.save_train_aux != 0u || p.compute_losses != 0u) {
        const float lse = max_v + metal::log(sum_exp);
        if (p.save_train_aux != 0u) {
          lse_out[tok] = lse;
        }
        if (p.compute_losses != 0u) {
          local_z = fma(lse, lse, local_z);
        }
      }
      device float* prow = probs_out + ulong(tok) * ulong(E);
      for (uint32_t e = 0u; e < E; ++e) {
        const float pr = exps[e] * inv_s;
        if (write_probs) {
          prow[e] = pr;
        }
        if (pr > top_v[K - 1u]) {
          uint32_t pos = K - 1u;
          while (pos > 0u && pr > top_v[pos - 1u]) {
            top_v[pos] = top_v[pos - 1u];
            top_i[pos] = top_i[pos - 1u];
            --pos;
          }
          top_v[pos] = pr;
          top_i[pos] = e;
        }
      }
    } else {
      for (uint32_t e = 0u; e < E; ++e) {
        sum_exp += metal::exp(float(row[e]) - max_v);
      }
      const float inv_s = 1.0f / sum_exp;
      if (p.save_train_aux != 0u || p.compute_losses != 0u) {
        const float lse = max_v + metal::log(sum_exp);
        if (p.save_train_aux != 0u) {
          lse_out[tok] = lse;
        }
        if (p.compute_losses != 0u) {
          local_z = fma(lse, lse, local_z);
        }
      }
      device float* prow = probs_out + ulong(tok) * ulong(E);
      for (uint32_t e = 0u; e < E; ++e) {
        const float pr = metal::exp(float(row[e]) - max_v) * inv_s;
        if (write_probs) {
          prow[e] = pr;
        }
        if (pr > top_v[K - 1u]) {
          uint32_t pos = K - 1u;
          while (pos > 0u && pr > top_v[pos - 1u]) {
            top_v[pos] = top_v[pos - 1u];
            top_i[pos] = top_i[pos - 1u];
            --pos;
          }
          top_v[pos] = pr;
          top_i[pos] = e;
        }
      }
    }

    float inv_denom = 1.0f;
    if (p.norm_mode != 0u) {
      float s = 0.0f;
      for (uint32_t j = 0u; j < K; ++j) {
        s += top_v[j];
      }
      const float denom = (p.norm_mode == 1u) ? max(s, p.eps) : (s + p.eps);
      inv_denom = 1.0f / denom;
    }

    const ulong out_base = ulong(tok) * ulong(K);
    for (uint32_t j = 0u; j < K; ++j) {
      const float w = top_v[j] * inv_denom;
      topk_indices[out_base + ulong(j)] = static_cast<long>(top_i[j]);
      if (p.out_weights_fp32 != 0u) {
        reinterpret_cast<device float*>(topk_weights_raw)[out_base + ulong(j)] = w;
      } else {
        reinterpret_cast<device T*>(topk_weights_raw)[out_base + ulong(j)] = T(w);
      }
    }
  }

  // Ensure all Pass 1 topk_indices / probs_out device writes and tg_sg_cnt
  // zero-init are visible across all simdgroups before Pass 2 counting/scatter.
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Pass 2: stable 8-simdgroup warp-ballot counting sort + 2-level prefix sum.
  const uint32_t M = N * K;
  const uint32_t chunk = (M + 7u) >> 3u;
  const uint32_t sg_start = min(sg * chunk, M);
  const uint32_t sg_end = min((sg + 1u) * chunk, M);
  const bool use_cache = (sg_end - sg_start) <= 512u;
  uint8_t e_cache[16];

  uint32_t step_idx = 0u;
  for (uint32_t base = sg_start; base < sg_end; base += 32u, ++step_idx) {
    const uint32_t idx = base + lane;
    const bool valid = (idx < sg_end);
    uint32_t e_val = 0u;
    if (valid) {
      const long raw = topk_indices[idx];
      e_val = (raw >= 0L && raw < static_cast<long>(E)) ? uint32_t(raw) : 0u;
      if (use_cache) {
        e_cache[step_idx] = uint8_t(e_val);
      }
    }
    uint32_t pending =
        uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
    while (pending != 0u) {
      const ushort lead = ushort(metal::ctz(pending));
      const uint32_t cur_e = simd_broadcast(e_val, lead);
      const uint32_t match = uint32_t(
          static_cast<simd_vote::vote_t>(simd_ballot(valid && e_val == cur_e)));
      if (lane == lead) {
        tg_sg_cnt[sg][cur_e] += metal::popcount(match);
      }
      pending &= ~match;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint32_t my_total = 0u;
  if (tid < E) {
    uint32_t running = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
      const uint32_t c = tg_sg_cnt[s][tid];
      tg_sg_cnt[s][tid] = running;
      running += c;
    }
    my_total = running;
    tg_counts[tid] = float(running);
  }

  const uint32_t warp_excl = simd_prefix_exclusive_sum(my_total);
  const uint32_t warp_incl = warp_excl + my_total;
  if (lane == 31u) {
    tg_warp_sums[sg] = warp_incl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint32_t wv = (lane < 8u) ? tg_warp_sums[lane] : 0u;
    const uint32_t w_excl = simd_prefix_exclusive_sum(wv);
    if (lane < 8u) {
      tg_warp_sums[lane] = w_excl;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < E) {
    const uint32_t exp_start = tg_warp_sums[sg] + warp_excl;
    const uint32_t exp_end = exp_start + my_total;
    offs_out[tid] = static_cast<int32_t>(exp_end);
    if (p.write_counts != 0u) {
      counts_out[tid] = static_cast<int32_t>(my_total);
    }
    for (uint32_t s = 0u; s < 8u; ++s) {
      tg_sg_cnt[s][tid] += exp_start;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t lane_mask = (1u << lane) - 1u;
  step_idx = 0u;
  for (uint32_t base = sg_start; base < sg_end; base += 32u, ++step_idx) {
    const uint32_t idx = base + lane;
    const bool valid = (idx < sg_end);
    uint32_t e_val = 0u;
    if (valid) {
      if (use_cache) {
        e_val = uint32_t(e_cache[step_idx]);
      } else {
        const long raw = topk_indices[idx];
        e_val = (raw >= 0L && raw < static_cast<long>(E)) ? uint32_t(raw) : 0u;
      }
    }
    uint32_t my_slot = 0u;
    uint32_t pending =
        uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
    while (pending != 0u) {
      const ushort lead = ushort(metal::ctz(pending));
      const uint32_t cur_e = simd_broadcast(e_val, lead);
      const uint32_t match = uint32_t(
          static_cast<simd_vote::vote_t>(simd_ballot(valid && e_val == cur_e)));
      uint32_t base_slot = 0u;
      if (lane == lead) {
        base_slot = tg_sg_cnt[sg][cur_e];
        tg_sg_cnt[sg][cur_e] = base_slot + metal::popcount(match);
      }
      base_slot = simd_broadcast(base_slot, lead);
      if (valid && e_val == cur_e) {
        my_slot = base_slot + metal::popcount(match & lane_mask);
      }
      pending &= ~match;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      dst_slots_out[idx] = static_cast<int32_t>(my_slot);
      row_id_map_out[my_slot] = static_cast<long>(idx);
    }
  }

  // Pass 3 (TG-uniform): scalar aux_loss & z_loss reduction from L1-resident probs.
  if (p.compute_losses != 0u) {
    float local_aux = 0.0f;
    for (uint32_t n = tid; n < N; n += 256u) {
      const device float* prow = probs_out + ulong(n) * ulong(E);
      float row_dot = 0.0f;
      for (uint32_t e = 0u; e < E; ++e) {
        row_dot = fma(tg_counts[e], prow[e], row_dot);
      }
      local_aux += row_dot;
    }
    local_z = simd_sum(local_z);
    local_aux = simd_sum(local_aux);
    if (lane == 0u) {
      tg_z[sg] = local_z;
      tg_a[sg] = local_aux;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const float vz = (lane < 8u) ? tg_z[lane] : 0.0f;
      const float va = (lane < 8u) ? tg_a[lane] : 0.0f;
      const float tot_z = simd_sum(vz);
      const float tot_a = simd_sum(va);
      if (lane == 0u) {
        const float inv_n = (N > 0u) ? (1.0f / float(N)) : 0.0f;
        const float inv_nk = (N > 0u && K > 0u)
            ? (1.0f / (float(N) * float(K)))
            : 0.0f;
        z_loss_out[0] = (tot_z * inv_n) * p.z_coef;
        aux_loss_out[0] = (tot_a * inv_n * inv_nk) * (p.aux_coef * float(E));
      }
    }
  }
}

#define REGISTER_MOE_ROUTER_COUNT_SCATTER(DTYPE)                               \
  template [[host_name("moe_router_count_scatter_fwd_" #DTYPE)]] kernel void   \
  moe_router_count_scatter_fwd<DTYPE>(                                         \
      const device DTYPE * logits [[buffer(0)]],                               \
      device uchar * topk_weights_raw [[buffer(1)]],                           \
      device long * topk_indices [[buffer(2)]],                                \
      device int32_t * offs_out [[buffer(3)]],                                 \
      device int32_t * dst_slots_out [[buffer(4)]],                            \
      device long * row_id_map_out [[buffer(5)]],                              \
      device int32_t * counts_out [[buffer(6)]],                               \
      device float * probs_out [[buffer(7)]],                                  \
      device float * lse_out [[buffer(8)]],                                    \
      device float * aux_loss_out [[buffer(9)]],                               \
      device float * z_loss_out [[buffer(10)]],                                \
      constant MoeRouterCountScatterParams & p [[buffer(11)]],                 \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint lane [[thread_index_in_simdgroup]]);

REGISTER_MOE_ROUTER_COUNT_SCATTER(float)
REGISTER_MOE_ROUTER_COUNT_SCATTER(half)
REGISTER_MOE_ROUTER_COUNT_SCATTER(bfloat)
