#include "Embedding.h"
#include "atomic.h"
#include "utils.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using namespace p10::metal;

template <typename O>
static inline void resolve_outer_offsets(
    uint tid,
    constant EmbeddingDenseBackwardParams<uint32_t>& params,
    thread O& grad_offset,
    thread O& indices_offset) {
  grad_offset = 0;
  indices_offset = 0;
  uint remaining = tid;
  uint nd = params.outer_ndim;
  for (uint d = 0; d < nd; ++d) {
    uint dim_idx = nd - 1 - d;
    uint dim_size = params.outer_sizes[dim_idx];
    uint coord = remaining % dim_size;
    remaining /= dim_size;
    grad_offset += static_cast<O>(coord) *
        static_cast<O>(params.grad_outer_strides[dim_idx]);
    indices_offset +=
        static_cast<O>(coord) * static_cast<O>(params.indices_strides[dim_idx]);
  }
}

template <typename I, typename O>
kernel void embedding_dense_backward_count(
    const device I* indices [[buffer(0)]],
    device atomic_uint* counts [[buffer(1)]],
    constant EmbeddingDenseBackwardParams<uint32_t>& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  O grad_offset_unused = 0;
  O indices_offset = 0;
  resolve_outer_offsets<O>(tid, params, grad_offset_unused, indices_offset);
  long weight_idx = static_cast<long>(indices[indices_offset]);
  if (weight_idx == params.padding_idx) {
    return;
  }
  atomic_fetch_add_explicit(counts + weight_idx, 1u, memory_order_relaxed);
}

template <typename T, typename I, typename O>
kernel void embedding_dense_backward(
    const device T* grad [[buffer(0)]],
    const device I* indices [[buffer(1)]],
    const device uint* counts [[buffer(2)]],
    device AtomicType_t<float>* grad_weight [[buffer(3)]],
    constant EmbeddingDenseBackwardParams<uint32_t>& params [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  uint feature_size = params.feature_size;
  uint index_pos = tid / feature_size;
  uint feature_idx = tid % feature_size;

  O grad_outer_offset = 0;
  O indices_offset = 0;
  resolve_outer_offsets<O>(
      index_pos, params, grad_outer_offset, indices_offset);

  long weight_idx = static_cast<long>(indices[indices_offset]);
  if (weight_idx == params.padding_idx) {
    return;
  }

  O grad_offset = grad_outer_offset +
      static_cast<O>(feature_idx) * static_cast<O>(params.grad_feature_stride);
  float grad_val = static_cast<float>(grad[grad_offset]);
  if (params.scale_grad_by_freq) {
    uint c = counts[weight_idx];
    if (c == 0) {
      return;
    }
    grad_val /= static_cast<float>(c);
  }

  AtomicType<float>::atomic_add(
      grad_weight,
      static_cast<long>(weight_idx) * feature_size + feature_idx,
      grad_val);
}

#define REGISTER_EMBEDDING_DENSE_BACKWARD_COUNT(I, O, OSUFFIX)                \
  template [[host_name("embedding_dense_backward_count_" #I "_" #OSUFFIX)]]   \
  kernel void embedding_dense_backward_count<I, O>(                           \
      const device I * indices [[buffer(0)]],                                 \
      device atomic_uint * counts [[buffer(1)]],                              \
      constant EmbeddingDenseBackwardParams<uint32_t> & params [[buffer(2)]], \
      uint tid [[thread_position_in_grid]])

#define REGISTER_EMBEDDING_DENSE_BACKWARD(T, I, O, OSUFFIX)                   \
  template [[host_name("embedding_dense_backward_" #T "_" #I "_" #OSUFFIX)]]  \
  kernel void embedding_dense_backward<T, I, O>(                              \
      const device T * grad [[buffer(0)]],                                    \
      const device I * indices [[buffer(1)]],                                 \
      const device uint * counts [[buffer(2)]],                               \
      device AtomicType_t<float> * grad_weight [[buffer(3)]],                 \
      constant EmbeddingDenseBackwardParams<uint32_t> & params [[buffer(4)]], \
      uint tid [[thread_position_in_grid]])

REGISTER_EMBEDDING_DENSE_BACKWARD_COUNT(int, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD_COUNT(int, ulong, 64);
REGISTER_EMBEDDING_DENSE_BACKWARD_COUNT(long, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD_COUNT(long, ulong, 64);

REGISTER_EMBEDDING_DENSE_BACKWARD(float, int, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD(float, int, ulong, 64);
REGISTER_EMBEDDING_DENSE_BACKWARD(float, long, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD(float, long, ulong, 64);
REGISTER_EMBEDDING_DENSE_BACKWARD(half, int, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD(half, int, ulong, 64);
REGISTER_EMBEDDING_DENSE_BACKWARD(half, long, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD(half, long, ulong, 64);
REGISTER_EMBEDDING_DENSE_BACKWARD(bfloat, int, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD(bfloat, int, ulong, 64);
REGISTER_EMBEDDING_DENSE_BACKWARD(bfloat, long, uint, 32);
REGISTER_EMBEDDING_DENSE_BACKWARD(bfloat, long, ulong, 64);

// Embedding forward: gathers `weight[indices[i]]` rows into the output.
// One thread moves up to 16 bytes of a row, so neighboring lanes of a
// threadgroup touch consecutive addresses on both sides. The row is treated as
// raw bytes, which lets a single kernel serve every storage type. The weight is
// streamed through the device address space: it is far larger than the constant
// cache and is read once, so it does not benefit from the constant path.
template <typename I>
kernel void embedding_forward(
    const device uchar* weight [[buffer(0)]],
    const device I* indices [[buffer(1)]],
    device uchar* out [[buffer(2)]],
    constant uint& num_embeddings [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    device long* err [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint pos = tid.x * 16u;
  if (pos >= row_bytes) {
    return;
  }
  // The copy reports an out-of-range entry into the stream's error buffer as
  // it reads it; clamping keeps the same entry inside the weight until the
  // wait that raises the report.
  const long ix_raw = static_cast<long>(indices[tid.y]);
  const long limit = long(num_embeddings);
  if (ix_raw < -limit || ix_raw >= limit) {
    err[1] = ix_raw;
    err[2] = limit;
    err[0] = 1;
  }
  const long ix_wrapped = ix_raw < 0 ? ix_raw + limit : ix_raw;
  const long ix = ix_wrapped < 0
      ? 0
      : (ix_wrapped >= limit ? limit - 1 : ix_wrapped);
  const ulong src = static_cast<ulong>(ix) * row_bytes + pos;
  const ulong dst = static_cast<ulong>(tid.y) * row_bytes + pos;
  const uint remaining = min(16u, row_bytes - pos);
  if (remaining == 16u && ((dst | src) & 15ul) == 0ul) {
    *reinterpret_cast<device uint4*>(out + dst) =
        *reinterpret_cast<const device uint4*>(weight + src);
    return;
  }
  for (uint i = 0; i < remaining; ++i) {
    out[dst + i] = weight[src + i];
  }
}

#define REGISTER_EMBEDDING_FORWARD(I)                                  \
  template [[host_name("embedding_forward_" #I)]] kernel void          \
  embedding_forward<I>(                                                \
      const device uchar * weight [[buffer(0)]],                       \
      const device I * indices [[buffer(1)]],                          \
      device uchar * out [[buffer(2)]],                                \
      constant uint& num_embeddings [[buffer(3)]],                     \
      constant uint& row_bytes [[buffer(4)]],                          \
      device long * err [[buffer(5)]],                                 \
      uint2 tid [[thread_position_in_grid]])

REGISTER_EMBEDDING_FORWARD(int);
REGISTER_EMBEDDING_FORWARD(long);

// Fast contiguous 2D-grid embedding backward: eliminates N-D coordinate div/mod
// loops when grad and indices are packed contiguous buffers.
template <typename I>
kernel void embedding_dense_backward_count_dense(
    const device I* indices [[buffer(0)]],
    device atomic_uint* counts [[buffer(1)]],
    constant uint& num_indices [[buffer(2)]],
    constant long& num_weights [[buffer(3)]],
    constant long& padding_idx [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= num_indices) {
    return;
  }
  long weight_idx = static_cast<long>(indices[tid]);
  if (weight_idx == padding_idx) {
    return;
  }
  if (weight_idx < 0) {
    weight_idx += num_weights;
  }
  if (weight_idx >= 0 && weight_idx < num_weights) {
    atomic_fetch_add_explicit(counts + weight_idx, 1u, memory_order_relaxed);
  }
}

template <typename T, typename I>
kernel void embedding_dense_backward_dense(
    const device T* grad [[buffer(0)]],
    const device I* indices [[buffer(1)]],
    const device uint* counts [[buffer(2)]],
    device AtomicType_t<float>* grad_weight [[buffer(3)]],
    constant uint& feature_size [[buffer(4)]],
    constant uint& num_indices [[buffer(5)]],
    constant long& num_weights [[buffer(6)]],
    constant long& padding_idx [[buffer(7)]],
    constant uint& scale_by_freq [[buffer(8)]],
    uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= feature_size || tid.y >= num_indices) {
    return;
  }
  long weight_idx = static_cast<long>(indices[tid.y]);
  if (weight_idx == padding_idx) {
    return;
  }
  if (weight_idx < 0) {
    weight_idx += num_weights;
  }
  if (weight_idx < 0 || weight_idx >= num_weights) {
    return;
  }
  const ulong grad_off = ulong(tid.y) * ulong(feature_size) + ulong(tid.x);
  float grad_val = static_cast<float>(grad[grad_off]);
  if (scale_by_freq != 0u) {
    const uint c = counts[weight_idx];
    if (c == 0u) {
      return;
    }
    grad_val /= static_cast<float>(c);
  }
  AtomicType<float>::atomic_add(
      grad_weight,
      static_cast<long>(ulong(weight_idx) * ulong(feature_size) + ulong(tid.x)),
      grad_val);
}

#define REGISTER_EMBEDDING_BWD_COUNT_DENSE(I)                                \
  template [[host_name("embedding_dense_backward_count_dense_" #I)]]         \
  kernel void embedding_dense_backward_count_dense<I>(                       \
      const device I* indices [[buffer(0)]],                                 \
      device atomic_uint* counts [[buffer(1)]],                              \
      constant uint& num_indices [[buffer(2)]],                              \
      constant long& num_weights [[buffer(3)]],                              \
      constant long& padding_idx [[buffer(4)]],                              \
      uint tid [[thread_position_in_grid]])

#define REGISTER_EMBEDDING_BWD_DENSE(T, I)                                   \
  template [[host_name("embedding_dense_backward_dense_" #T "_" #I)]]        \
  kernel void embedding_dense_backward_dense<T, I>(                          \
      const device T* grad [[buffer(0)]],                                    \
      const device I* indices [[buffer(1)]],                                 \
      const device uint* counts [[buffer(2)]],                               \
      device AtomicType_t<float>* grad_weight [[buffer(3)]],                 \
      constant uint& feature_size [[buffer(4)]],                             \
      constant uint& num_indices [[buffer(5)]],                              \
      constant long& num_weights [[buffer(6)]],                              \
      constant long& padding_idx [[buffer(7)]],                              \
      constant uint& scale_by_freq [[buffer(8)]],                            \
      uint2 tid [[thread_position_in_grid]])

REGISTER_EMBEDDING_BWD_COUNT_DENSE(int);
REGISTER_EMBEDDING_BWD_COUNT_DENSE(long);
REGISTER_EMBEDDING_BWD_DENSE(float, int);
REGISTER_EMBEDDING_BWD_DENSE(float, long);
REGISTER_EMBEDDING_BWD_DENSE(half, int);
REGISTER_EMBEDDING_BWD_DENSE(half, long);
REGISTER_EMBEDDING_BWD_DENSE(bfloat, int);
REGISTER_EMBEDDING_BWD_DENSE(bfloat, long);

// ---------------------------------------------------------------------------
// Native GPU embedding_renorm_: 1 threadgroup per unique row index.
// Computes row p-norm in FP32 via simd_sum + threadgroup reduction and scales
// the row in place whenever norm > max_norm.
// ---------------------------------------------------------------------------
template <typename T, typename I>
kernel void embedding_renorm(
    device T* weight [[buffer(0)]],
    const device I* unique_indices [[buffer(1)]],
    constant float& max_norm [[buffer(2)]],
    constant float& norm_type [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& num_unique [[buffer(5)]],
    constant long& num_weights [[buffer(6)]],
    device long* err [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tgid >= num_unique) {
    return;
  }
  const long raw_idx = static_cast<long>(unique_indices[tgid]);
  if (raw_idx < 0L || raw_idx >= num_weights) {
    if (lid == 0u) {
      err[1] = raw_idx;
      err[2] = num_weights;
      err[0] = 1L;
    }
    return;
  }
  const ulong row_base = static_cast<ulong>(raw_idx) * static_cast<ulong>(dim);
  const bool is_inf_norm = isinf(norm_type) && norm_type > 0.0f;
  const bool is_zero_norm = (norm_type == 0.0f);

  float local_acc = 0.0f;
  for (uint c = lid; c < dim; c += tptg) {
    const float v = static_cast<float>(weight[row_base + c]);
    const float av = fabs(v);
    if (is_inf_norm) {
      local_acc = max(local_acc, av);
    } else if (is_zero_norm) {
      local_acc += (v != 0.0f) ? 1.0f : 0.0f;
    } else if (norm_type == 1.0f) {
      local_acc += av;
    } else if (norm_type == 2.0f) {
      local_acc += v * v;
    } else {
      local_acc += pow(av, norm_type);
    }
  }

  threadgroup float smem[32];
  float sg_val = is_inf_norm ? simd_max(local_acc) : simd_sum(local_acc);
  if (lane == 0u) {
    smem[sg] = sg_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint num_sg = (tptg + 31u) >> 5u;
  if (sg == 0u) {
    float v = (lane < num_sg) ? smem[lane] : 0.0f;
    float total = is_inf_norm ? simd_max(v) : simd_sum(v);
    if (lane == 0u) {
      float norm_val = total;
      if (!is_inf_norm && !is_zero_norm) {
        norm_val = (norm_type == 2.0f) ? sqrt(total)
                 : ((norm_type == 1.0f) ? total : pow(total, 1.0f / norm_type));
      }
      smem[0] = (norm_val > max_norm) ? (max_norm / (norm_val + 1e-7f)) : -1.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float scale = smem[0];
  if (scale >= 0.0f) {
    for (uint c = lid; c < dim; c += tptg) {
      const float v = static_cast<float>(weight[row_base + c]);
      weight[row_base + c] = static_cast<T>(v * scale);
    }
  }
}

#define REGISTER_EMBEDDING_RENORM(T, I)                                      \
  template [[host_name("embedding_renorm_" #T "_" #I)]] kernel void          \
  embedding_renorm<T, I>(                                                    \
      device T * weight [[buffer(0)]],                                       \
      const device I * unique_indices [[buffer(1)]],                         \
      constant float & max_norm [[buffer(2)]],                               \
      constant float & norm_type [[buffer(3)]],                              \
      constant uint & dim [[buffer(4)]],                                     \
      constant uint & num_unique [[buffer(5)]],                              \
      constant long & num_weights [[buffer(6)]],                             \
      device long * err [[buffer(7)]],                                       \
      uint tgid [[threadgroup_position_in_grid]],                            \
      uint lid [[thread_position_in_threadgroup]],                           \
      uint tptg [[threads_per_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                               \
      uint sg [[simdgroup_index_in_threadgroup]]);

REGISTER_EMBEDDING_RENORM(float, long);
REGISTER_EMBEDDING_RENORM(half, long);
REGISTER_EMBEDDING_RENORM(bfloat, long);